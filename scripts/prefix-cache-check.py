#!/usr/bin/env python3
"""End-to-end check of llama-server prompt-prefix KV reuse (task 049).

A 128K prompt costs tens of minutes to prefill on the target (docs/research/prefill-snb.md), so a chat
turn that only appends to the previous conversation must not re-prefill the whole history. This script
checks, for the two KV caches that are not a plain token cache, that llama-server really reuses the
cached prefix, and that the reused run computes the same numbers as a from-scratch prefill:

  dsv4   DeepSeek V4.1 (arch deepseek41, src/llama-kv-cache-dsv4.cpp):
         compressed KV + SWA window + indexer cache + compressor state
  dsa    GLM-5.3 (arch glm-dsa, src/llama-kv-cache-dsa.cpp): MLA + DSA indexer

Cases (each starts its own llama-server on 127.0.0.1, <= 2 threads, tiny model only - D29):

  append       cache_prompt, the prompt grows by a suffix, nothing generated in between
  after-gen    same, but the first request generated tokens -> reuse through a context checkpoint
  cache-reuse  `--cache-reuse N` on a shifted prompt chunk (K-shift)
  cache-ram    `--cache-ram`, the state moves between slots (-np 2)
  slot-save    `--slot-save-path`: save, restart, restore, append

How the output is compared. Every case compares the generated token ids with a *shape-matched*
reference: a fresh server of the same build that prefills the same prompt with the same -b/-ub.

  ctx checkpoints off (`-ctxcp 0`): token-identical required. This is the losslessness
  check for the reuse itself (token equality alone does not prove logit equality).
  For cache-reuse, use --batch 8 --ubatch 8 to make the 8-token shared head, the moved chunk,
  and suffix align to ubatch boundaries in both the fresh and resumed runs. --shift-logprob-tol
  checks the top-k logprobs for every generated token; --n-probs 4096 requests the tiny vocabulary.

  after-gen keeps the default checkpoints (a checkpoint is the only way to reuse past generated
  tokens). With checkpoints on, the server splits the last 4+n_ubatch and the last 4 prompt tokens
  into their own batches so that it can checkpoint close to the prompt end (upstream PR 20288). A
  resumed request therefore processes its new tokens in *different* ubatch shapes than a one-shot
  prefill would use for the same positions, and this tree's kernels are not batch-shape invariant
  (see task 036 / GGML_CPU_BATCH_INVARIANT_N). The comparison is therefore the first greedy token
  plus the top-k logprobs of the first step within --logprob-tol N (nats); the token-match length is
  reported. Use --ctx-checkpoints 32 to see the same effect on the other cases.

usage:
  python scripts/prefix-cache-check.py --model <tiny gguf> [--bin .dev/build-snb/bin/llama-server]
                                      [--cases append,after-gen,...] [--port 18931]
exit code: 0 all cases pass, 1 a case failed, 2 setup/usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_TIMEOUT = 900


# --------------------------------------------------------------------------- server


class ServerError(RuntimeError):
    pass


class Server:
    """One llama-server process on 127.0.0.1:<port>, logs to <log_dir>/<tag>.log."""

    def __init__(self, args, port, tag, extra=()):
        self.args = args
        self.port = port
        self.tag = tag
        self.extra = list(extra)
        self.log_path = os.path.join(args.log_dir, tag + ".log")
        self.proc = None
        self._log = None

    def argv(self):
        return [
            self.args.bin,
            "-m", self.args.model,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.args.ctx),
            "-b", str(self.args.batch),
            "-ub", str(self.args.ubatch),
            "-t", str(self.args.threads),
            "-tb", str(self.args.threads),
            "--no-warmup",
        ] + (["-ctk", self.args.ctk] if self.args.ctk else []) + (
            ["-ctv", self.args.ctv] if self.args.ctv else []) + self.extra

    def start(self):
        env = dict(os.environ)
        env.setdefault("LLAMA_LOG_COLORS", "0")
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(self.argv(), stdout=self._log, stderr=subprocess.STDOUT, env=env)
        try:
            self.wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def wait_ready(self, timeout=300.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise ServerError("server exited with %s during startup\n%s" % (self.proc.returncode, self.tail()))
            try:
                self.get("/health", timeout=2.0)
                return self
            except (urllib.error.URLError, ConnectionError, OSError, TimeoutError):
                time.sleep(0.1)
        raise ServerError("server did not become ready in %.0fs\n%s" % (timeout, self.tail()))

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def log_text(self):
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def tail(self, n=40):
        return "".join(self.log_text().splitlines(keepends=True)[-n:])

    # -- HTTP ---------------------------------------------------------------

    def url(self, path):
        return "http://127.0.0.1:%d%s" % (self.port, path)

    def get(self, path, timeout=60.0):
        with urllib.request.urlopen(self.url(path), timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def post(self, path, body, timeout=DEFAULT_TIMEOUT):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url(path), data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise ServerError("HTTP %d on %s: %s" % (e.code, path, e.read().decode("utf-8", "replace")[:2000])) from None
        except (urllib.error.URLError, ConnectionError, OSError, TimeoutError) as e:
            raise ServerError("request to %s failed: %s\n%s" % (path, e, self.tail())) from None

    def complete(self, prompt_tokens, n_predict, extra=None, n_probs=0):
        body = {
            "prompt": list(prompt_tokens),
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": 1234,
            "cache_prompt": True,
            "return_tokens": True,
            "stream": False,
            "n_keep": 0,
        }
        if n_probs:
            body["n_probs"] = n_probs
            body["post_sampling_probs"] = False
        if extra:
            body.update(extra)
        res = self.post("/completion", body)
        probs = res.get("completion_probabilities", [])
        all_top = [[(int(q["id"]), float(q["logprob"]))
                    for q in step.get("top_logprobs", [])] for step in probs] if n_probs else []
        return {
            "tokens": [int(t) for t in res.get("tokens", [])],
            "prompt_n": int(res["timings"]["prompt_n"]),
            "cache_n": int(res["timings"]["cache_n"]),
            "predicted_n": int(res["timings"]["predicted_n"]),
            "truncated": bool(res.get("truncated", False)),
            "id_slot": int(res.get("id_slot", -1)),
            "first_top": all_top[0] if all_top else [],
            "all_top": all_top,
        }


# --------------------------------------------------------------------------- helpers


def free_port(preferred):
    for port in range(preferred, preferred + 64):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise ServerError("no free port near %d" % preferred)


def rand_tokens(rng, n):
    # plain ids from the middle of the tiny models' vocabulary (4096, MANIFEST.json): no special tokens
    return [rng.randrange(100, 4000) for _ in range(n)]


class Result:
    def __init__(self, case, ok, detail):
        self.case = case
        self.ok = ok
        self.detail = detail


class Runner:
    def __init__(self, args):
        self.args = args
        self.results = []
        self.port_next = args.port

    def add(self, case, ok, detail):
        self.results.append(Result(case, ok, detail))
        print("  %-12s %-4s %s" % (case, "PASS" if ok else "FAIL", detail))

    def flags(self, extra=()):
        """common flags for the shape-matched cases: no checkpoints, so the reference batches the same
        tokens in the same ubatch shapes as the resumed request (see the module docstring)"""
        return ["-ctxcp", "0"] + list(extra)

    def server(self, tag, extra=()):
        port = free_port(self.port_next)
        self.port_next = port + 1
        return Server(self.args, port, tag, extra).start()

    def reference(self, prompt, n_predict, tag, extra=(), n_probs=0):
        """Shape-matched reference: a fresh server, same flags, one request from an empty cache."""
        with self.server("ref-" + tag, extra=extra) as srv:
            return srv.complete(prompt, n_predict, n_probs=n_probs)


def first_diff(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b))


# --------------------------------------------------------------------------- cases


def case_append(r):
    """The prompt grows by a suffix and nothing was generated in between: the whole prefix is reused."""
    a = r.args
    rng = random.Random(0x049)
    base = rand_tokens(rng, a.base_len)
    suffix = rand_tokens(rng, a.suffix_len)
    flags = r.flags()
    ref = r.reference(base + suffix, a.n_predict, "append", flags)

    with r.server("append", flags) as srv:
        first = srv.complete(base, 0)
        res = srv.complete(base + suffix, a.n_predict)
        log = srv.log_text()

    ok = (res["cache_n"] == len(base)
          and res["prompt_n"] == len(suffix)
          and res["tokens"] == ref["tokens"])
    detail = "cache_n=%d prompt_n=%d (want %d/%d), tokens %s" % (
        res["cache_n"], res["prompt_n"], len(base), len(suffix),
        "== fresh" if res["tokens"] == ref["tokens"] else "DIFFER from fresh at %d" % first_diff(res["tokens"], ref["tokens"]))
    if ok and "forcing full prompt re-processing" in log:
        ok = False
        detail += ", log says full re-processing"
    r.add("append", ok, detail)


def case_after_gen(r):
    """The first request generated tokens, so the state ends past the prefix: reuse via a checkpoint."""
    a = r.args
    rng = random.Random(0x04a)
    base = rand_tokens(rng, a.base_len)
    suffix = rand_tokens(rng, a.suffix_len)
    # checkpoints are the only way to reuse past generated tokens, so this case keeps them
    flags = ["-ctxcp", str(a.ctx_checkpoints)]
    ref = r.reference(base + suffix, a.n_predict, "after-gen", flags, n_probs=a.n_probs)

    with r.server("after-gen", flags) as srv:
        first = srv.complete(base, 8)
        res = srv.complete(base + suffix, a.n_predict, n_probs=a.n_probs)

    total = len(base) + len(suffix)
    reuse_ok = res["cache_n"] > 0 and res["cache_n"] <= len(base) and res["prompt_n"] == total - res["cache_n"]
    dlogp = 0.0
    same_top1 = bool(res["first_top"]) and bool(ref["first_top"]) and res["first_top"][0][0] == ref["first_top"][0][0]
    if res["first_top"] and ref["first_top"]:
        dlogp = max(abs(x[1] - y[1]) for x, y in zip(res["first_top"], ref["first_top"]))
    ok = reuse_ok and same_top1 and dlogp <= a.logprob_tol
    n_match = first_diff(res["tokens"], ref["tokens"]) if res["tokens"] != ref["tokens"] else len(ref["tokens"])
    detail = "cache_n=%d prompt_n=%d of %d (gen=%d), tokens %s after %d, top-1 %.4g dlogp, dlogp<=%.3g" % (
        res["cache_n"], res["prompt_n"], total, first["predicted_n"],
        "differ" if res["tokens"] != ref["tokens"] else "match", n_match,
        res["first_top"][0][1] if res["first_top"] else float("nan"), dlogp)
    if not same_top1:
        detail += ", top-1 token differs"
    r.add("after-gen", ok, detail)


def case_cache_reuse(r):
    """`--cache-reuse N`: a prompt chunk that moved (K-shift). Must reuse, or refuse loudly - never lie."""
    a = r.args
    rng = random.Random(0x04b)
    head = rand_tokens(rng, 8)
    old_mid = rand_tokens(rng, 32)   # dropped from the new prompt: its KV has to move forward by 32
    tail = rand_tokens(rng, a.base_len - 40)
    suffix = rand_tokens(rng, a.suffix_len)
    p1 = head + old_mid + tail
    p2 = head + tail + suffix
    flags = r.flags(["--cache-reuse", str(a.cache_reuse)])
    ref = r.reference(p2, a.n_predict, "cache-reuse", flags, n_probs=a.n_probs)

    with r.server("cache-reuse", flags) as srv:
        # pin the slot: the shifted chunk is far below --slot-prompt-similarity, so without the pin the
        # task would land on an empty slot and never reach the K-shift
        srv.complete(p1, 0, extra={"id_slot": 0})
        res = srv.complete(p2, a.n_predict, extra={"n_cache_reuse": a.cache_reuse, "id_slot": 0}, n_probs=a.n_probs)
        log = srv.log_text()

    refused = "cache reuse is not supported" in log or "cache_reuse is not supported" in log
    matched = res["tokens"] == ref["tokens"]
    # the common prefix is `head`; `tail` (>= cache_reuse tokens) sits 32 positions later in the cache
    # and has to be shifted by -32 to be reused
    if refused:
        # Only the unchanged head may be reused; no moved token is valid.
        ok = matched and res["cache_n"] <= len(head) and res["prompt_n"] == len(p2) - res["cache_n"]
        kind = "K-shift refused (logged)"
    else:
        ok = matched and res["cache_n"] > len(head)
        kind = "K-shift used" if res["cache_n"] > len(head) else "K-shift enabled but no reuse"
    detail = "%s, cache_n=%d prompt_n=%d, tokens %s" % (
        kind, res["cache_n"], res["prompt_n"],
        "== fresh" if matched else "DIFFER from fresh at %d" % first_diff(res["tokens"], ref["tokens"]))
    # Compare logprobs by token ID, not by rank. Report all generation steps;
    # the common-ID error alone is not sufficient if the top-k sets differ.
    ref_top, got_top = ref["all_top"], res["all_top"]
    # The HTTP API can omit the probability record of a token whose bytes
    # are buffered for UTF-8 (the token ID is still returned). Require equal
    # coverage and compare every exposed probability record; report coverage.
    same_top = bool(ref_top) and len(ref_top) == len(got_top)
    errors = []
    first_delta = float("inf")
    for step, (expected, actual) in enumerate(zip(ref_top, got_top)):
        expected, actual = dict(expected), dict(actual)
        same_top &= bool(expected) and expected.keys() == actual.keys()
        step_errors = [abs(expected[i] - actual[i]) for i in expected.keys() & actual.keys()]
        if step == 0:
            first_delta = max(step_errors, default=float("inf"))
        errors.extend(step_errors)
    max_delta = max(errors, default=float("inf"))
    detail += ", prob steps=%d/%d (fresh %d/%d), top-k IDs %s, first/max common logprob delta=%.6g/%.6g" % (
        len(got_top), res["predicted_n"], len(ref_top), ref["predicted_n"],
        "match" if same_top else "differ", first_delta, max_delta)
    if a.shift_logprob_tol is not None:
        ok &= same_top and res["predicted_n"] == ref["predicted_n"] and max_delta <= a.shift_logprob_tol
    if a.expect_cache_reuse != "auto":
        ok &= refused == (a.expect_cache_reuse == "refused")
    r.add("cache-reuse", ok, detail)


def case_cache_ram(r):
    """`--cache-ram`: the RAM prompt cache moves a slot state to another slot (-np 2)."""
    a = r.args
    rng = random.Random(0x04c)
    base = rand_tokens(rng, a.base_len)
    s1 = rand_tokens(rng, a.suffix_len)
    s2 = rand_tokens(rng, 16)
    p2 = base + s1
    p3 = p2 + s2
    flags = r.flags(["--cache-ram", str(a.cache_ram), "-np", "2"])
    ref = r.reference(p3, a.n_predict, "cache-ram", flags)

    with r.server("cache-ram", flags) as srv:
        r1 = srv.complete(base, 0, extra={"id_slot": 0})     # slot 0 holds `base`
        r2 = srv.complete(p2, 0, extra={"id_slot": 1})       # slot 1 holds `p2`, slot 0 goes to the RAM cache
        res = srv.complete(p3, a.n_predict, extra={"id_slot": 0})

    # every cached entry is a full prefix of p3, so server_prompt_cache::find_better (f_keep == 1.0 for
    # both, strict <) may restore the older/shorter one - accept any cross-slot reuse >= the saved entry
    total = len(p3)
    ok = (res["cache_n"] >= len(base) and res["prompt_n"] == total - res["cache_n"]
          and res["tokens"] == ref["tokens"])
    detail = "cache_n=%d prompt_n=%d of %d (%d of %d available), tokens %s" % (
        res["cache_n"], res["prompt_n"], total, len(p2), total,
        "== fresh" if res["tokens"] == ref["tokens"] else "DIFFER from fresh at %d" % first_diff(res["tokens"], ref["tokens"]))
    r.add("cache-ram", ok, detail)


def case_slot_save(r):
    """`--slot-save-path`: save the slot state, restart the server, restore it, append."""
    a = r.args
    rng = random.Random(0x04d)
    base = rand_tokens(rng, a.base_len)
    suffix = rand_tokens(rng, a.suffix_len)
    flags = r.flags(["--slot-save-path", a.slot_dir])
    fname = "check049.bin"
    ref = r.reference(base + suffix, a.n_predict, "slot-save", flags)

    with r.server("slot-save-1", flags) as srv:
        srv.complete(base, 0)
        saved = srv.post("/slots/0?action=save", {"filename": fname})
    with r.server("slot-save-2", flags) as srv:
        restored = srv.post("/slots/0?action=restore", {"filename": fname})
        res = srv.complete(base + suffix, a.n_predict)

    ok = (saved.get("n_saved", 0) > 0 and restored.get("n_restored", 0) > 0
          and res["cache_n"] == len(base) and res["prompt_n"] == len(suffix)
          and res["tokens"] == ref["tokens"])
    detail = "save=%s B restore=%s B cache_n=%d prompt_n=%d (want %d/%d), tokens %s" % (
        saved.get("n_saved"), restored.get("n_restored"), res["cache_n"], res["prompt_n"],
        len(base), len(suffix),
        "== fresh" if res["tokens"] == ref["tokens"] else "DIFFER from fresh at %d" % first_diff(res["tokens"], ref["tokens"]))
    r.add("slot-save", ok, detail)


CASES = {
    "append": case_append,
    "after-gen": case_after_gen,
    "cache-reuse": case_cache_reuse,
    "cache-ram": case_cache_ram,
    "slot-save": case_slot_save,
}


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default=None, help="llama-server binary (default: .dev/build-snb/bin/llama-server[.exe])")
    ap.add_argument("--model", required=True, help="tiny same-arch GGUF (deepseek41 or glm-dsa)")
    ap.add_argument("--cases", default=",".join(CASES), help="comma-separated case list (default: all)")
    ap.add_argument("--port", type=int, default=18931, help="first loopback port to try")
    ap.add_argument("--threads", type=int, choices=[1, 2], default=2, help="server threads (D29: <= 2)")
    ap.add_argument("--ctk", help="explicit K-cache type (e.g. f32, f16, q8_0)")
    ap.add_argument("--ctv", help="explicit V-cache type (e.g. f32, f16, q8_0)")
    ap.add_argument("--ctx", type=int, default=1024, help="context; the shared tiny models train at 512")
    ap.add_argument("--batch", type=int, default=64, help="n_batch")
    ap.add_argument("--ubatch", type=int, default=32, help="n_ubatch")
    ap.add_argument("--base-len", type=int, default=320, help="length of the shared prompt prefix")
    ap.add_argument("--suffix-len", type=int, default=64)
    ap.add_argument("--n-predict", type=int, default=8)
    ap.add_argument("--cache-reuse", type=int, default=8, help="--cache-reuse chunk size (tokens)")
    ap.add_argument("--expect-cache-reuse", choices=["auto", "refused", "used"], default="auto",
                    help="require a particular cache-reuse outcome (task 062 regression)")
    ap.add_argument("--shift-logprob-tol", type=float, help="also require all top-k IDs and logprobs to match within this tolerance in cache-reuse")
    ap.add_argument("--cache-ram", type=int, default=256, help="--cache-ram MiB")
    ap.add_argument("--ctx-checkpoints", type=int, default=32, help="checkpoints for the after-gen case")
    ap.add_argument("--logprob-tol", type=float, default=0.2, help="top-k logprob tolerance (nats) for after-gen")
    ap.add_argument("--n-probs", type=int, default=5)
    ap.add_argument("--log-dir", default=None, help="server logs (default: tmp/prefix-cache-check)")
    ap.add_argument("--slot-dir", default=None, help="--slot-save-path dir (default: <log-dir>/slots)")
    ap.add_argument("--keep-logs", action="store_true", help="do not wipe the log dir first")
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a.bin is None:
        for cand in ("llama-server.exe", "llama-server"):
            p = os.path.join(root, ".dev", "build-snb", "bin", cand)
            if os.path.isfile(p):
                a.bin = p
                break
    if not a.bin or not os.path.isfile(a.bin):
        print("prefix-cache: no llama-server binary (use --bin)", file=sys.stderr)
        return 2
    if not os.path.isfile(a.model):
        print("prefix-cache: model not found: %s" % a.model, file=sys.stderr)
        return 2

    a.log_dir = a.log_dir or os.path.join(root, "tmp", "prefix-cache-check")
    a.slot_dir = a.slot_dir or os.path.join(a.log_dir, "slots")
    if os.path.isdir(a.log_dir) and not a.keep_logs:
        shutil.rmtree(a.log_dir)
    os.makedirs(a.slot_dir, exist_ok=True)

    names = [c.strip() for c in a.cases.split(",") if c.strip()]
    unknown = [c for c in names if c not in CASES]
    if unknown:
        print("prefix-cache: unknown case(s): %s" % ", ".join(unknown), file=sys.stderr)
        return 2

    print("prefix-cache: bin   %s" % a.bin)
    print("prefix-cache: model %s" % a.model)
    print("prefix-cache: %d threads, ctx %d, batch %d/ubatch %d, prefix %d + suffix %d, n_predict %d" % (
        a.threads, a.ctx, a.batch, a.ubatch, a.base_len, a.suffix_len, a.n_predict))
    print("prefix-cache: shape-matched cases use -ctxcp 0, after-gen uses -ctxcp %d" % a.ctx_checkpoints)

    r = Runner(a)
    failed = 0
    for name in names:
        print("case %s:" % name)
        try:
            CASES[name](r)
        except ServerError as e:
            r.add(name, False, "server error: %s" % str(e).replace("\n", "\n      "))
        except Exception as e:  # noqa: BLE001 - a broken case must not hide the others
            r.add(name, False, "%s: %s" % (type(e).__name__, e))
        if not r.results[-1].ok:
            failed += 1

    print()
    print("prefix-cache: %d/%d passed, logs in %s" % (len(r.results) - failed, len(r.results), a.log_dir))
    for res in r.results:
        if not res.ok:
            print("  FAILED %-12s %s" % (res.case, res.detail))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
