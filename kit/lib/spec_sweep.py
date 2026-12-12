#!/usr/bin/env python3
"""Measure fixed-prompt speculative decoding through a local llama-server."""

import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import time
import urllib.request


SCHEMA = "kit-spec-sweep/1"
PROMPTS = ("code", "prose", "qa")
TOKENS = 128
CONTEXT = 512
LISTENING = re.compile(rb"listening on http://127\.0\.0\.1:(\d+)")


def server_command(command, method, depth, p_min, draft):
    args = [*command, "-np", "1", "-c", str(CONTEXT), "--host", "127.0.0.1",
            "--port", "0", "--metrics", "--threads-http", "1", "--no-ui", "--fit", "off",
            "--no-warmup", "--cache-ram", "0", "-ctk", "q8_0", "-ctv", "q8_0"]
    if depth == 0:
        return args + ["--spec-type", "none"]
    args += ["--spec-type", f"draft-{method}", "--spec-draft-n-max", str(depth),
             "--spec-draft-p-min", str(p_min)]
    if method == "dspark":
        args += ["-md", draft]
    return args


def remaining(deadline):
    wait = deadline - time.monotonic()
    if wait <= 0:
        raise TimeoutError("depth timeout expired")
    return wait


def wait_port(child, path, deadline):
    # A regular log file works both on Windows and with an exec prefix on Linux.
    with path.open("rb") as log:
        pending = b""
        while True:
            lines = (pending + log.read()).split(b"\n")
            pending = lines.pop()
            for line in lines:
                match = LISTENING.search(line)
                if match:
                    return int(match[1])
            if child.poll() is not None:
                raise ValueError(f"server exited with status {child.returncode} before listening")
            time.sleep(min(0.2, remaining(deadline)))


def stop_server(child):
    # The prefix (e.g. qemu-user) may launch a child process on Linux.
    if os.name == "posix":
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif child.poll() is None:
        child.kill()
    child.wait()


def measure(command, prompts, log_path, timeout):
    deadline = time.monotonic() + timeout
    key = secrets.token_hex(32)
    env = {name: value for name, value in os.environ.items() if not name.startswith("LLAMA_ARG_")}
    env["LLAMA_API_KEY"] = key
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with log_path.open("wb") as log, subprocess.Popen(
            command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix") as child:
        try:
            port = wait_port(child, log_path, deadline)

            def request(route, payload=None):
                headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
                data = None if payload is None else json.dumps(payload).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data, headers)
                with opener.open(req, timeout=remaining(deadline)) as response:
                    return response.read()

            timings = [json.loads(request("completion", dict(
                prompt=prompt, n_predict=TOKENS, temperature=0, seed=1, stream=False,
                ignore_eos=True, cache_prompt=False)))["timings"] for prompt in prompts]
            metrics = request("metrics").decode()
            return summarize(timings, metrics)
        finally:
            stop_server(child)


def summarize(timings, metrics):
    # /completion omits draft counters when there was no draft. /metrics is cumulative
    # for the fresh server and counts only steps that actually verified a draft.
    def counter(name):
        match = re.search(rf"^llamacpp:spec_decode_num_{name}_total (\d+)$", metrics, re.M)
        if not match:
            raise ValueError(f"missing server speculation metric: {name}")
        return int(match[1])

    drafted = sum(t.get("draft_n", 0) for t in timings)
    accepted = sum(t.get("draft_n_accepted", 0) for t in timings)
    steps = counter("drafts")
    if (drafted != counter("draft_tokens") or accepted != counter("accepted_tokens")
            or not 0 <= accepted <= drafted or not 0 <= steps <= drafted
            or bool(steps) != bool(drafted)):
        raise ValueError("inconsistent server draft counters")
    predicted = sum(t["predicted_n"] for t in timings)
    elapsed_ms = sum(t["predicted_ms"] for t in timings)
    if any(t["predicted_n"] != TOKENS for t in timings) or not (
            math.isfinite(elapsed_ms) and elapsed_ms > 0):
        raise ValueError("incomplete or invalid generation timings")
    return dict(drafted_tokens=drafted, accepted_tokens=accepted, verify_steps=steps,
                generated_tokens=predicted, generation_ms=elapsed_ms,
                acceptance_rate=accepted / drafted if drafted else None,
                accepted_per_verify_step=accepted / steps if steps else None,
                tokens_per_second=1000 * predicted / elapsed_ms)


def run_sweep(args):
    prompts = [(Path(__file__).resolve().parents[1] / "prompts" / f"{name}.txt").read_text(
        encoding="utf-8").strip() for name in PROMPTS]
    logs = args.out / "spec-sweep"
    logs.mkdir(parents=True, exist_ok=True)
    depths = []
    for depth in range(args.max_depth + 1):
        command = server_command(args.command, args.method, depth, args.p_min, args.draft)
        log_path = logs / f"depth-{depth}.log"
        try:
            row = measure(command, prompts, log_path, args.timeout)
        except (OSError, KeyError, ValueError, http.client.HTTPException) as exc:
            raise ValueError(f"depth {depth} ({log_path}): {exc}") from exc
        if depth == 0 and row["drafted_tokens"]:
            raise ValueError("the baseline generated draft tokens")
        row["depth"] = depth
        baseline = depths[0] if depths else row
        row["speedup_vs_baseline"] = row["tokens_per_second"] / baseline["tokens_per_second"]
        depths.append(row)
    result = dict(schema=SCHEMA, method=args.method, slots=1, context_tokens=CONTEXT,
                  tokens_per_prompt=TOKENS, prompts=list(PROMPTS), depths=depths)
    args.out.joinpath("spec-sweep.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def interrupted(_signum, _frame):
    raise TimeoutError("sweep interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, required=True, help="seconds per depth")
    parser.add_argument("--method", choices=("dspark", "mtp"), required=True)
    parser.add_argument("--p-min", type=float, required=True)
    parser.add_argument("--draft")
    parser.add_argument("--max-depth", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or args.timeout <= 0 or (args.method == "dspark" and not args.draft):
        parser.error("a server command, positive timeout and (for DSpark) drafter are required")
    if args.dry_run:
        count = args.max_depth + 1
        tokens = count * len(PROMPTS) * TOKENS
        rate = 4 if args.method == "mtp" else 8  # target budget v3, approximate baseline TG
        print(f"[dry-run] speculative depth sweep estimated ~{tokens // rate}s generation plus "
              f"{count} model loads and prompt prefill (up to {count * args.timeout}s total)")
        print(f"[dry-run] each depth: {len(PROMPTS)} fixed prompts, {TOKENS} greedy tokens per prompt")
        for depth in range(count):
            cmd = server_command(args.command, args.method, depth, args.p_min, args.draft)
            print(f"[dry-run] spec sweep depth {depth}: LLAMA_API_KEY=<temporary> {shlex.join(cmd)}")
        return
    signal.signal(signal.SIGTERM, interrupted)
    try:
        run_sweep(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"speculative depth sweep: {exc}\n")


if __name__ == "__main__":
    main()
