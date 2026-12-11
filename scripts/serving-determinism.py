#!/usr/bin/env python3
"""Compare greedy completion IDs from 1–3 active slots with a cold single slot.

Run on PCAlina under the run lock. For SDE, prefix only the server subprocesses:
  bash scripts/oracle-run.sh --timeout 900 -- python -B scripts/serving-determinism.py \
      --tiny-dir "$TINY" --oracle "$SDE -snb --"

The full matrix crosses stream count, DSpark/MTP on/off and two fake NUMA nodes
on/off. Each row serves two prompts per slot, with a different suffix on the
second request. --smoke runs just the three-slot, speculative, replicated row.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from server_test_utils import Fail, LoopbackServer, request, scrubbed_env

ROOT = Path(__file__).resolve().parents[1]
BATCH = 16
FAKE_KEY = "task-093-fake-local-test-key"
REPLICATION = "NUMA weight replication on: 2 replica(s), fake nodes"


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise Fail("serving determinism exceeded its time budget")
    return seconds


def make_server(args, model, tag, slots, spec_flags, numa, deadline):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = scrubbed_env({"LLAMA_API_KEY": FAKE_KEY, "LLAMA_BATCH_DEBUG": "1"})
    # Keep both the normal and fake placement controls independent of the caller.
    env = {key: value for key, value in env.items() if not key.startswith("GGML_NUMA_")}
    flags = []
    if numa:
        env["GGML_NUMA_FAKE_NODES"] = "2"
        flags = ["--numa", "replicate"]
    argv = args.prefix + [
        str(args.bin), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-np", str(slots), "-c", str(256 * slots), "-t", args.threads, "-tb", args.threads,
        "--threads-http", "2",
        "-b", str(BATCH), "-ub", str(BATCH), "-ctxcp", "2", "-cram", "0",
        "--no-warmup", "--no-webui", "-lv", "5",
    ] + flags + spec_flags
    ready_timeout = min(60, remaining(deadline))
    return LoopbackServer(argv, port, args.log_dir / f"{tag}.log", env, ready_timeout)


def complete(server, prompts, n_predict, cache, deadline):
    # The array form enqueues distinct prompts together; concurrent client
    # threads alone can accidentally send serial work on a fast test server.
    body = {
        "prompt": prompts,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 1,
        "n_predict": n_predict,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": cache,
        "stream": False,
    }
    status, data = request(server.port, "POST", "/completion",
                           headers={"Authorization": f"Bearer {FAKE_KEY}"},
                           body=body, timeout=min(90, remaining(deadline)))
    if status != 200:
        raise Fail(f"HTTP {status}: {data[:500]}")
    rows = json.loads(data)
    if isinstance(rows, dict):
        rows = [rows]
    if sorted(row["index"] for row in rows) != list(range(len(prompts))):
        raise Fail("completion did not return one indexed result per prompt")
    if len({row["id_slot"] for row in rows}) != len(prompts):
        raise Fail("completion did not use distinct server slots")
    return sorted(rows, key=lambda row: row["index"])


def check_response(row, expected, prompt_len, cache_n, spec, n_predict):
    tokens = row["tokens"]
    timing = row["timings"]
    if len(tokens) != n_predict or timing["predicted_n"] != n_predict or row["truncated"]:
        raise Fail(f"wanted {n_predict} generated IDs, got {len(tokens)} (stop={row['stop_type']})")
    if timing["cache_n"] != cache_n or timing["prompt_n"] != prompt_len - cache_n:
        raise Fail(f"cache/prefill {timing['cache_n']}/{timing['prompt_n']}, "
                   f"expected {cache_n}/{prompt_len - cache_n}")
    drafts = timing.get("draft_n", 0)
    if (drafts > 0) != spec:
        raise Fail(f"draft_n={drafts} with speculation {'on' if spec else 'off'}")
    if expected is not None and tokens != expected:
        index = next(i for i, (actual, ref) in enumerate(zip(tokens, expected)) if actual != ref)
        raise Fail(f"token {index}: got {tokens[index]}, cold reference {expected[index]}")
    return f"{cache_n}+{timing['prompt_n']}p {timing.get('draft_n_accepted', 0)}/{drafts}d"


def has_shared_decode(log, slots, prompt_len):
    # The first ubatch printed by each server decode is the target's. Require
    # all slots in a single ubatch containing only generated positions.
    for step in re.split(r"\bdecode: n_batch \(effective\)", log)[1:]:
        target = step.split("ubatch_add: added ubatch to split:", 2)
        if len(target) < 2:
            continue
        batch = target[1].split("ubatch_print:   ]", 1)[0]
        width = re.search(r"ubatch_print:\s+n_seqs_unq\s+= (\d+)", batch)
        positions = [int(pos) for pos in re.findall(r"\bpos =\s*(\d+), n_seq_id =", batch)]
        if width and int(width[1]) == slots and positions and min(positions) >= prompt_len:
            return True
    return False


def case(args, model, tag, slots, spec_flags, numa, prompts, references, cache_n, checkpoint, deadline):
    server = make_server(args, model, tag, slots, spec_flags, numa, deadline)
    prompt_len = len(prompts[0][0])
    try:
        server.start()
        if (REPLICATION in server.log_text()) != numa:
            raise Fail("expected two fake NUMA replicas only in replication cases")
        for turn, batch in enumerate(prompts):
            log_offset = len(server.log_text())
            rows = complete(server, batch[:slots], args.tokens, bool(turn), deadline)
            for idx, row in enumerate(rows):
                ref = references[turn][idx]
                try:
                    summary = check_response(row, ref, prompt_len, cache_n if turn else 0,
                                             bool(spec_flags), args.tokens)
                except Fail as e:
                    raise Fail(f"turn {turn + 1}, prompt {idx}, slot {row['id_slot']}: {e}") from e
                print(f"  {tag} turn={turn + 1} prompt={idx} {summary}", flush=True)
            log = server.log_text()[log_offset:]
            if slots > 1 and not has_shared_decode(log, slots, prompt_len):
                raise Fail(f"turn {turn + 1}: no target generation ubatch with {slots} active slots")
            if turn and checkpoint and log.count("restored context checkpoint") != slots:
                raise Fail("expected a DSV4 prefix checkpoint restore in each slot")
    finally:
        server.stop()


def run_arch(args, arch, deadline):
    ds = arch == "deepseek41"
    draft_dir = args.log_dir / "models"
    model = (args.tiny_dir / "tiny-deepseek41-f32-mxfp4-moe.gguf" if ds
             else draft_dir / "tiny-glm-dsa-mtp-f32.gguf")
    spec_flags = ["--spec-type", "draft-dspark" if ds else "draft-mtp",
                  "-td", args.threads, "-tbd", args.threads,
                  "--spec-draft-n-max", "1" if args.smoke else "2", "--spec-draft-p-min", "0"]
    if ds:
        spec_flags += ["-md", str(draft_dir / "tiny-dspark-dsv41-f32.gguf")]
    generator = [sys.executable, "-B", str(ROOT / "scripts/tiny-models/gen_spec_tiny.py"),
                 "--src-dir", str(args.tiny_dir), "--out-dir", str(draft_dir),
                 "--what", "dspark" if ds else "glm-mtp"]
    if ds and args.smoke:
        generator += ["--stages", "1"]
    subprocess.run(generator, check=True, timeout=remaining(deadline))

    # At most 15 prompt tokens enter any ubatch. DSV4's cold prefill splits
    # each 9-token prompt into 5+4 at its checkpoint. The warm request
    # restores that same 5-token state and evaluates only a 4-token suffix.
    # GLM's token-level KV rollback lets it reuse a 3-token prefix directly.
    rng = random.Random(93)
    width = max(args.slots)
    prefix_len, suffix_len = (5, 4) if ds else (3, 2)
    prefixes = [[rng.randrange(100, 4000) for _ in range(prefix_len)] for _ in range(width)]
    prompts = [[prefix + [rng.randrange(100, 4000) for _ in range(suffix_len)]
                for prefix in prefixes] for _ in range(2)]

    refs = []
    reference = make_server(args, model, f"{arch}-reference", 1, [], False, deadline)
    try:
        reference.start()
        for batch in prompts:
            refs.append([])
            for prompt in batch:
                row, = complete(reference, [prompt], args.tokens, False, deadline)
                check_response(row, None, len(prompt), 0, False, args.tokens)
                refs[-1].append(row["tokens"])
    finally:
        reference.stop()

    failures = 0
    switches = (True,) if args.smoke else (False, True)
    for width, spec, numa in itertools.product(args.slots, switches, switches):
        tag = f"{arch}-{width}s-spec{int(spec)}-numa{int(numa)}"
        try:
            case(args, model, tag, width, spec_flags if spec else [], numa, prompts, refs, prefix_len, ds, deadline)
            print(f"PASS {tag}", flush=True)
        except (Fail, OSError, ValueError, KeyError) as e:
            failures += 1
            print(f"FAIL {tag}: {e} (see {args.log_dir / (tag + '.log')})", flush=True)
    return failures


def interrupted(signum, frame):
    raise Fail(f"interrupted by signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, default=ROOT / ".dev/build-snb/bin/llama-server")
    parser.add_argument("--tiny-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "tmp/serving-determinism")
    parser.add_argument("--oracle", default="", help="server command prefix, e.g. 'qemu-x86_64 -cpu SandyBridge'")
    parser.add_argument("--smoke", action="store_true", help="use the short gate matrix")
    parser.add_argument("--arch", choices=("deepseek41", "glm-dsa"), action="append")
    parser.add_argument("--slots", type=int, choices=(1, 2, 3), action="append")
    args = parser.parse_args()
    args.bin = args.bin.resolve()
    if not args.bin.is_file() and os.name == "nt":
        args.bin = args.bin.with_suffix(".exe")
    args.prefix = shlex.split(args.oracle, posix=os.name != "nt")
    args.tiny_dir = args.tiny_dir.resolve()
    args.log_dir = args.log_dir.resolve()
    args.slots = args.slots or ([3] if args.smoke else [1, 2, 3])
    args.tokens = 5 if args.smoke else 32
    # The long matrix assigns one worker to each fake replica.
    args.threads = "1" if args.smoke else "2"
    arches = args.arch or (["deepseek41"] if args.smoke else ["deepseek41", "glm-dsa"])
    if not args.bin.is_file():
        parser.error(f"server not found: {args.bin}")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    deadline = time.monotonic() + (52 if args.smoke else 840)
    failures = 0
    for arch in arches:
        try:
            failures += run_arch(args, arch, deadline)
        except (Fail, OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            failures += 1
            print(f"FAIL {arch}: {e} (logs in {args.log_dir})", flush=True)
    print(f"serving-determinism: {'FAIL' if failures else 'PASS'} ({failures} failures)", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
