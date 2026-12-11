#!/usr/bin/env python3
"""Check per-node RAM boundaries through the same CLI that loads the target and draft.

On PCAlina run under scripts/oracle-run.sh --timeout 300 -- python scripts/numa-drafter-check.py
--bin .dev/build-snb/bin --tiny <task-003 tiny model directory> --out tmp/drafter-check.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).parent / "tiny-models"))
from gen_spec_tiny import gen_dspark, gen_glm_mtp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bin", "tiny", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cli = args.bin / ("llama-cli.exe" if os.name == "nt" else "llama-cli")
    target = args.tiny / "tiny-deepseek41-f32-mxfp4-moe.gguf"
    draft = args.out / "wide-dspark.gguf"
    glm = args.out / "glm-mtp.gguf"
    # One large dense projection spans several 2 MiB stripes. The conservative interleave
    # charge can therefore save RAM even on a tiny model; the standard tiny tensors cannot.
    gen_dspark(args.tiny / "tiny-deepseek41-f32.gguf", draft, seed=1234, n_stage=1, block_size=5,
               target_layers=[1, 2, 3], n_expert=8, n_expert_used=2, n_ff_exp=256,
               q_lora=8192, markov_rank=16, swa=32)
    gen_glm_mtp(args.tiny / "tiny-glm-dsa-f32.gguf", glm, seed=1234)
    dspark = ["-m", target, "-md", draft, "--spec-type", "draft-dspark"]
    mtp = ["-m", glm, "--spec-type", "draft-mtp"]
    topology = Path(__file__).resolve().parents[1] / "tools/snb-tune/tests/fixtures/profiles/target-4node-v1.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GGML_NUMA_")}
    env.update(GGML_NUMA_FAKE_NODES="4", GGML_NUMA_TRACE="1")

    def run(name, models, capacity=None, dry=True, rc=0):
        profile = topology
        if capacity is not None:
            data = json.loads(topology.read_text(encoding="utf-8"))
            for node, usable in zip(data["topology"]["nodes"], capacity, strict=True):
                node["mem_bytes"] = (usable * 20 + 18) // 19  # invert the 5% margin
            profile = args.out / (name + ".json")
            profile.write_text(json.dumps(data), encoding="utf-8")
        cmd = [cli, *models, "--numa", "replicate", "--tune-profile", profile,
               "--fit", "off", "--no-warmup", "-np", "1", "-c", "256", "-b", "16", "-ub", "16",
               "-t", "2", "-tb", "2", "-td", "2", "-tbd", "2", "--no-log-prefix", "--log-verbosity", "4",
               "--simple-io", "-st", "-p", "one", "-n", "1", "--spec-draft-n-max", "3"]
        if dry:
            cmd.append("--numa-plan-dry-run")
        path = args.out / (name + ".log")
        with path.open("wb") as stream:
            result = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=90)
        log = path.read_text(encoding="utf-8", errors="replace")
        if result.returncode != rc or (dry and "model buffer size =" in log):
            raise RuntimeError(f"{name}: exit {result.returncode} (expected {rc}), see {path}")
        return log

    def pairs(log):
        rows = re.findall(r"NUMA draft node (\d+): target weights=(\d+) kv=(\d+); draft weights=(\d+) kv=(\d+)", log)
        assert [int(r[0]) for r in rows] == list(range(4)), "missing or duplicated draft plan"
        return [tuple(map(int, row[1:])) for row in rows]

    normal = pairs(run("dspark-replicas", dspark))
    # The target fits on all four nodes. Leave one node too little room for the second model.
    tight = [sum(row) for row in normal]
    tight[2] = sum(normal[2][:2]) + normal[2][2] // 10
    refused = run("dspark-refusal", dspark, tight, rc=1)
    single = pairs(refused)
    assert "replanning with interleaved dense" in refused and "DOES NOT FIT" in refused
    assert all(x[2] < r[2] for x, r in zip(single, normal)), "x1 did not save dense bytes"
    middle = [(sum(x) + sum(r)) // 2 for x, r in zip(single, normal)]
    assert pairs(run("dspark-interleave", dspark, middle)) == single
    live = run("dspark-interleave-live", dspark, middle, dry=False)
    live_rows = pairs(live)
    assert [r[2] for r in live_rows] == [r[2] for r in single]
    assert "replanning with interleaved dense" in live and "numa-trace: CPU_NUMA_KV" in live
    live_refused = run("dspark-refusal-live", dspark, tight, dry=False, rc=1)
    assert "NUMA plan exceeds per-node" in live_refused and len(pairs(live_refused)) == 4
    assert "model buffer size =" not in live_refused.split("NUMA draft node 0:")[-1]
    print("DSpark: dense replicas, x1 retry, one-node refusal before draft allocation; dry/live agree")

    log = run("mtp", mtp)
    trunk_kv, mtp_kv = map(int, re.search(r"trunk KV=(\d+) MTP KV=(\d+)", log).groups())
    nodes = re.findall(r"node \d+: free=\d+ budget=\d+ planned=(\d+) [^\n]*? kv=(\d+)", log)
    assert len(nodes) == 4 and mtp_kv > 0
    assert all(int(kv) == trunk_kv + mtp_kv for _, kv in nodes)
    assert log.count("numa-plan tensor: CPU_NUMA_REPL blk.4.nextn.eh_proj.weight ") == 1
    room = [int(weight) + int(kv) for weight, kv in nodes]
    run("mtp-exact-fit", mtp, room)
    room[3] -= 1
    assert "DOES NOT FIT" in run("mtp-one-byte-short", mtp, room, rc=1)
    print(f"GLM: one weight plan, trunk KV {trunk_kv} + MTP KV {mtp_kv} per node; one-byte boundary OK")


if __name__ == "__main__":
    main()
