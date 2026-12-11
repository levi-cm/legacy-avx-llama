#!/usr/bin/env python3
"""expert_prefetch.py - task 051: what can prefetching each node's expert row-shards right after the
router's top-k buy in batch-1 TG on the target?

Stdlib only. Target constants come from tools/costmodel/target.json + sync.json (docs/research/
target-hardware.md), shapes from tools/costmodel/configs/*.json, the token time from
`tools/costmodel.py`'s recommended configuration (experts x1 row-sharded by node, task 032).
Nothing here is measured on dev hardware (D30).

    python tools/costmodel/expert_prefetch.py            # DSV4.1 d26 + GLM-5.3 q4k, hier barrier
    python tools/costmodel/expert_prefetch.py --barrier flat
    python tools/costmodel/expert_prefetch.py --selftest

What is modelled (docs/research/expert-prefetch-model.md has the derivation):

* Layout (task 032): node k holds rows R_k of every expert; inside node k each of its T threads streams
  one contiguous slice per (expert, matrix): gate and up (F/N/T rows x H) in the fused MMID+GLU op (#17),
  down (H/N/T rows x F) in the down MMID. So per layer each thread starts 3 * top_k cold streams.
* Cold start per stream: the in-loop SW prefetch (MXFP4 R4: 1024 B ahead, Q4_K R4: 576 B) and the L2
  streamer cover everything after the first lines, so a stream loses at most `cold_lat` DRAM latencies
  (1 = the first line, 2 = upper bound for the ramp to the steady prefetch distance). Charged fully
  exposed, for every stream, as if no other thread could use the slack.
* Gap: graph nodes between the top-k (ARGSORT) and the first expert weight read are tiny (router weight
  normalisation on a [n_expert_used] vector) - their barriers are DRAM-idle time on every node. A
  prefetch issued when the top-k is known can turn at most that idle time into expert streaming.
  Two hook points: (a) in/after the ARGSORT node (gap = all barriers up to the expert op), (b) at the
  start of the MUL_MAT_ID op before its src1-pack barrier (gap = 1 barrier; the hook the spec names as
  the local option). The down op's prefetch can only be issued at its own start: lines prefetched at
  top-k are evicted by the gate/up stream first (checked below against the 20 MB L3).
* Ceiling per layer = gap time (fully filled) + every stream's cold start hidden. Gain = L * ceiling /
  token time. The spec's stop rule: < 1 % TG -> write up, don't implement.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

# Graph facts (docs/research/op-inventory.md §2.1 DSV4.1 MoE FFN table, §3.3 GLM MoE FFN list; the
# routed path after task 022 #17 = fused gate/up MMID+GLU, then down MMID):
#   gap_nodes = tiny nodes between ARGSORT and the expert op, each ends with a node barrier;
#   +1 for ARGSORT's own end barrier, +1 for the expert op's src1-pack barrier.
MODELS = {
    "dsv41": {
        "config": "deepseek-v4.1-flash-1017.json",
        "profile": "d26",
        "expert_type": "mxfp4",
        "bpw": 4.25,                       # MXFP4: 17 B / 32 weights
        "moe_layers": 40,
        "gap_nodes": ["GET_ROWS", "SUM_ROWS", "SCALE(scale_bias)", "DIV", "SCALE(routed_scaling)"],
        "sw_prefetch_bytes": 1024,         # GGML_MXFP4_R4_SNB_PREFETCH (arch/x86/repack.cpp)
    },
    "glm53": {
        "config": "glm-5.3.json",
        "profile": "q4k",
        "expert_type": "q4_k",
        "bpw": 4.5,                        # Q4_K: 144 B / 256 weights
        "moe_layers": 75,
        "gap_nodes": ["GET_ROWS", "SUM_ROWS", "CLAMP", "DIV"],
        "sw_prefetch_bytes": 576,          # GGML_Q4_K_R4_SNB_PREFETCH (arch/x86/repack.cpp)
    },
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def token_ms_from_costmodel(model, profile, barrier):
    """Token time of the recommended configuration (experts x1 + rows routing) from tools/costmodel.py."""
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "costmodel.py"), "--model", model, "--profile", profile,
         "--ctx", "131072", "--barrier", barrier],
        capture_output=True, text=True, check=True).stdout
    m = re.search(r"Recommended target configuration: experts x1 \+ `rows` routing .*?-> ([0-9.]+) TG t/s\*\* "
                  r"\(([0-9.]+) ms/token", out)
    if not m:
        raise RuntimeError("could not find the recommended `rows` configuration in costmodel.py output")
    r = re.search(r"\| routed experts \(top-k\) \| experts \| \S+ \| [^|]+ \| [^|]+ \| ([0-9.]+) GB \|", out)
    return float(m.group(1)), float(m.group(2)), (float(r.group(1)) if r else None)


def model_one(key, target, sync, barrier, cold_lat_max, token_tps=None, token_ms=None, routed_gb=None):
    spec = MODELS[key]
    cfg = load_json(os.path.join(HERE, "configs", spec["config"]))
    cfg = cfg.get("text_config", cfg)       # DSV4.1 nests the text model
    H = cfg["hidden_size"]
    F = cfg["moe_intermediate_size"]
    k = cfg["num_experts_per_tok"]
    L = spec["moe_layers"]
    N = target["machine"]["nodes"]
    T = target["machine"]["cores_per_socket"]
    bw_node = target["memory"]["bw_local_per_socket_gbps"] * 1e9          # B/s
    lat = target["remote"]["latency_local_ns"] * 1e-9                       # s, shards are node-local
    if barrier == "hier":
        bar = sync["cost"]["hier"]["us"] * 1e-6
    else:
        bar = sync["cost"]["flat"]["threads_default"] * sync["cost"]["flat"]["line_handoff_ns"] * 1e-9
    l3 = 20e6  # 20 MB L3 per socket (target-hardware.md §3)

    B = spec["bpw"] / 8.0
    gu_slice = (F / N / T) * H * B          # bytes per thread per expert, gate (= up)
    dn_slice = (H / N / T) * F * B          # bytes per thread per expert, down
    bw_thread = bw_node / T
    t_gu = gu_slice / bw_thread
    t_dn = dn_slice / bw_thread
    streams = 3 * k                         # gate, up, down per expert, per thread, per layer

    # cross-check against the cost model's routed-expert bytes/token
    routed_bytes = L * k * (2 * F * H + H * F) * B
    if routed_gb is not None:
        assert abs(routed_bytes / 1e9 - routed_gb) / routed_gb < 0.01, (routed_bytes, routed_gb)

    gap_barriers_topk = 1 + len(spec["gap_nodes"]) + 1   # ARGSORT end + tiny nodes + MMID pack barrier
    gap_barriers_mmid = 1                                # pack barrier only
    gap_topk = gap_barriers_topk * bar
    gap_mmid = gap_barriers_mmid * bar
    gap_down = 1 * bar                                   # down op's own pack barrier

    # L3 survival of lines prefetched at top-k: node bytes streamed before the down op / before the last
    # gate/up expert starts
    node_gu_bytes = k * 2 * gu_slice * T
    before_last_gu = (k - 1) * 2 * gu_slice * T

    rows = []
    for c in (1, cold_lat_max):
        cold = streams * c * lat                         # per thread per layer, all streams hidden
        for hook, gap in (("top-k node (a)", gap_topk), ("MMID start (b)", gap_mmid)):
            per_layer = gap + gap_down + cold
            per_token = L * per_layer
            rows.append({
                "hook": hook, "cold_lat": c, "gap_us": (gap + gap_down) * 1e6, "cold_us": cold * 1e6,
                "per_layer_us": per_layer * 1e6, "per_token_ms": per_token * 1e3,
                "gain_pct": 100.0 * per_token / (token_ms * 1e-3),
                "tps_after": 1.0 / (token_ms * 1e-3 - per_token),
            })
    return {
        "model": key, "H": H, "F": F, "top_k": k, "layers": L, "bpw": spec["bpw"], "type": spec["expert_type"],
        "barrier": barrier, "barrier_us": bar * 1e6, "token_ms": token_ms, "token_tps": token_tps,
        "gu_slice_kb": gu_slice / 1024, "dn_slice_kb": dn_slice / 1024, "t_gu_us": t_gu * 1e6, "t_dn_us": t_dn * 1e6,
        "streams_per_layer": streams, "cold_frac_pct": 100.0 * lat / t_gu,
        "sw_prefetch_bytes": spec["sw_prefetch_bytes"],
        "gap_barriers_topk": gap_barriers_topk, "gap_nodes": spec["gap_nodes"],
        "gap_bytes_node_kb": gap_topk * bw_node / 1024,
        "node_gu_mb": node_gu_bytes / 1e6, "before_last_gu_mb": before_last_gu / 1e6, "l3_mb": l3 / 1e6,
        "routed_gb": routed_bytes / 1e9, "rows": rows,
    }


def report(r):
    p = print
    p(f"## {r['model']} - experts {r['type']} ({r['bpw']} bpw), H {r['H']}, F {r['F']}, top-{r['top_k']}, "
      f"{r['layers']} MoE layers, {r['barrier']} barrier ({r['barrier_us']:.2f} us)")
    p()
    p(f"token: {r['token_ms']:.1f} ms ({r['token_tps']:.2f} t/s, costmodel.py recommended `rows` config); "
      f"routed experts {r['routed_gb']:.2f} GB/token")
    p(f"per thread per expert: gate = up slice {r['gu_slice_kb']:.0f} KiB ({r['t_gu_us']:.1f} us at 30/8 GB/s), "
      f"down slice {r['dn_slice_kb']:.0f} KiB ({r['t_dn_us']:.1f} us); {r['streams_per_layer']} cold streams/layer/thread; "
      f"one local DRAM latency = {r['cold_frac_pct']:.2f} % of one slice")
    p(f"top-k -> first expert read: {r['gap_barriers_topk']} barriers (ARGSORT, {', '.join(r['gap_nodes'])}, pack) "
      f"= {r['gap_barriers_topk'] * r['barrier_us']:.2f} us of idle DRAM = {r['gap_bytes_node_kb']:.0f} KiB/node prefetchable")
    p(f"L3 survival: gate/up of all experts stream {r['node_gu_mb']:.1f} MB/node before down starts "
      f"(L3 {r['l3_mb']:.0f} MB) -> down lines prefetched at top-k are gone; the last gate/up expert's lines wait behind "
      f"{r['before_last_gu_mb']:.1f} MB")
    p()
    p("| hook | cold start/stream | gap hidden/layer | cold hidden/layer | ceiling/token | TG gain ceiling | t/s after |")
    p("|---|---:|---:|---:|---:|---:|---:|")
    for x in r["rows"]:
        p(f"| {x['hook']} | {x['cold_lat']} x latency | {x['gap_us']:.2f} us | {x['cold_us']:.2f} us | "
          f"{x['per_token_ms']:.3f} ms | **{x['gain_pct']:.2f} %** | {x['tps_after']:.2f} |")
    p()


def selftest(target, sync):
    # DSV4.1 shapes and bytes: 40 x 6 x 3 x 5120 x 2304 x 4.25/8 = 4.51 GB (costmodel.py routed experts)
    r = model_one("dsv41", target, sync, "hier", 2, token_tps=8.84, token_ms=113.2, routed_gb=4.51)
    assert abs(r["gu_slice_kb"] * 1024 - 72 * 5120 * 4.25 / 8) < 1e-6
    assert r["gap_barriers_topk"] == 7 and r["streams_per_layer"] == 18
    best = max(x["gain_pct"] for x in r["rows"])
    assert 0.0 < best < 1.0, best
    g = model_one("glm53", target, sync, "hier", 2, token_tps=4.88, token_ms=205.1, routed_gb=12.74)
    assert g["gap_barriers_topk"] == 6 and g["streams_per_layer"] == 24
    assert g["node_gu_mb"] > 20.0 and r["node_gu_mb"] > 18.0
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS) + ["all"], default="all")
    ap.add_argument("--barrier", choices=["hier", "flat"], default="hier")
    ap.add_argument("--cold-lat-max", type=int, default=2, help="upper-bound DRAM latencies lost per cold stream")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    target = load_json(os.path.join(HERE, "target.json"))
    sync = load_json(os.path.join(HERE, "sync.json"))
    if a.selftest:
        selftest(target, sync)
        return
    out = []
    for key in (sorted(MODELS) if a.model == "all" else [a.model]):
        tps, ms, routed = token_ms_from_costmodel(key, MODELS[key]["profile"], a.barrier)
        out.append(model_one(key, target, sync, a.barrier, a.cold_lat_max, tps, ms, routed))
    if a.json:
        print(json.dumps(out, indent=1))
        return
    for r in out:
        report(r)
    worst = max(x["gain_pct"] for r in out for x in r["rows"])
    print(f"max TG gain ceiling over all rows: {worst:.2f} % -> "
          f"{'below' if worst < 1.0 else 'ABOVE'} the spec's 1 % threshold")


if __name__ == "__main__":
    main()
