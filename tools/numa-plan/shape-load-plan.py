"""Offline task 067 shape-only estimate from tools/costmodel/configs (no model file).

The actual loader uses each compatible buffer's padded allocation size, live free
RAM, and a conservative KV estimate. This script is the ideal Design B capacity
cross-check: dense replicas, expert row shards and single-copy lookup/head.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm

for key, preset in (("dsv41", "d26"), ("glm53", "q4k")):
    model = cm.load_model(key, None)
    profile = cm.build_profile(model, preset, {}, None, None)
    cost = cm.compute_cost(model, profile, 131072, "sparse")
    classes = {k: v * cm.type_bits(profile[k]) / 8 for k, v in cost.ram["store_params_by_class"].items()}
    experts = classes.pop("experts")
    single = classes.pop("head", 0) + classes.pop("embed", 0) + cost.ram["engram_table_bytes"]
    dense = sum(classes.values())
    kv = cost.ram["kv_bytes_at_ctx"]
    weights = dense + experts + single
    budget = 256e9 * .95 - kv
    used = dense + experts / 4 + single / 4
    print(f"{key}/{preset} config={model.source} ctx=131072: model={weights / 1e9:.3f} GB; "
          f"dense x4={dense / 1e9:.3f} GB/node; expert rows={experts / 4e9:.3f} GB/node; "
          f"single-copy lookup/head={single / 4e9:.3f} GB/node; KV x1={kv / 1e9:.3f} GB "
          f"(reserve full on each node); total weights/node={used / 1e9:.3f} GB; "
          f"budget={budget / 1e9:.3f} GB; feasible={used <= budget}")
