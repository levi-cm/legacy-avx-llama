"""Offline task 067/076 shape-only estimate from tools/costmodel/configs (no model file).

The actual loader uses each compatible buffer's padded allocation size, live free
RAM, and a conservative KV estimate. This script is the ideal Design B capacity
cross-check of the final placement policy (task 076):
dense replicas (x4), routed expert row shards (1/4 per node), the Engram/PLE table
row-split by node (1/4 per node, CPU_NUMA_ROWS), token embeddings / output head
single-copy interleaved (1/4 per node) and one full KV copy per node (CPU_NUMA_KV).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm

NODES = 4
NODE_RAM = 256e9

print(f"{'profile':<12} {'model x1':>9} {'dense x4':>9} {'experts':>9} {'engram':>9} {'lookup':>9} "
      f"{'weights':>9} {'KV/node':>9} {'budget':>9} {'used+KV':>9} {'free':>8}  fits  (GB, per node, 128K)")
for key, preset in (("dsv41", "d26"), ("glm53", "q4k")):
    model = cm.load_model(key, None)
    profile = cm.build_profile(model, preset, {}, None, None)
    cost = cm.compute_cost(model, profile, 131072, "sparse")
    classes = {k: v * cm.type_bits(profile[k]) / 8 for k, v in cost.ram["store_params_by_class"].items()}
    experts = classes.pop("experts")
    lookup = classes.pop("head", 0) + classes.pop("embed", 0)
    engram = cost.ram["engram_table_bytes"]
    dense = sum(classes.values())
    kv = cost.ram["kv_bytes_at_ctx"]  # one replica per node (CPU_NUMA_KV)
    total = dense + experts + lookup + engram
    weights = dense + experts / NODES + engram / NODES + lookup / NODES
    budget = NODE_RAM * .95
    used = weights + kv
    print(f"{key + '/' + preset:<12} {total / 1e9:9.3f} {dense / 1e9:9.3f} {experts / NODES / 1e9:9.3f} "
          f"{engram / NODES / 1e9:9.3f} {lookup / NODES / 1e9:9.3f} {weights / 1e9:9.3f} {kv / 1e9:9.3f} "
          f"{budget / 1e9:9.3f} {used / 1e9:9.3f} {(budget - used) / 1e9:8.3f}  {used <= budget}")
    if engram:
        # why the table is row-split: x1 on one node next to that node's share of the rest
        one_node = weights - engram / NODES + engram + kv
        print(f"{'':<12} instead Engram x1 on one node: {one_node / 1e9:.3f} GB on that node, "
              f"x4 replicas: the same on every node (budget {budget / 1e9:.3f}) -> fits={one_node <= budget}")
