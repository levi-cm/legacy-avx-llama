# 055 — NUMA placement of the KV cache and the single-copy tensors

M2 · branch `task/055-kv-placement` · Opus lane · #18 follow-up ("explicit placement of single-copy weights + KV").

## Why
Under `--numa replicate` (#18) + row-sharded experts (#29), dense weights are per-node copies and experts are node row ranges, but the KV
cache (GLM-5.3 at 128K ≈ 6–12 GB, DSV4.1 small but with SWA ring + indexer cache), the Engram table (203 GB MXFP8, planner: shard-rows),
token embedding and other single-copy tensors are allocated wherever first-touch puts them — typically node 0 → cross-socket reads for
3 of 4 nodes on every attention step.

## Work
1. Decide per buffer (cost model + design B's static splits): KV — replicate (writes ×4 per token, reads local) vs split by head/KV-range
   matching the FA decode/prefill thread split (task 041 is changing the decode split to KV ranges — coordinate) vs interleave; Engram table —
   row-shard per #22's plan with each node's rows `mbind`-ed; embeddings — replicate (small) or interleave.
2. Implement the chosen placement behind `--numa replicate` (fake-node mode for tests), byte-identical logits, poison test proving each node
   reads its own KV range / Engram rows, Athlon native `numa_maps` check.
3. Cost-model the effect at 8K/128K for both models. `bash scripts/gate.sh` PASS. Builds/runs via the locks; ≤ 2 threads; tiny models.
