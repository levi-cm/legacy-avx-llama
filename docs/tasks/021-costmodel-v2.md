# 021 — Cost model v2: expert replication, sync term, compute penalties

Wave B · branch `task/021-costmodel-v2` · extends `tools/costmodel.py` (#2). Pure Python, no compile.

## Why
The NUMA design (tasks 010 planner, 015 execution) needs numbers the v1 model doesn't give:
- v1 `shard` puts each expert on exactly one node (worst node holds E[max] 2.60 of 6 active experts on
  DSV4.1 → 7.3 t/s vs 9.3 replicate). With 1 TB we can afford **experts ×2** (PLAN §2.1 correction).
- v1 charges a flat 100–150 µs of barriers; the op inventory (#3, `docs/research/op-inventory.md` §7,
  corrected) shows ≈ 4 000 (DSV4.1) / 5 100 (GLM) barriers per token at ≈ 5–10 µs (flat, 32–64 threads) or
  ≈ 1.25 µs (hierarchical).
- v1 has no compute penalty for the fp16 scale lookups (`docs/research/fp16-audit.md`: ≈ 13–18 % of DSV4.1
  TG cycles today, ~0 after repack with fp32 scales).

## Work
1. **Expert replication factor** `--expert-replicas r` (1, 2, 4) with placement "each expert on r distinct
   nodes, balanced" and routing policies: `owner` (fixed copy), `least-loaded` (per token, each active expert
   goes to the least-loaded of its r holders, greedy in descending size), `local-first`. Compute E[max node
   load] per layer exactly or by Monte-Carlo (seeded, ≥ 10^5 samples, report CI) for top-6/384 and top-8/256
   under uniform routing, plus a skewed (Zipf s=0.5, 1.0) routing prior as sensitivity. RAM per node for each r.
2. **Sync term**: per-token node and pack-barrier counts from `docs/research/op-inventory.md` (put them in a
   config, with source lines), barrier cost model `flat(N threads) = N × line_handoff` and `hier = 1.25 µs`
   (cite `target-hardware.md`), plus options for "src1 pack reuse" (task 018: removes pack barriers that
   share src1) and "tiny-node fusion" (÷k nodes). Add the sync time to the memory time (no overlap across a
   barrier) and show both.
3. **Compute penalties**: per ggml type a cycles/weight on SNB for the TG kernel (today vs target; cite the
   audit / uiCA numbers that exist, mark the rest as assumptions), so the model can say when a profile is
   compute-bound per core (e.g. K-quant scale unpacking, fp16 scale lookups).
4. Output a scenario table for DSV4.1 `d26` and GLM `q4k` at ctx 8K/128K: {replicate-dense + experts r=1/2/4}
   × {owner, least-loaded} × {flat, hier barrier} × {fp16-scale LUT, fp32 scales}: TG t/s, the bound, RAM/node.
   Mark the configuration the plan should target.
5. Keep v1 output and `--selftest` passing; add selftests for the new math (e.g. r=4 equals replicate,
   r=1 owner equals v1 shard; E[max] for small cases vs closed form/enumeration).

## Oracle / proof
`python tools/costmodel.py --selftest` passes (old + new checks); PR shows the scenario tables and states
every assumption with its source. No dev-hardware timing (D30).

## Done when
Selftest green, scenario tables in the PR and in `tools/costmodel/README.md`, recommended target
configuration stated with its modelled TG t/s.
