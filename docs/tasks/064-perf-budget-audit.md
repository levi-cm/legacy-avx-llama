# 064 — Target performance budget after M1: where the token goes now, and the ranked M2/M3 lever list

Analysis (no engine change) · branch `task/064-perf-budget-audit` · builds on #2/#10 (costmodel v1/v2), #3 (op inventory), and every
merged kernel/NUMA PR (`docs/STATUS.md` "Done").

## Why
`tools/costmodel.py` and `docs/research/*` were written piecemeal while ~40 PRs landed: hierarchical barrier (#19), NUMA replicate +
expert row-shard (#18/#29/#42), SNB kernels for MXFP4/Q8_0/Q4_K/Q4_0/IQ4 TG and PP (#8/#21/#25/#32/#33/#39), fused MoE (#17), src1
pack reuse (#23), indexer fusion (#16), FA decode (#28), spec decoding (#27), autotune (#26). The orchestrator needs one current,
consistent budget to plan M2 (fast TG) and M3 (prefill), instead of per-PR deltas.

## Work
1. Reconcile `tools/costmodel.py` with what is merged: for each merged lever, check the model has the switch/default that matches the
   code (e.g. dense replicas ×4 vs row-split from #42, `rows` routing, hier barrier, which formats have SNB kernels + NUMA opt-in,
   src1 pack reuse, router/mHC not yet fused). Fix the model where it disagrees with the code; cite file:line for each.
2. Per-token **TG** budget for DSV4.1 d26 and GLM-5.3 q4k at ctx 4K / 32K / 128K, 32 threads (and 64 HT if autotune might pick it):
   bytes per node (local/remote), compute-bound vs memory-bound per op class, sync (barriers × cost + imbalance), and the gap to the
   roofline ideal. Same for **PP** at ubatch 512/2048 for a 128K prompt (time to first token).
3. A ranked lever list (expected t/s gain, confidence, effort, which existing task covers it: 041, 043, 046, 048, 055, 056, 059, 060,
   063, …, or "new"). Flag levers that the model says are < 1 % so the orchestrator stops them.
4. Uncertainties that only the box can settle (field kit, task 029/038): list which kit measurements would change the ranking.

## Oracle / proof
- `python tools/costmodel.py --selftest` passes (extend it for every model fix). No PCAlina timings (D30); no model runs needed.
- `docs/research/perf-budget-m1.md` with the tables and the ranked list; `docs/research/target-hardware.md` constants unchanged unless
  you cite a source.
- `bash scripts/gate.sh` PASS if you touch `tools/` (Python only: the gate still builds; fine).

## Done when
One current TG + PP budget for both target models with a ranked, sourced lever list the orchestrator can turn into tasks.
