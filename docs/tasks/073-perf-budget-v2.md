# 073 — Performance budget v2: re-render #48 after the M1/M2 merges and re-rank what is left

Analysis (cost model + docs only) · branch `task/073-perf-budget-v2` · builds on #48 (task 064: `docs/research/perf-budget-m1.md`,
`tools/costmodel.py --m1-budget`) and everything merged since its base `eaac0bb`.

## Why
#48 was computed before: #42 (NUMA-aware repack), #49 (Q4_K / Q4_0 / IQ4 NUMA opt-in — its top GLM lever), #31 (Q6_K R4), #35 (GLM-DSA
FA walks only the sparse mask columns), #47 (mHC mix fusion), #50 (indexer prefill tile), #51 (FA prefill SNB path **back ON by default**
after task 046), #45 (n = 4 compute margins). The orchestrator needs the current numbers and a fresh ranking for the next wave.

## Work
1. Update `tools/costmodel.py` so its defaults match main (cite file:line per change): Q4_K/Q4_0/IQ4 placed (replicas + row-shards),
   Q6_K R4 (and NUMA if 069 merged), #35's sparse FA column walk (no full mask scan), mHC barriers after #47, indexer prefill 7.0 MAC/c
   (#50), FA prefill path as the PP default (#34 rates), and #45's small-batch rates. Keep `--selftest` passing; extend it.
2. Re-render the TG and PP tables of #48 for DSV4.1 d26 and GLM-5.3 q4k at 4K / 32K / 128K (32 and 64 threads), with the per-op tables.
3. Re-rank the remaining levers (gain, confidence, effort, covering task: 041, 043, 055, 068, 069, 070, …, or "new"). Flag < 1 % ones.
   Include the workload levers (DSpark / MTP depth, streams) with #45's n-column rates.
4. A short "M1 summary numbers" block the orchestrator can quote in the M1 report (modelled, conditional, D30 wording).

## Oracle / proof
- `python tools/costmodel.py --selftest` PASS; `python tools/costmodel.py --m1-budget` reproduces the tables.
- No engine change, no model runs, no PCAlina timings (D30). `bash scripts/gate.sh` PASS (Python-only change; the gate still builds).

## Done when
`docs/research/perf-budget-m1.md` gains a dated v2 section (or a new `perf-budget-v2.md`) matching main, with a ranked lever list.
