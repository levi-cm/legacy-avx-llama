# 100 — Performance budget v3: re-render after the M2 kernel merges and propose the next kernel tasks

Analysis (cost model + docs only) · branch `task/100-perf-budget-v3` · Sol lane (D36: medium) · builds on #64/#73
(`docs/research/perf-budget-v2.md`, `tools/costmodel.py --m1-budget`) and on #81 (092, FA decode KV split in the model).

## Why
v2's ranked levers are all merged or stopped (041 #66, 043 #69, 068 #58, 069 #54, 070 #55; 063/066 stopped < 1 %). Merged since v2,
or merging now:
- #73 (Q8_0 R4 for DSV4.1's 3-D `wo_a`) and #75 (FA decode: 4 V rows per pass, uiCA −16…−23 %);
- #86 (083, GCC Q4_K GEMV spills), #90 (091, GLM sparse prefill shared column lists) and #92 (084, GLM MTP drafts on DSA top-k)
  if they are merged by the time you start (check `git log`);
- #82 (088) calibration plumbing (`--target`).

The orchestrator needs current numbers and the next 3–5 kernel/engine tasks with modelled gains to decide the next wave. Under D36
Codex usage is paced, so only levers ≥ 1 % (1 % stop rule) are worth a lane.

## Work
1. Make `tools/costmodel.py` defaults match current main (cite `file:line` for each change):
   - #73: `wo_a` runs on Q8_0 R4, TG and PP;
   - #75: the new FA decode V-accumulate cycles from its PR table;
   - #86 / #90 / #92 where merged.

   Keep `--selftest` passing and extend it for every new term.
2. Re-render TG and PP for DSV4.1 d26 and GLM-5.3 q4k at 4K / 32K / 128K (32 threads), with the per-op tables. Diff against v2's
   numbers and explain every change larger than 1 %.
3. Re-rank what is left, by gain, confidence, effort and covering task ("new" if none). Required candidates:
   - v2's PP sensitivities: FA dot throughput ×2 (GLM 11.8 %), indexer PP ×2 (GLM 6.3 %);
   - the residual of the Q8_0 GEMM 6.76 → 8 MAC/c stretch and of Q4_K GEMM to 11 MAC/c, against what #69 / #58 reached;
   - the Q6_K PP GEMM (#74's 6b breach);
   - MTP depth 1 vs 2, and DSpark depth 2–3.

   For each lever ≥ 1 %, say what bounds it (port 0/1/5 uops, loads, shuffles, cache, barriers) and the most plausible SNB kernel
   change. Use uiCA / llvm-mca `-mcpu=sandybridge` on the current loop where that decides feasibility.
4. Draft spec stubs for the top 3–5 levers in the PR body, not as files: Why / Work / Oracle / Done when, with numbers.
   The orchestrator turns them into `docs/tasks/1NN-*.md`.

## Oracle / proof
- `python tools/costmodel.py --selftest` PASS; `python tools/costmodel.py --m1-budget` reproduces the new tables.
- No engine change, no model runs, no PCAlina timings (D30). No full `scripts/gate.sh` run (D35: the orchestrator gates; this is
  Python + docs only).

## Done when
`docs/research/perf-budget-v3.md` matches main, with a ranked lever list and spec stubs for the next wave.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. D35 load cap: this task needs no build. If you run uiCA / llvm-mca / objdump, run them
under `nice` with `timeout`, one at a time. Nothing heavy on PCAlina.
