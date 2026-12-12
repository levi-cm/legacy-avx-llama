# 107 — DSA indexer (PP + TG): an inclusive static proof first, a kernel only if ≥ 1 % (v3 indexer levers)

M3 · kernel/analysis · branch `task/107-indexer-inclusive-rates` · GPT 6.3 lane (owner Q-20261212-10: "keep going, 1 worker") · from #93
(`docs/research/perf-budget-v3.md`: "PP indexer · new after 048" and "TG indexer · follow-up to 070")

## Why
Two remaining v3 levers are both bounded by the FP32 indexer dot plus its epilogue:

| Path | Current | Target | Gain |
|---|---|---|---|
| PP indexer (#50 prefill tile) | — | 7.8 MAC/c inclusive | +0.80 % DSV4.1, +1.36 % GLM PP |
| TG indexer (#55 tiling) | ≈ 8 MAC/c for the dot alone | ≥ ~7.4 MAC/c inclusive | needed for +1 %; GLM ceiling +1.48 % TG |

The weighted ReLU score epilogue, conversion and p5 widening/shuffles eat most of the remaining budget. v3 says: defer without an
*inclusive* full-loop proof. Task 106 showed how fast ceilings shrink once measured (ceiling +1.62 % → measured +0.48 %). So this task
measures first. **Gains stay "modelled, unconfirmed" until the field kit runs on the box.**

## Work
1. Extract the complete current GCC loops, dot plus conversion plus score epilogue/reduction, for the PP indexer tile (#50) and the TG
   indexer (#55). Measure uiCA + llvm-mca `-mcpu=sandybridge` MAC/cycle inclusive. Also give MSVC numbers.
2. For each path, design the best plausible schedule (tiling, shorter vector reduction, fused epilogue, fewer converted-row passes),
   measure it statically, and run it through `tools/costmodel.py`.
3. Implement only a path whose static net is **≥ +1 %** on its preset at 128K, keeping indexer scores bit-identical or showing quality
   with KLD. Every other path is a documented stop in `docs/research/indexer-inclusive-rates.md`, plus cost-model sensitivities.

## Oracle / proof
- uiCA / llvm-mca tables before → after, for complete loops.
- If code changed:
  - SDE indexer tests (`test-backend-ops` indexer / DSA cases, the #50/#55 unit tests);
  - `test-spec-batch-invariance`;
  - tiny `glm-dsa` / `deepseek41` logits byte-identical to main (`-t 2`);
  - `python tools/costmodel.py --selftest` PASS.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. D35:
- build only via `scripts/snb-build.sh` (1 slot);
- run only via `scripts/oracle-run.sh` (2 slots), at 1–2 threads;
- no full `scripts/gate.sh`.

For uiCA on the Athlon, use `.dev/ssh/athlon.sh` with `nice` and a scratch dir under `~/lavx-scratch/107/`, deleted afterwards.
