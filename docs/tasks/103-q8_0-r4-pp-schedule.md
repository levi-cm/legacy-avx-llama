# 103 — Q8_0 R4 PP GEMM: tighter schedule toward the p0 bound (DSV4.1 PP lever 4 of perf budget v3)

M3 · kernel · branch `task/103-q8_0-r4-pp-schedule` · Sol lane (D36 medium) · from #93 (`docs/research/perf-budget-v3.md`, lever 4), follow-up of
#69 (task 043) and #73 (task 081)

## Why
#69's Q8_0 R4 PP tile runs 75.75 cycles per 512 MAC (6.76 MAC/c, GCC uiCA). Its 32 `pmaddubsw` + 32 `pmaddwd` + 4 scale multiplies
occupy port 0 for 68 cycles, so this arithmetic is bounded at 7.53 MAC/c. Dense Q8_0 dominates DSV4.1 prefill: **7.30 MAC/c (≤ 70.14
cycles) gives +3.45 % DSV4.1 PP at 128K/U512**, and the p0 bound would give +4.83 %. GLM is unaffected.

## Work
1. `ggml/src/ggml-cpu/arch/x86/snb-q8_0.cpp` (the #69 tile, also used for the 3-D `wo_a` of #73):
   - shorten the critical path: independent accumulators, load/scale scheduling, and the lifetime of the block-scale products;
   - check where the non-p0 cycles go (loads on p2/p3, p5 shuffles, dependency chains) with uiCA and llvm-mca `-mcpu=sandybridge`
     on the **complete** GCC loop, including the block-scale epilogue, and on MSVC.
2. Keep the byte-neutral R4 layout (6a). Keep the per-column path for n ≤ 16 (batch invariance) and the dispatch rules of #69/#73.
   No new quantized bytes.
3. If the accumulation order changes, show quality with `scripts/kld-truth.sh` on real SmolLM2-135M Q8_0 (ratio ≤ 1.25 to the F32 truth).

## Oracle / proof
- uiCA + llvm-mca before → after on the full tile (GCC and MSVC). The target is ≤ 70.14 cycles per 512 MAC on GCC, and no regression in
  tails or packing in the model.
- SDE: `test-backend-ops -b CPU --repack` MUL_MAT Q8_0 cases (2-D R4, batched/permuted `wo_a`, n = 17…512, tails), `test-q8-0-tg-snb`,
  `test-numa-repack` Q8_0 rows; `test-spec-batch-invariance` for 5…16 columns.
- `tools/costmodel.py`: new rate, ≥ +1 % DSV4.1 PP at 128K/U512 after amortized overhead.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. Under **D35**:
- build only what you need via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots) at 1–2 threads with tiny models;
- **no full `scripts/gate.sh`**.
