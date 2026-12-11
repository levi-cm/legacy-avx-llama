# 070 — Lightning-indexer decode: more MACs per cycle (row/head blocking), same results

M2 · branch `task/070-indexer-tg-tiling` · builds on #16 (task 016: fused indexer, `ggml_compute_forward_lightning_indexer_fused`,
`ggml_indexer_dots`, `ops.cpp` ≈ 13826–14215), #45 (kernel margins §1 "Indexer"), #48 (perf budget), lane 048 (indexer **prefill**
GEMM — different path, coordinate).

## Why
#48: the indexer scan at decode is **compute-bound** — DSV4.1 3.2 ms, GLM-5.3 22.2 ms per token at 128K (≈ 5 % of GLM's token).
#45: q8_0 K rows run at 5.48 MAC/cycle (747 cycles per 128-wide row × 32 heads incl. dequant/reduce; dot part 10 cycles per 8 elements
× 4 rows × 2 heads), f16 4.52, bf16 5.51; AVX1 FP peak is 8 MAC/cycle (one 256-bit mul on p0 + one add on p1 per cycle, no FMA).
2× is the ceiling; ~1.4× is a realistic target (GLM TG ≈ +1.5–2.5 %, DSV4.1 ≈ +1 %).

## Work
1. Profile the current loop on the target compiler (GCC 14 `-march=sandybridge` on the Athlon, uiCA + llvm-mca) and MSVC: where the
   cycles go (dequant/convert, memory-operand folding, the 4-row × 2-head dot block, the horizontal reduce, ReLU/weights epilogue).
2. Re-block for SNB: e.g. more K rows per pass so each q-head vector load is reused, accumulators kept in registers across heads
   (16 ymm), conversion of a K row once into an L1 scratch reused by all 32 heads, reduce deferred. **Results must stay bit-identical**
   to the current fused path (same per-(row, head) summation order) — or, if a reorder is unavoidable, prove with `kld-truth.sh` that
   selection quality is unchanged and explain why; bit-identical is strongly preferred (top-k selection is discrete).
3. Keep f16 / bf16 / q8_0 K variants; AVX1 only (no FMA/F16C), integer SIMD 128-bit.

## Oracle / proof
- `test-backend-ops -b CPU -o LIGHTNING_INDEXER` (and the indexer cases of `test-snb-tiny-ops`) under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`, single worker; bit-identical vs the previous build's output on the same inputs.
- uiCA/llvm-mca cycles per row before/after on GCC (Athlon `~/lavx-scratch/070/`, `nice -n 19`, delete when done) and MSVC.
- `bash scripts/kld.sh --mode bitexact` main vs PR on tiny `glm-dsa` and `deepseek41` (q8_0) at a context where the sparse path is active.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Indexer decode ≥ 1.3× MAC/cycle on the GCC loop, bit-identical (or truth-equivalent with a documented reason), gate green.
