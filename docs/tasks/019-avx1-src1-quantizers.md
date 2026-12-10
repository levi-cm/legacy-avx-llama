# 019 — AVX1 activation quantizers (`quantize_row_q8_K` and friends), bit-exact

Wave B · branch `task/019-avx1-src1-quantizers` · from `docs/research/op-inventory.md` §5.

## Why
`quantize_row_q8_K` on x86 is just `quantize_row_q8_K_ref` (`ggml/src/ggml-cpu/arch/x86/quants.c` ~:505):
scalar. It packs src1 for every K-quant matmul (Q2_K..Q6_K, IQ4_XS, the i-quants) — ≈ 1 060 passes over a
6 144-float activation per GLM-5.3 token at Q4_K (op-inventory §5), and for DSV4.1 when attention/shared
are K-quants. Other `from_float` packers used on the AVX1 build (q8_0, q8_1, the MXFP4/NVFP4 activation
side) may also be scalar or AVX2-only.

## Work
1. Inventory every `from_float` / `vec_dot_type` quantizer reachable from `type_traits_cpu`
   (`ggml-cpu.c` ~:220-420) on the AVX1 build: implementation in use (AVX1 / scalar / AVX2-gated), file:line.
2. AVX1 implementations for the scalar ones that matter (at least q8_K; then any other that is scalar on
   AVX1): 256-bit float for abs-max/scale, 128-bit integer for packing/bsums. **Bit-identical** to the
   reference: same max-abs selection (sign handling of `quantize_row_q8_K_ref` included), same scale
   arithmetic order, same rounding (the ref uses `nearest_int` = round-half-even; `cvtps2dq` under the
   default MXCSR is also RNE — verify on edge cases), same `bsums`.
3. Keep `_ref` untouched (it is the reference path).

## Oracle / proof
- Unit test `tests/test-q8k-snb.cpp` (or extend `test-quantize-fns`): random + adversarial rows (all
  zeros, single spike, ±max ties, values at exact .5 after scaling, denormals, large magnitudes) → packed
  bytes identical to `_ref`; under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
- `test-quantize-fns` and `test-backend-ops -b CPU -o MUL_MAT -p "type_a=q4_K"` (and q6_K, iq4_xs) under
  SDE, single worker.
- Bit-identical `llama-perplexity` output on tiny `glm-dsa` Q4_K model (`.dev/models/tiny/`) vs main's build.
- llvm-mca/uiCA (Athlon, `docs/tasks/README.md` item 7): cycles per 256-element block old vs new.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.
- Tasks 004/014/017 edit `vec.*`/`simd-mappings.h`/op files in parallel; stay in the quantizer functions.

## Done when
Inventory + bit-exact AVX1 quantizers + tests under SDE + mca table in the PR.
