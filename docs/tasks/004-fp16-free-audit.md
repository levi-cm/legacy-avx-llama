# 004 — fp16-free hot paths: audit + bit-exact SNB fp16 conversion

Wave A · branch `task/004-fp16-free-audit` · PLAN §2.4 ("fp16 eliminated from hot paths").

## Background
SNB has no F16C. Mainline converts fp16→fp32 through `ggml_table_f32_f16[1<<16]` (256 KB, misses L1
and L2), and `GGML_F32Cx8_LOAD` does 8 scalar table lookups into a stack array followed by a 256-bit
load (store-forwarding stall). fp32→fp16 is scalar software. See
`docs/research/ik-llamacpp-cpu.md` §3.2 and `ggml/src/ggml-cpu/simd-mappings.h` (~:120-180, :660-700).
fp16 shows up in: quant block scales (`d`/`m` of Q4_0/Q8_0/K-quants… stored as `ggml_half`), the f16
KV cache, F16 weights, fp16 activations, the FA V accumulation (`ggml_vec_mad_f16_f32`), RoPE caches,
and the bf16/f16 dot paths in `vec.cpp`/`vec.h`.

## Goal (two parts, one PR)
**Part 1 — audit (doc):** `docs/research/fp16-audit.md`: every place in `ggml/src/ggml-cpu/` (and
`src/` where it decides cache/tensor types) that converts fp16↔fp32 at runtime on the AVX1 build.
For each: file:line, op/kernel, called per weight / per block / per row / per token, whether it is in
the TG hot path for DSV4.1 (D26 profile: MXFP4 experts + Q8_0 rest) and GLM-5.3, the replacement
(load-time convert to fp32/bf16, SNB SIMD convert, or leave), and an estimate of cycles/token it costs
(use the SNB uop table `docs/toolchain/snb-instructions.csv`). Sort by estimated cost.

**Part 2 — code (bit-exact only):**
1. A **branch-free SIMD fp16→fp32 converter using only SSE2/SSE4.1 integer ops + AVX1 float**,
   producing bit-identical results to `ggml_table_f32_f16` for all 65536 inputs (normals, subnormals,
   ±0, ±inf, NaN payloads: match whatever the table produces). 4 and 8 lanes
   (`__m128` and `__m256` from 128-bit halves). Use it for `GGML_F32Cx8_LOAD`/`GGML_F32Cx4_LOAD` and
   the f16 vec paths on the AVX1 (non-F16C) branch. Keep the scalar `GGML_CPU_FP16_TO_FP32` as is
   unless your converter is also bit-exact and cheaper for single values (it usually isn't).
2. Same for **fp32→fp16** (`GGML_F32Cx8_STORE` etc.): round-to-nearest-even, bit-identical to
   `ggml_compute_fp32_to_fp16` / the current software path for all inputs you can enumerate
   (exhaustive over the 2^32 floats is fine single-threaded if < 10 min under native; otherwise
   exhaustive over all fp16 boundaries ± 2 ulp plus 10^8 random).
3. Model the inner loops with llvm-mca `-mcpu=sandybridge` or uiCA (Athlon, see `docs/tasks/README.md`
   item 7; llvm-mca may not exist there — check, else compile to asm with zig/clang on PCAlina and run
   uiCA on the Athlon): table version vs your version, cycles per 8 values. Put the numbers in the PR.

Do **not** change any tensor/cache defaults or the load path in this task (that is a later D4 repack
task). No change in numerical results is allowed.

## Oracle / proof
- New test `tests/test-fp16-snb.cpp` (add to `tests/CMakeLists.txt`): exhaustive fp16→fp32 (65536) vs
  table, fp32→fp16 vs reference as above, both 4- and 8-lane paths. Run under SDE `-snb`, exit 0.
- `test-quantize-fns` under SDE `-snb` still passes.
- Bit-exactness end-to-end: once task 003's `scripts/kld.sh` is on `main`, run it bit-exact mode (KLD 0,
  top-1 100 %) main-build vs your build on a tiny model with an F16 KV cache (`-ctk f16 -ctv f16`).
  If 003 has not landed yet, compare `llama-perplexity` output logits files byte-for-byte between main's
  baseline build (`.dev/build-snb-msvc/bin` in the main checkout) and yours on the real tiny model in
  `.dev/models/` (or any < 500M GGUF you download per D29). Say which you did.
- `snb_scan.py` on your built `ggml-cpu.dll` (once 001 is merged; otherwise SDE run is the proof).

## Budget
fp16→fp32 8 lanes: ≤ 4 cycles throughput on SNB (uiCA), no p0-heavy sequences if a p1/p5 alternative
exists (p0 is the shared bottleneck for int kernels). State the number you got.

## Done when
Audit doc merged-ready, converter bit-exact on all inputs under SDE, mca/uiCA numbers in the PR.
