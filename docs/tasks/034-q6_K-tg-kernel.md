# 034 — Q6_K TG path: SNB repack with pre-multiplied scales + GEMV kernel

Wave B · branch `task/034-q6_K-tg-kernel` · PLAN §2.3/§2.4, D4, D11.

## Why
K-quant GGUFs of both target models (Unsloth `*_K_XL`, GLM-5.3 Q4_K-class, DSV4.1 `q4k` profile) keep the output head
and selected tensors at **Q6_K** (GLM head ≈ 0.78 GB/token; costmodel `q4k` profiles). `ggml_vec_dot_q6_K_q8_K`
(`ggml/src/ggml-cpu/arch/x86/quants.c`, q6_K ~:2639 at M0) on AVX1 unpacks 4+2-bit quants and int8 sub-block scales per
256-block with scalar-heavy code and reads the fp16 `d` through the 256 KB table (`docs/research/fp16-audit.md` item 1).
Lane 025 builds the same thing for Q4_K — reuse its design and helpers once merged.

## Work
1. Short design note `docs/research/kernel-q6_K-tg.md` (or a section in 025's note if merged): R4 layout, 6-bit unpack
   strategy on SSSE3 (pshufb/shift/or), int16 sub-block scales pre-multiplied, fp32 `d`, activation `q8_K` (AVX1 since
   #15), port budget, bytes/weight incl. scales (≤ +3 % of 6.5625 bpw or justify).
2. Repack at load in the SNB repack buffer type (pattern of #8 / 020 / 025 — keep your type separate, rebase before PR),
   `MUL_MAT` and `MUL_MAT_ID`.
3. GEMV n = 1..4 columns, 4 rows per pass, fallback n > 4.

## Oracle / proof
- Own unit test (pattern `tests/test-mxfp4-repack.cpp`): repacked vs plain `ggml_vec_dot_q6_K_q8_K` vs scalar reference;
  integer parts bit-identical; under SDE via `bash scripts/oracle-run.sh --sde -- ...`; plus
  `test-backend-ops -b CPU --repack -o MUL_MAT -p "type_a=q6_K"` if task 023's `--repack` mode is on main.
- `test-backend-ops -b CPU -o MUL_MAT -p "type_a=q6_K"` + `test-quantize-fns` under SDE.
- KLD on tiny models quantized with a Q6_K head/tensors (`llama-quantize --output-tensor-type q6_k` on
  `.dev/models/tiny/*-f32.gguf`), repack vs `--no-repack`, same flags; within noise.
- uiCA `-arch SNB` (Athlon) old vs new: cycles and p0 uops per 256×4 weights; margin vs the memory bound
  (Q6_K at 30 GB/s/socket on 8 cores ≈ 1.6 weights/cycle/core needed; target ≥ 3.2).
- `bash scripts/gate.sh` PASS; builds via `scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`); runs via
  `scripts/oracle-run.sh` (lock), 1–2 threads. Protocol item 6: MSVC silently accepts AVX2 intrinsics — run under SDE.

## Done when
Design note + repack + kernel, oracles green, uiCA table and margin in the PR.
