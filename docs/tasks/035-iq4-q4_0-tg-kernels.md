# 035 — IQ4_NL / IQ4_XS / Q4_0 TG path on the #8 pattern (M1 kernel list)

M1 · branch `task/035-iq4-q4_0-tg-kernels` · PLAN §3 M1 ("first TG kernels (MXFP4, Q4_0/IQ4, Q8_0)"), D4.

## Why
PLAN M1 lists TG kernels for MXFP4 (#8, merged), Q8_0 (lane 020) and **Q4_0 / IQ4**. IQ4_NL / IQ4_XS are the usual
4-bit formats of non-K-quant GGUFs (Unsloth's DSV4.1 IQ4_NL Engram variant, IQ4_XS mixes of both target models, and the
dense/small models the server owner may also run, D11). They are the same pshufb-LUT family as MXFP4 (non-linear 16-entry
codebook, 32-element blocks; IQ4_XS adds 6-bit sub-block scales per 256), but with **fp16** block scales read through the
256 KB `ggml_table_f32_f16` today (`docs/research/fp16-audit.md` item 1). Q4_0 is the linear variant (offset 8).

## Work
1. Short design note `docs/research/kernel-iq4-q4_0-tg.md`: reuse #8's R4 layout and kernel structure
   (`ggml/src/ggml-cpu/arch/x86/repack.cpp`, `GGML_REPACK_MXFP4_R4_SNB`) with per-format differences — LUT (IQ4 codebook vs
   MXFP4 values vs Q4_0 linear −8), scale handling: convert fp16 `d` to **fp32 at repack** (state the byte cost vs keeping
   fp16 + converting with #6's SNB converter per block; pick by uiCA and bytes), IQ4_XS sub-block scales pre-multiplied to
   int16. Bytes/weight incl. scales.
2. Repack at load (SNB repack buffer type; one traits type per format, keep separate from 020/025/034's types; rebase before
   PR). `MUL_MAT` + `MUL_MAT_ID`.
3. GEMV n = 1..4 (the #8 kernel shape), larger n: chunked GEMV or the #21 GEMM pattern if merged (dispatch like #21).

## Oracle / proof
- Extend/clone `tests/test-mxfp4-repack.cpp` for the three formats: repacked vs plain `vec_dot` vs scalar reference, many
  shapes, MUL_MAT_ID; integer parts bit-identical (state where fp32 scale conversion changes float rounding vs the plain
  path); under SDE via `bash scripts/oracle-run.sh --sde -- ...`. `test-backend-ops -b CPU --repack` subsets if task 023's
  mode is on main.
- `test-backend-ops -b CPU -o MUL_MAT -p "type_a=(iq4_nl|iq4_xs|q4_0)"` (plain paths unchanged) + `test-quantize-fns` under SDE.
- KLD on tiny models quantized to IQ4_NL / IQ4_XS / Q4_0 from `.dev/models/tiny/*-f32.gguf` (into your tmp/), repack vs
  `--no-repack`, same flags; within noise.
- uiCA `-arch SNB` (Athlon) per format old vs new: cycles and p0 uops per 32×4 weights; margin vs memory bound (≥ 2.5
  weights/cycle/core needed at ~4.5 bpw).
- `bash scripts/gate.sh` PASS; builds via `scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`); runs via `scripts/oracle-run.sh`
  (lock), 1–2 threads. Protocol item 6 (MSVC silently accepts AVX2 intrinsics → SDE).

## Done when
Three formats repacked + GEMV, oracles green, uiCA table per format in the PR.
