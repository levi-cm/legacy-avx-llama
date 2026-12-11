# 030 — MXFP4 prompt-processing GEMM for SNB (repacked layout)

M3 · branch `task/030-mxfp4-pp-gemm` · PLAN §2.4 (PP GEMM), research `docs/research/ik-llamacpp-cpu.md` §5.2,
follow-up of #8.

## Why
#8 added the SNB MXFP4 R4 layout and a 1–4-column GEMV; batches > 4 run it in chunks of 4 columns, which re-reads the
weights `n/4` times and re-decodes the nibbles every time. PP is compute-bound on the target (cost model: DSV4.1 PP ceiling
≈ 40 t/s int8 realistic, 744 GMAC/s total, p0 is the shared bottleneck). The research design: decode each weight block
once into an SNB-friendly unsigned intermediate (U4S: nibble → unsigned int8 via pshufb LUT + offset, int16 scales),
then multiply against many activation columns with `pmaddubsw`/`pmaddwd`, chaining `paddw` where safe
(≈ 12.7 MAC/cycle vs 7.1 for Q8×Q8, §5.2), with multi-column A reuse (ik's `mul_mat_NxM` idea).

## Work
1. Design note `docs/research/kernel-mxfp4-pp.md`: tile shape (rows × columns × K-blocks) sized for 32 KB L1 / 256 KB L2,
   decode-once strategy, unsigned-offset trick + bsum correction, int16 E8M0-derived scale handling (exact? state the
   rounding), register budget (16 xmm/ymm), p0 uops per MAC, expected MAC/cycle by uiCA, and when it beats the 4-column
   GEMV (crossover n).
2. Kernel for `MUL_MAT` and `MUL_MAT_ID` (per-expert row groups at ubatch 64–512) on the #8 repacked layout, AVX1 float +
   128-bit integer only. Dispatch: n ≤ crossover → #8 GEMV, else the GEMM.
3. Threading: same chunking/work split as today; no new barriers.

## Oracle / proof
- Extend `tests/test-mxfp4-repack.cpp`: GEMM vs GEMV vs scalar reference for n ∈ {5, 8, 16, 64, 512}, MUL_MAT_ID with
  uneven expert row counts; integer parts bit-identical; under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
  If task 023 (`test-backend-ops --repack`) is on main, run its MXFP4 MUL_MAT/MUL_MAT_ID subset too.
- KLD: tiny `deepseek41`/`qwen3moe` MXFP4-expert models, prompt of ≥ 256 tokens at ubatch 512, repack vs `--no-repack`,
  same flags; within noise.
- uiCA `-arch SNB` (Athlon) of the inner tile: MAC/cycle, p0 uops/MAC; modelled PP tok/s on the target for DSV4.1 d26
  (cost model compute side) before/after.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads. Mind protocol item 6
  (MSVC silently accepts AVX2 intrinsics — run under SDE).
- Lanes 022 (fused MoE gate/up, Opus) and 020/025 (Q8_0/Q4_K repack) touch the repack files: keep the GEMM in its own
  functions, rebase before the PR.

## Done when
Design note + GEMM + dispatch, oracles green, uiCA and modelled PP table in the PR.
