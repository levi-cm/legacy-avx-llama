# 043 — Q8_0 prompt-processing GEMM on the #32 Q8_0_R4 layout

M3 · branch `task/043-q8_0-pp-gemm` · from #34 (task 039) lever #2, protocol item 6b (repacks must not slow PP).

## Why
A repacked weight can only be read by its repack kernels, so #32's `CPU_SNB_Q8_0` also handles prompt processing: today its
n > 4 path is a per-column int8 loop at **4.44 MAC/cycle** (uiCA, #34's measurement), below the plain llamafile tinyBLAS
Q8_0 path it replaced and far below the §5.2 design ceiling. On the target the #32 buffer is currently stepped aside under
`--numa replicate`, but task 040 makes it compose with NUMA placement — then Q8_0 PP (≈ 40 % of DSV4.1 d26 PP MACs: attention +
shared expert) would get slower. #34 models +16–22 % DSV4.1 prefill from a proper Q8_0 GEMM.

## Work
1. GEMM kernel on the Q8_0_R4 layout (`ggml/src/ggml-cpu/arch/x86/snb-q8_0-gemv.h` / `snb-q8_0.cpp`, #32): decode-free (Q8_0 is
   already int8), multi-column reuse (4 rows × 4–8 columns per tile), `pmaddubsw` with the sign trick or `pmaddwd` on
   sign-extended values — pick by uiCA; fp16 `d` converted per block in registers (#6 converter, bytes rule 6a: no layout change);
   target ≥ 8 MAC/cycle/core by uiCA (state the p0 budget).
2. Dispatch: n ≤ 4 → #32 GEMV (unchanged, keeps #27's batch invariance up to 16 tokens — **for 5 ≤ n ≤ 16 keep the per-column
   path** so verify batches stay bit-identical to n = 1 decode; GEMM only for n > `GGML_CPU_BATCH_INVARIANT_N`), n > 16 → GEMM.
3. Prove PP at n = 512 is faster than both #32's current loop and the plain tinyBLAS path (uiCA MAC/cycle table) — protocol 6b.

## Oracle / proof
- Extend `tests/test-q8-0-tg-snb.cpp`: GEMM vs GEMV vs scalar reference for n ∈ {17, 32, 64, 512}, odd tails; integer parts
  bit-identical; under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
- `test-spec-batch-invariance` still PASS (n ≤ 16 unchanged); `tbo.sh --sde-subset` (incl. the Q8_0 `--repack` groups) PASS.
- KLD repack vs `--no-repack` at ubatch 512 on tiny Q8_0 models (`.dev/models/tiny/*-q8_0.gguf`), same flags; within noise.
- `bash scripts/gate.sh` PASS; builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), ≤ 2 threads.
- Task 040 (Opus) reworks how repack buffers compose with NUMA in parallel: keep the kernel/dispatch change local, rebase before PR.

## Done when
Q8_0 PP GEMM ≥ 8 MAC/cycle (uiCA) with n > 16 dispatch, oracles green, PP-not-slower table in the PR.
