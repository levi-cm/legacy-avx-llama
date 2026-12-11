# 045 — PP GEMM for the Q4_0 / IQ4_NL / IQ4_XS R4 repacks (protocol 6b)

M3 · branch `task/045-iq4-q4_0-pp-gemm` · follow-up of #33 (task 035).

## Why
#33's R4 repacks (Q4_0, IQ4_NL, IQ4_XS) run n > 4 as chunked 4-column GEMV, re-decoding weights per chunk. Protocol 6b: a
repack must not make prompt processing slower than the plain path (llamafile tinyBLAS Q4_0/IQ4_NL, tiled IQ4_XS GEMM). #25
showed the pattern (Q4_K repack PP 10.65 MAC/cycle vs 6.42 plain); #21 the MXFP4 GEMM.

## Work
1. uiCA PP rate at n = 512 for today's #33 path vs the plain paths, per format (table).
2. GEMM on the R4 layouts (decode once per 4-row block, 8-column tiles like #21, fp16 scales via the #6 converter, IQ4 signed
   codebook with psignb as in #33), dispatched only for n > 16 (`GGML_CPU_BATCH_INVARIANT_N`, #27).
3. Bit-exact integer parts vs GEMV and the scalar reference (extend `tests/test-iq4-q4_0-repack.cpp`), duplicate-id MUL_MAT_ID cases,
   `--repack` tbo groups, KLD at ubatch 512 vs `--no-repack` with `scripts/kld.sh` (#37), `bash scripts/gate.sh` PASS.

## Done when
PP at n = 512 ≥ the plain path for all three formats (uiCA table), oracles green.
