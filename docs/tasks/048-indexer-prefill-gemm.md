# 048 — Lightning indexer at prefill as a GEMM (#34 lever 4)

M3 · branch `task/048-indexer-prefill-gemm` · D2.

## Why
#34's prefill model: the indexer scan is O(n_q × n_kv) and at 256K costs ≈ 4–6 % of the prompt time (GLM-5.3 21 indexer layers,
DSV4.1 8 sources). #16 fused the indexer for decode (row-outer, heads-inner, 2 heads per pass). At prefill, many query rows
share each K row → a tiled GEMM (query rows × K rows, heads folded) reuses K from L1/L2 across query rows.

## Work
1. Prefill path in `GGML_OP_LIGHTNING_INDEXER` (`ops.cpp`, #16): for n_q ≥ 17 (batch-invariance bound) tile over query rows × K rows,
   K converted once per tile (f16/bf16/q8_0 exact conversions as in #16), masked tiles skipped; decode path unchanged.
2. Bit-exact vs #16's path per output, or KLD-checked if the summation order changes (`scripts/kld.sh`, #37).
3. `test-backend-ops -b CPU -o LIGHTNING_INDEXER` (add prefill shapes: n_q 64/512, kv 4K) under SDE; uiCA of the tile; modelled
   prefill gain at 128K/256K via `tools/costmodel.py --prefill`; `bash scripts/gate.sh` PASS.
