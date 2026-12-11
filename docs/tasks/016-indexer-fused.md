# 016 — Fused lightning-indexer kernel (no F32 staging of the indexer K cache)

Wave B · branch `task/016-indexer-fused` · from `docs/research/op-inventory.md` §8.2 #1 and #4 · D2
(128K–256K context must stay fast).

## Why
`GGML_OP_LIGHTNING_INDEXER` (`ggml/src/ggml-cpu/ops.cpp` ~:12954, :12971-12977) converts **every** row of the
indexer K cache to F32 into a per-thread scratch, then dots the 32 heads one at a time, and scores masked
rows before masking them. GLM-5.3 at 128K: K = 21 layers × 128K × 128 × 2 B = 688 MB read + ≈ 1.4 GB F32
scratch write+read per token ≈ 6 % of the 23.1 GB/token. DSV4.1 at 128K: 8 indexer layers × ≥ 16K
candidates → ≈ 0.5–1 GB. The unfused path (`deepseek41.cpp` ~:742-748, `LLAMA_DSV41_SPARSE=0` or non-F16
mask) casts `ik` to F32 too (≈ 320 MB/token at 16K candidates).

## Work
1. Read the op's exact semantics (scale, ReLU/weights per head, mask handling, output layout, which K
   types occur: F16/BF16/FP8/Q8_0/MXFP4 per model and cache type) and write them down in the PR.
2. New CPU kernel: per K row, convert in registers (AVX1 float + 128-bit integer; no F16C — for F16 K use
   the bit-exact SNB fp16 conversion if task 004 has landed, otherwise the existing table path), compute
   all 32 head dots for that row while the row is in L1 (row-outer, heads-inner), apply per-head weights
   + ReLU + sum, skip rows the mask excludes **before** computing (no work on masked rows). Multi-row
   blocking so the 32 query heads (32 × 128 F32 = 16 KB) stay in L1 and K streams once.
3. Thread split over rows, no extra barrier; keep output identical in layout.
4. Keep the old path reachable for A/B (`GGML_INDEXER_REF=1` env or the CPU `use_ref` mode).

## Oracle / proof
- `test-backend-ops -b CPU -o LIGHTNING_INDEXER` (all shapes/types it has; add cases for the K types and
  masks the two models use if missing) under SDE via `scripts/oracle-run.sh --sde`, single worker.
- Numerics: summation order inside a head dot may change → report max abs/rel diff vs the reference path
  and run `scripts/kld.sh` (task 003; if not on `main` yet use `llama-perplexity --kl-divergence` directly)
  on tiny `deepseek41` and `glm-dsa` models from `.dev/models/tiny/` with a context long enough that the
  indexer selects (≥ 2× top-k positions); KLD within the 003 noise floor, top-1 ≥ 99 %.
- Bytes/token before vs after for both models at 128K from `tools/costmodel.py` + your measured scratch
  sizes; uiCA (`-arch SNB`, Athlon) for the inner loop: cycles per K row (128 elems × 32 heads).
- Builds via `scripts/snb-build.sh` (lock); all runs via `scripts/oracle-run.sh` (lock), 1–2 threads.

## Done when
Fused kernel + tests + KLD + bytes/uiCA table in the PR; old path still selectable.
