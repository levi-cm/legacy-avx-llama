# 041 — FA decode on shared q8_0 K/V rows: split the KV range across threads, keep all heads together

M3 · branch `task/041-fa-decode-kv-split` · follow-up of #28 (task 026), D2.

## Why
#28's heads-as-columns decode kernel (`ggml/src/ggml-cpu/fa-q8_0-hc.h`, `ggml_compute_forward_flash_attn_ext_q8_0_hc` in `ops.cpp`)
splits work by (batch, KV head, head block). With MLA/CSA (one shared latent K/V head) and 32 threads on the target, the head block
shrinks to h = 2 so all threads get work → every K/V row is dequantized and dotted 32× instead of once (64 heads / 2). GLM-5.3 at
128K with DSA reads 2048 selected rows × 78 layers per token; DSV4.1's CSA ~640 positions × 40 layers.

## Work
1. Split the **KV range** across threads instead (each thread: all heads of the KV head over a slice of the visible/selected rows),
   with per-thread online-softmax partials (M, S, VKQ) and one merge (log-sum-exp combine) at the end — mainline's decode
   `n_kv_chunks` path does this for the per-head kernel (`ops.cpp`, "Decode path: n_kv_chunks"); reuse its reduction pattern and
   the existing scratch accounting (`ggml_graph_plan` FA work size: keep `MAX(...)` with #34's prefill term).
2. Choose h (heads per pass) by register/L1 budget, not by thread count; choose the number of KV chunks by thread count and KV
   length (no chunk smaller than a few hundred rows).
3. Must stay within the batch-invariance contract of #27 for n_q ≤ 4 vs n_q = 1? (FA decode with different chunking changes the
   summation order: check `test-spec-batch-invariance` — if chunking depends only on KV length and thread count, not on n_q, the
   1-vs-n contract still holds; prove it.)

## Oracle / proof
- `test-backend-ops -b CPU -o FLASH_ATTN_EXT` q8_0 cases (incl. #28's MLA/MQA/GQA shared-row cases, long KV ≥ 4096) under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`, single worker; `tests/test-fa-q8_0-hc.cpp` extended for the chunk merge.
- `test-spec-batch-invariance` PASS; KLD on tiny `glm-dsa` / `deepseek41` with long contexts (sparse path active), same flags, within
  noise; bytes/MACs per decode token before vs after at 32 threads (model, D30) + uiCA of the merge.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), ≤ 2 threads
  (to exercise the split on PCAlina use 2 threads and a test hook that forces k chunks). Lane 037 (GLM long-context path) works
  nearby in ops.cpp: rebase before the PR.

## Done when
KV-range split with one LSE merge, each shared K/V row read once per token at any thread count, oracles green.
