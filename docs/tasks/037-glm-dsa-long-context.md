# 037 — GLM-5.3 (glm-dsa) long-context decode path on SNB: top-k gather + sparse attention

Wave B · branch `task/037-glm-dsa-long-context` · D2 (128K–256K must stay fast), D11 (GLM-5.3 matters).

## Why
GLM-5.3 decode at 128K (`docs/research/models.md` §2.5): with DSA the attention reads 2 048 selected tokens × 78 layers
× 576 (MLA latent) ≈ 184 MB/token; the indexer scans 128K × 21 layers × 128-d K (≈ 350 MB/token, fused kernel #16). If any
step falls back to the dense path or scales with the full context (mask building over 128K per head, full-cache casts,
gathers that copy whole rows to F32, per-head re-reads), the token cost explodes (dense fallback ≈ 11.8 GB/token at 128K,
half the weight traffic). Task 026 optimises the FA decode kernel on q8_0 KV; #16 the indexer; nobody owns the end-to-end
path from indexer scores → top-k → gather → sparse attention for `glm-dsa`.

## Work
1. Map the decode graph of `glm-dsa` (`src/models/glm-dsa.cpp`, `src/llama-graph.cpp`, KV cache code, `glm-dsa.attention.
   indexer.types`) at long context on a tiny model with a long KV (`.dev/models/tiny/` glm-dsa; set `n_ctx` ≥ 16K, fill the
   cache with a long prompt or synthetic KV): every node after the indexer, its shapes, the CPU kernel it hits (file:line), and
   bytes/MACs per token as a function of n_ctx and top-k (use `LLAMA_OP_DUMP` #3). Flag every term that scales with n_ctx other
   than the indexer scan itself.
2. Fix the ones that matter on SNB (examples to check: TOP_K over 128K scores — partial selection, not a full sort; mask
   construction over n_ctx per head; gather of selected KV rows — keep q8_0, no F32 staging; sparse FA path — must hit the q8_0
   decode kernel without dequantizing the whole cache). Bit-exact where possible, KLD-checked otherwise.
3. Cost model: per-token attention+indexer bytes for GLM q4k at 8K / 128K / 256K before vs after (extend `tools/costmodel.py`
   only if needed; coordinate with lanes 031/036 that also touch it — rebase and keep all).

## Oracle / proof
- `test-backend-ops -b CPU` for every op you touch (TOP_K, GET_ROWS, FLASH_ATTN_EXT, SET_ROWS, CPY …) under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`, single worker, filtered.
- Long-context tiny-model check: logits / greedy text with sparse attention identical to before your change (or KLD within
  noise), at n_ctx where top-k < n_kv (so the sparse path is really active) — prove it's active (op dump).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`); runs via `scripts/oracle-run.sh`
  (lock), ≤ 2 threads; tiny models only (D29/D30). Lane 026 (FA q8_0 decode) and 016's merged indexer live in `ops.cpp`: keep
  edits apart, rebase before the PR.

## Done when
End-to-end path table with n_ctx scaling, fixes for the context-scaling terms, before/after bytes table in the PR.
