# 026 — Flash-attention decode on the default q8_0 KV cache (SNB)

Wave B · branch `task/026-fa-q8_0-decode` · D8 (KV q8_0 is the default since #5), D2 (128K–256K), research
`docs/research/ik-llamacpp-cpu.md` §3.4 / §5.5.

## Why
Since #5 every model runs with `-ctk q8_0 -ctv q8_0` and flash-attn on. The CPU FA decode path
(`ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_flash_attn_ext_f16_one_chunk` ~:8989-9180) does, per query
row and per KV row: `kq_vec_dot` (q8_0 × q8_0 of the quantized Q, fp16 block scales via the table — fp16 audit item 1),
then for V `v_to_float(v_data, V32, DV)` (dequantize the whole V row to a scratch F32) + `ggml_vec_mad_f32`.
For MLA/latent-KV models (GLM-5.3 `glm-dsa`: one 576-d latent, 64 heads after absorption; DSV4.1 CSA: one 512-d
latent) **every head re-reads and re-dequantizes the same latent row** (research §3.4: no heads-as-columns
path). GLM at 128K with DSA top-2048: 64 heads × 2048 × 576 × 2 MACs × 78 layers ≈ 12 GMAC/token, ≈ 3–5 % of the
token on the target and much more at prefill.

## Work
1. Map exactly what runs on the AVX1 build for decode (n_q = 1..4) with q8_0 K/V for `glm-dsa`, `deepseek41`,
   `llama` (GQA): which branch (`use_split_kv_path`, tiled, one_chunk), how Q is quantized, per-row conversions,
   where heads share K/V rows. Use the tiny models in `.dev/models/tiny/` and `LLAMA_OP_DUMP` (#3).
2. **V side**: replace dequantize-to-scratch + mad by a fused q8_0 `mad` (`y += s · dequant(v)` per block, AVX1 float,
   scale per block in fp32) — no scratch write/read.
3. **Heads-as-columns** for shared K/V rows (MQA/MLA and GQA groups): process all query heads that share a KV row
   while the row is in registers/L1 (K: one q8_0 row × H quantized Q vectors; V: one row → H accumulators), online
   softmax per head unchanged. Keep the per-head path for anything else.
4. fp16 block scales of q8_0 KV rows: convert per block once (or use the SNB fp16 converter from #6) — no table
   lookups in the inner loop.
5. Numerics: online-softmax math unchanged; summation order inside dot products may change → KLD.

## Oracle / proof
- `test-backend-ops -b CPU -o FLASH_ATTN_EXT` filtered to q8_0 K/V (+ f16/bf16 to prove nothing else broke) under SDE
  via `bash scripts/oracle-run.sh --sde -- ...`, single worker; add test cases for MQA/MLA head counts and DV=512/576
  if missing.
- KLD on tiny `glm-dsa`, `deepseek41`, `llama` with a context long enough to exercise the path (≥ 512 tokens), same
  flags both sides, within the noise floor.
- Bytes/MACs per decode token before vs after at 8K and 128K for GLM and DSV4.1 (cost model numbers), and uiCA (Athlon)
  for the new K and V inner loops.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.
- Task 016 (fused lightning indexer) works in the same file in parallel — different op; keep edits apart and rebase.

## Done when
Fused V path + heads-as-columns for shared KV rows, oracles green, before/after table in the PR.
