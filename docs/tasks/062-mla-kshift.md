# 062 — Fix the K-shift (RoPE re-rotation) for partial-rotary MLA rows and the DSA indexer cache; re-enable `--cache-reuse`

Serving · branch `task/062-mla-kshift` · follow-up of #38 (task 049, `docs/research/prefix-cache.md` §4).

## Why
`--cache-reuse N` lets the server keep a cached prompt chunk that *moved* (a message dropped from the middle of a chat):
`seq_rm` + `seq_add`, then `build_graph_shift` re-applies RoPE to the moved K rows (`llama_kv_cache::build_rope_shift`). On MLA rows
(`[kv_lora | k_pe]`, partial rotary, `n_offs = n_embd_head_k - n_rot`) the shifted rows come out wrong: `tiny-glm-dsa` and
`tiny-deepseek2` (plain `llama_kv_cache`, same MLA layout) diverge from a fresh run at the first generated token, while `tiny-llama`
only shows q8_0 re-quantization noise. #38 therefore made `llama_kv_cache_dsa::get_can_shift()` return `false` (DSV4's cache already
did). **The plain `llama_kv_cache` still returns `true` for MLA models (deepseek2-style) and still corrupts them.** On the target a
128K-context chat turn that drops one message means a full re-prefill: hours on GLM-5.3 (§2 of the doc).

## Work
1. Find the exact cause in the shift graph for MLA rows: which slice of the row RoPE is applied to (offset/size of `k_pe` inside the
   row, per-layer `n_rot`, the `n_embd_head_k` used for MLA vs the absorbed layout), the RoPE mode/type (NEOX vs normal, YaRN
   factors / `attn_factor` that the forward pass uses for `k_pe`), and the q8_0/f16 conversion path. Write it down with the line.
2. Fix it for the plain `llama_kv_cache` MLA layout and for `llama_kv_cache_dsa` (MLA rows **and** the lightning-indexer K rows, which
   carry their own rotary part). Re-enable `get_can_shift()` for DSA only if both are shifted correctly. DSV4's compressed caches stay
   `false` (compressed rows mix positions; say so in a comment).
3. Any model family where the shift is still wrong after the fix must return `false` from `get_can_shift()` (fail safe): check the
   tiny models in `.dev/models/tiny/` for every arch with an MLA or partial-rotary layout.

## Oracle / proof
- `scripts/prefix-cache-check.py` `cache-reuse` scenario (from #38) on `tiny-deepseek2`, `tiny-glm-dsa`, `tiny-llama` (control):
  with `-ctk/-ctv f32` (or f16) the shifted run must match a fresh run (same ubatch shapes, §3 of the doc) — top-1 identical over the
  generated tokens and logits within float noise; with q8_0 KV the expected re-quantization noise only (compare with `tiny-llama`).
- A unit test for the shift op on an MLA-shaped row (shift by d, then compare with rows written at the new positions directly).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29),
  loopback server on a high port, kill it when done.

## Done when
`--cache-reuse` gives fresh-run output on MLA (deepseek2-style) and GLM-DSA tiny models, or every cache where it can't is refused;
`docs/research/prefix-cache.md` §4 updated; gate green.
