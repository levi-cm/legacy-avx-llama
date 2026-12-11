# Prompt-prefix reuse on CPU: what `llama-server` reuses for DSV4.1 and GLM-5.3 (task 049)

A 128K prompt costs 36.6 min to prefill on the target for DSV4.1 and 3.7 h for GLM-5.3
(`prefill-snb.md` §3–4). A chat turn that only appends to the previous conversation should therefore
prefill only the new tokens. This note is the end-to-end check of that path for the two KV caches that
are not a plain token cache — DSV4 (`src/llama-kv-cache-dsv4.cpp`: compressed KV, SWA window, indexer
cache, compressor state) and GLM-5.3's MLA + DSA cache (`src/llama-kv-cache-dsa.cpp`) — plus the one
bug it found (`--cache-reuse` on MLA rows) and the fix (shift disabled for that cache).

Everything here was run on `tiny-deepseek41-f32-{q8_0,mxfp4-moe}.gguf` and `tiny-glm-dsa-f32-q8_0.gguf`
(D29, 2 threads, loopback server, high port) with `scripts/prefix-cache-check.py`. No speed number is
measured here: the tiny models only show *relative* behaviour, target numbers are modelled.

## 1. What the server reuses, and through which of the caches

`cache_prompt` is on by default for every request, so all of this is what an OpenAI-style client gets
without doing anything. `llama-server` has four reuse paths (`tools/server/server-context.cpp`):

| path | trigger | state that moves | works for DSV4 / GLM-DSA? |
|---|---|---|---|
| in-place append | `n_past` = common token prefix, the memory still ends exactly at `n_past` | nothing moves; only the suffix is decoded | **yes**, exact |
| context checkpoint | the memory ends past the reuse point (the previous request generated tokens) | a snapshot written during prompt processing, restored before the suffix | **yes**, exact |
| RAM prompt cache (`--cache-ram`, default 8 GiB) | the state has to move to another slot | `state_write`/`state_read` of the whole sequence | **yes**, exact |
| slot file (`--slot-save-path`, `/slots/<id>?action=save|restore`) | across server restarts | same as above, through a file | **yes**, exact |
| `--cache-reuse N` (K-shift) | a prompt chunk that *moved* (a message was dropped from the middle) | the cached K rows are rotated to their new positions | **no**, see §4 |

Per-model notes that matter in practice:

* **DSV4** never reports a rollback window (`seq_pos_min()` = `seq_pos_max()`, the compressed caches
  cannot be rolled back), and `get_can_shift()` is `false`. Any reuse that is not an exact append is
  therefore served by a *context checkpoint*: the whole prefix up to the newest checkpoint, then a
  re-prefill of at most one chunk (`n_batch`) plus the 4-token tail. That is the designed behaviour,
  not a fallback.
* **GLM-DSA** keeps a plain token-position window in both its MLA and indexer caches, so the
  in-place append path works directly and a checkpoint is only needed after generation.
* The KV *type* does not change any of this: the DSV4 compressed rows, the compressor state and the
  indexer rows are F32 inside the cache regardless of `-ctk/-ctv`; only the raw/window rows follow the
  flag (`tools/server/README.md`).

## 2. Measured on the tiny models

`python scripts/prefix-cache-check.py --model <tiny gguf>` — 5 cases, each starting its own server:

| case | DSV4 (q8_0, mxfp4-moe) | GLM-DSA |
|---|---|---|
| `append`: 320-token prefix + 64-token suffix, `n_predict 0` on the first request | `cache_n=320`, `prompt_n=64`, tokens == fresh | `cache_n=320`, `prompt_n=64`, == fresh |
| `after-gen`: first request generated 8 tokens | `cache_n=316`, `prompt_n=68` (checkpoint), tokens == fresh | `cache_n=320`, `prompt_n=64` (checkpoint at the prompt end), == fresh |
| `cache-ram`: `-np 2`, 3 requests across both slots, 384-token entry available | `cache_n=320`, `prompt_n=80`, == fresh | `cache_n=320`, `prompt_n=80`, == fresh |
| `slot-save`: save, restart, restore, append | `cache_n=320`, `prompt_n=64`, == fresh | `cache_n=320`, `prompt_n=64`, == fresh |
| `cache-reuse`: 32 tokens dropped in front of a 280-token chunk | refused, full re-prefill, == fresh | refused (after the fix), `cache_n=8`, == fresh |

`cache_n` is the server's `n_prompt_cached` (= `timings.cache_n`), `prompt_n` is `n_prompt_processed`.
So: the whole shared prefix is reused, and only the suffix is evaluated. On the target a turn that
appends ~500 tokens to a 128K conversation therefore prefills `n_batch + 4` tokens of the tail instead
of 128K — modelled saving ≈ 36 min (DSV4.1) / ≈ 3.7 h (GLM-5.3) per turn.

## 3. Exactness: the reuse is lossless, the *batching* is not

The KV state is exact: a resumed run and a from-scratch prefill of the same prompt produce the same
logits *bit for bit* when they batch the tokens in the same ubatch shapes. One thing has to be
controlled for, and it is a property of the server, not of the caches:

1. **Checkpoint tail splitting.** With context checkpoints enabled the server splits the last
   `4 + n_ubatch` and the last 4 prompt tokens into their own decode calls (so it can place a
   checkpoint close to the prompt end, upstream PR 20288). A resumed request re-processes its tail
   with those splits while a one-shot prefill of a longer prompt processes the same positions as
   ordinary `n_batch`/`n_ubatch` chunks. This tree's kernels are not batch-shape invariant (task 036,
   `GGML_CPU_BATCH_INVARIANT_N`), so the appended rows differ by ~1 quantization step and a greedy
   continuation can diverge after a few tokens. With `-ctxcp 0` the same comparison is
   **token-identical**, which is what the check script requires; with the default checkpoints it
   compares the first token and the top-k logprobs of the first step instead.
2. Nothing else. In particular the saved sequence states are byte-identical: with `-ctxcp 0`, saving
   the slot after the resumed run and after a one-shot prefill of the same 384 tokens gives 0 differing
   bytes of 204 752 (DSV4) / 167 572 (GLM-DSA), and a two-request prefill with `cache_prompt: false`
   (full re-prefill on the second request) is token-identical to a one-shot prefill — so neither the
   request boundary nor the ubatch splitting across requests is involved.

DSV4-specific detail (measured with a slot-state dump during this task): 8410 of 204 752 saved-state bytes
differ between a default-checkpoint resumed run and a one-shot prefill, and they are exactly the rows
of the *appended* tokens (one q8_0 row per raw layer, ±1 per quant byte) — the prefix rows are
byte-identical. That is the shape effect above, not a cache defect.

## 4. `--cache-reuse` (K-shift) on MLA rows produced wrong output — now disabled

`--cache-reuse N` shifts a cached chunk of K to new positions: `seq_rm` + `seq_add`, then
`build_graph_shift` re-applies RoPE to the moved rows (`llama_kv_cache::build_rope_shift`). On the
`glm-dsa` cache (`llama_kv_cache_dsa`: MLA rows `[kv_lora | k_pe]` plus a lightning-indexer cache)
the shifted rows came out wrong:

```
tiny-glm-dsa  prompt A = 8 + 32 + 280 tokens, prompt B = 8 + 280 + 64 (32 tokens dropped)
--cache-reuse 8: cache_n=288 prompt_n=64, generated tokens differ from a fresh run at token 0
                fresh top-1 = (1853, -1.049), shifted top-1 = (369, -1.618)
```

Same result with `-ctk/-ctv f16` (the RoPE fast path and the f32-convert path), and with
`LLAMA_ATTN_ROT_DISABLE=1` (the Hadamard attention rotation), so it is not the quantized-row path and
not the rotation. `tiny-deepseek2` (plain `llama_kv_cache`, the same `n_lora_kv > 0` MLA layout)
behaves the same way, while `tiny-llama` only diverges at token 4 (the expected re-quantization noise
of rotating a q8_0 row). So the shared cause is the shift's RoPE on a partial-rotary MLA row
(`n_offs = n_embd_head_k - n_rot`) — plus, for GLM-DSA, the indexer rows — not the DSV4/DSA cache
bookkeeping.

`llama_kv_cache_dsv4::get_can_shift()` already returned `false` for exactly this reason. This task
makes `llama_kv_cache_dsa::get_can_shift()` do the same, so:

* `--cache-reuse N` on such a model logs `cache reuse is not supported - ignoring n_cache_reuse = N`
  and the request is answered from a full re-prefill (correct output, no shift);
* `ctx_shift` stays off (it is `false` by default in this fork anyway);
* the ordinary prefix cache (in-place append, checkpoints, `--cache-ram`, slot files) is unaffected —
  those do not shift anything.

Note this is *not* a DSV4/GLM-DSA-only bug: `llama_kv_cache::get_can_shift()` still says `true` for
MLA models such as `deepseek2`. Disabling it there is a one-line change but it changes behaviour for
architectures outside this lane, so it is listed as a follow-up (§6) instead.

## 5. How to re-run

```bash
# both caches, all five paths, ~2 min per model on PCAlina
bash scripts/oracle-run.sh -- -- python scripts/prefix-cache-check.py \
    --model "$TINY/tiny-deepseek41-f32-q8_0.gguf"
bash scripts/oracle-run.sh -- -- python scripts/prefix-cache-check.py \
    --model "$TINY/tiny-glm-dsa-f32-q8_0.gguf"
```

The script keeps the servers on 127.0.0.1 with `-t 2`, wipes `tmp/prefix-cache-check/` and writes one
log per server there. Exit code 0 = every case passed. `--cases append,cache-ram` runs a subset,
`--ctx-checkpoints N` changes the checkpoint count of the `after-gen` case, `--logprob-tol` the
tolerance used there.

## 6. Follow-ups

1. **Fix the MLA K-shift** (`build_rope_shift` / `get_rope_params` for `n_lora_kv > 0`, and the
   indexer cache), then re-enable `--cache-reuse` for `llama_kv_cache_dsa` and decide about
   `llama_kv_cache` + `deepseek2`/`deepseek41`-style MLA models.
2. `server_prompt_cache::find_better` uses a strict `f_keep_best < f_keep_cur`, so when two cached
   entries are both complete prefixes of the new prompt it keeps the *older/shorter* one. Measured:
   320 of the 384 reusable tokens (the 384-token entry is in the cache and not chosen). Tie-break on
   `n_tokens` there and every cross-slot reuse becomes the best available prefix.
3. Real-prompt verification on the target: the checkpoint tail-splitting above means a resumed run is
   not bit-identical to a from-scratch prefill of the same prompt; a KLD run with `-ctxcp 0` vs
   default (0 = reference) on the field kit would quantify the shape effect at 128K, where more rows
   are involved.

## 7. What this check does not cover

* **Prompts longer than the DSV4 window.** The tiny `deepseek41` carries `n_swa = 2048` against a
  512-token training context, so the raw window never wraps and the SWA ring is exercised only as a
  pass-through. Wrapping (prompt > `n_swa`) still needs the target or a tiny model with a small
  `n_swa`.
* **Concurrent slots.** Every case runs one request at a time (`-np 2` is used to force a cross-slot
  state move, not to run two decodes at once), so batched multi-slot arithmetic (task 036) is out of
  scope here.
* **Quantized compressed cache.** The DSV4 compressed rows, compressor state and indexer rows are F32
  by construction, so `-ctk/-ctv` variants only change the raw rows; the check ran q8_0 and
  mxfp4-moe, not every type.
* **Target timings.** Nothing here is a speed measurement; §2 uses the prefill model of
  `prefill-snb.md` for the target numbers.
