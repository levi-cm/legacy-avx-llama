# Prompt-prefix reuse on CPU: what `llama-server` reuses for DSV4.1 and GLM-5.3 (task 049)

A 128K prompt costs 36.6 min to prefill on the target for DSV4.1 and 3.7 h for GLM-5.3
(`prefill-snb.md` §3–4). A chat turn that only appends to the previous conversation should therefore
prefill only the new tokens. This note is the end-to-end check of that path for the two KV caches that
are not a plain token cache — DSV4 (`src/llama-kv-cache-dsv4.cpp`: compressed KV, SWA window, indexer
cache, compressor state) and GLM-5.3's MLA + DSA cache (`src/llama-kv-cache-dsa.cpp`) — plus the one
bug it found (`--cache-reuse` on MLA rows). Task 062 revisited the delta-RoPE graph and
the safety of reusing moved chunks; see ?4.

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

## 4. `--cache-reuse` (K-shift): positional rotation is not fresh prefill (tasks 049, 062)

`--cache-reuse N` removes the old middle (`seq_rm`) then moves cached rows of a matching
chunk (`seq_add`), at `tools/server/server-context.cpp:4174?4175`. The shift graph applies
RoPE with the **delta** position, not the absolute position. Task 049 observed:

```
tiny-glm-dsa  prompt A = 8 + 32 + 280 tokens, prompt B = 8 + 280 + 64 (32 tokens dropped)
--cache-reuse 8: cache_n=288 prompt_n=64, generated tokens differ from a fresh run at token 0
                fresh top-1 = (1853, -1.049), shifted top-1 = (369, -1.618)
```

The original observation was the same with f16 and q8_0 KV, and with Hadamard attention
rotation disabled on the plain `deepseek2` model. This was initially attributed to the
partial-rotary slice. Task 062 investigated the two effects separately:

* **Layout:** `deepseek2.cpp:522?528,569` and `glm-dsa.cpp:350?359,388` split off
  `k_pe`, apply forward RoPE to this separate slice and concatenate `[kv_lora | k_pe]`.
  The cached width is the **absorbed** `n_embd_head_k(il)` (`kv_lora_rank + n_rot`), not
  the decompressed `n_embd_head_k_mla()` (nope + rope). `llama_model.cpp:2980?2981`
  already selects per-layer `n_rot` and `n_offs = n_embd_head_k - n_rot`. Both tiny models
  use a 64-float row with 32 trailing rotary channels. Their forward RoPE is NORMAL
  (adjacent pairs, `llama-model.cpp:3878?3915`), not NEOX (split halves).
* **DSA indexer:** `glm-dsa.cpp:278?292` applies indexer RoPE, then Hadamard, and writes
  the K row. The indexer's rotary prefix is `[rope | nope]`, offset 0, NORMAL rather
  than the base indexer default NEOX (`glm-dsa.cpp:179?185`, `llama-model.cpp:2995?3004`).
  Its cache has its own hparams with the indexer head size and one KV head
  (`llama-kv-cache-dsa.cpp:38?42`). The shift graph uses those cache-specific dimensions
  and the indexer's virtual `get_rope_params_indexer`, not the MLA head size or offset.
* **Shift graph:** the extracted production helper in `src/llama-kv-cache-shift.h`
  uses a strided rotary-only view for f32/f16 when no transform/norm is needed; otherwise
  it casts whole K rows to f32, undoes Hadamard and K norm if present, rotates using the
  model's offset, restores the transforms and converts back to cache type. Consequently
  quantized blocks need not align with `k_pe` and the same helper works for both layouts.
* **A real RoPE bug:** the old shift used `rp.attn_factor` (forward magnitude) again
  in both paths of `llama-kv-cache.cpp:2297?2322` (before 062). The CPU RoPE additionally
  multiplies by `1 + 0.1 log(1/freq_scale)` in YaRN (`ggml/src/ggml-cpu/ops.cpp:6454?6468`).
  If forward encoding is `m R(p)x`, a shift must apply `R(d)` so its result is
  `m R(p+d)x`, **not** `m? R(p+d)x`. This also affected zero-delta rows. Task 062
  compensates the implicit YaRN magnitude without changing the angular parameters,
  frequency factors or mode. The new `test-mla-kshift` exercises the shared graph
  against direct encoding at the new position, including non-unit forward magnitude,
  positive/negative/zero deltas, NORMAL and NEOX, and f32/f16/q8_0 with and without Hadamard.

The tiny GGUFs have no YaRN scaling configured (`scripts/tiny-models/gen_tiny.py:361?368`), so
that magnitude bug alone cannot explain the old tiny-model divergence. Even a perfect delta
rotation moves **only the position encoding of an unchanged hidden row**. After deletion of a
middle message, later tokens attend to a different history; their higher-layer compressed KV
latent, rotary input and DSA indexer input are different from fresh prefill. The K-shift cannot
recompute any of them. This is not a rounding or quantization issue, and switching RoPE layouts
or re-rotating the indexer cannot solve it.

Measured on the pre-062 SNB server, `tiny-deepseek2-f32-q8_0.gguf`, f32 K/V, 8/8 batch/ubatch:
`cache_n=288 prompt_n=64`, first greedy token differs, max common top-16 logprob delta 5.27415.
To isolate the cause, save each slot after the two `n_predict=0` prefills (fresh vs shifted)
using `--slot-save-path` and `/slots/0?action=save`. Decode the state metadata and compare
F32 K rows by their logical position, not physical cell index (`state_write_meta` / `state_write_data`
in `llama-kv-cache.cpp`). On the 280 reused rows at positions 8?287:

| layer | latent max abs error (first 32 floats) | rotary max abs error (last 32 floats) |
|---|---:|---:|
| 0 | 0 | 3.87e-5 |
| 1 | 1.956 | 1.925 |
| 2 | 3.427 | 2.815 |
| 3 | 4.329 | 3.322 |

Both files contain 352 positions. Layer 0's latent is exactly equal and its rotary part
has only float noise; layer 1's **nonrotary** latent is already wrong. The first attention
layer consumes the dropped tokens in the original prefill, then the next layer projects
its changed hidden input into KV (`deepseek2.cpp:511?529,567?569`). No replacement RoPE
can recover this latent. Vanilla K/V caches also have this approximation when reusing
non-prefix chunks. The shape-matched controls refute the original attribution to q8_0 noise:
`tiny-llama` diverges at token 4 with both f32 and q8_0 KV (first-step max full-vocabulary
logprob delta 5.16 and 4.77 nats, respectively); `tiny-qwen3moe` diverges at token 0 (2.93
and 3.01 nats). All four runs claimed `cache_n=288`.

Task 062 therefore keeps all DSA caches disabled and refuses plain KV-cache MLA / low-rank-KV
models as well (`llama_kv_cache::get_can_shift()`). DSV4 remains disabled because compressed rows
mix positions and their metadata derives from blocks. *(Orchestrator review:)* since the drift is
causal, not a RoPE defect, `--cache-reuse` is an approximation for **every** cache — the lane's
extra refusal of the Llama / Qwen3MoE controls was dropped: other architectures keep mainline's
opt-in approximate behaviour (measured above: 3–5 nats), only the target families are refused so
a served DSV4.1 / GLM-5.3 never drifts silently. For the refused families:

* `--cache-reuse N` logs `cache reuse is not supported - ignoring n_cache_reuse = N` and
  evaluates the changed suffix normally (only the unchanged common prefix is reused);
* `ctx_shift` remains unavailable; it was off by default already;
* in-place append, checkpoints, RAM prompt cache and slot files are unaffected.

The code does not claim exact reuse of moved MLA chunks; a positional rotation unit test
is necessary but not sufficient evidence for that claim. The fresh-prefill oracle uses
`--batch 8 --ubatch 8` so the 8-token unchanged head, 32-token deletion and the reused boundary
are divisible by the ubatch size, and compares the same token IDs and log probabilities for
all generation steps, not just the first sampled token. `--ctk/--ctv` set cache precision,
`--expect-cache-reuse refused` requires a logged refusal and no reuse beyond the unchanged head,
and `--shift-logprob-tol` makes the top-k logprob comparison a strict gate. The HTTP API
occasionally omits a probability record for a token buffered for UTF-8 (DeepSeek2 exposes
7/8 records); the harness requires the same coverage and compares every exposed probability
record, with all generated IDs still compared.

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

1. **Exact non-prefix reuse:** task 062 corrects delta-RoPE magnitude and fails closed for MLA/DSA.
   Re-enabling them needs a way to reconstruct the affected hidden states, not merely to rotate K.
   Audit the generic non-prefix `--cache-reuse` approximation separately.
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
