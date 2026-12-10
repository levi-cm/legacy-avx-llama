# 013 — Server/CLI defaults for the target (D7, D8, D27)

Wave B · branch `task/013-server-defaults` · small.

## Goal
`llama-server` (OpenAI-compatible, D7) on the target is safe and sensible without long flag lists:
1. **API key on by default (D27)**: if neither `--api-key`/`--api-key-file` nor `LLAMA_API_KEY` is given and
   the bind address is not loopback, refuse to start with a clear message telling how to pass a key, unless
   `--no-api-key` is given explicitly. Loopback binds keep working without a key (dev use).
   Add `--api-key-file` if it doesn't exist (read key from a file, strip whitespace).
2. **KV cache Q8 default (D8, the only allowed lossy default)**: default `-ctk q8_0 -ctv q8_0` for CPU-only
   builds of this fork, overridable; verify it works with the models' attention paths (MLA/DSV4 cache in
   `src/llama-kv-cache-dsv4.cpp` may use its own types — check and document; don't break it). If flash-attn
   is required for a quantized V cache, set the default so it is consistent and say so.
3. Threads default: leave as is, but document in `--help` that the field kit's profile will set them later.
4. Update `tools/server/README.md` (short section "legacy-avx-llama defaults").

## Oracle / proof
- Server starts on 127.0.0.1 without key; refuses on 0.0.0.0 without key; starts with
  `--api-key-file`; an unauthenticated `curl` to `/v1/models` gets 401, authenticated gets 200. Use a tiny
  model from `.dev/models/` (or any < 500M GGUF per D29), `-t 1`, `timeout`, kill the server after.
- KV default: `llama-cli`/`llama-perplexity` on a tiny model shows q8_0 K/V in the log; KLD/top-1 vs
  `-ctk f16 -ctv f16` within the 003 noise floor (if 003 is on `main`; else report PPL both ways).
- Builds via `scripts/snb-build.sh` (lock). Run under SDE `-snb` at least once (server startup).

## Done when
Defaults implemented with escape hatches, README updated, proofs in the PR.
