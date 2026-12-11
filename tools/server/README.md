# llama-server (legacy-avx-llama)

`llama-server` serves the OpenAI-compatible HTTP API this fork targets (D7) on the 4× Xeon E5-4650
box. This file only documents what the fork changes on top of upstream; the upstream user docs live in
`docs/upstream/`, the maintainer notes in [README-dev.md](./README-dev.md).

## legacy-avx-llama defaults

### API key is required on a network bind (D27)

The server refuses to start when it would listen on anything other than loopback and no API key is
set. Loopback binds (`--host 127.0.0.1`, `localhost`, `::1`, a `.sock` path — the default) still need
no key, for local dev.

Pass a key in one of these ways:

```sh
llama-server -m model.gguf --host 0.0.0.0 --port 9931 --api-key-file ~/.llama/api-key
llama-server -m model.gguf --host 0.0.0.0 --api-key "k1,k2"     # comma-separated, several keys
LLAMA_API_KEY=secret llama-server -m model.gguf --host 0.0.0.0
```

`--api-key-file` reads one key per line and strips surrounding whitespace, so CRLF files and keys
copied out of an editor work; empty lines and lines starting with `#` are ignored, and a file without
at least one key is an error. Keys are compared byte for byte after that trim.

`--no-api-key` (env `LLAMA_ARG_NO_API_KEY`) is the explicit escape hatch for a trusted network: it
allows a non-loopback bind without a key and logs a warning when it does. The field kit generates a
key and passes `--api-key-file`; do not use `--no-api-key` on the target.

Clients send the key as `Authorization: Bearer <key>` (or `X-Api-Key: <key>`); `/health` and
`/v1/health` stay public so a probe can wait for readiness without credentials.

### KV cache defaults to q8_0

`-ctk` and `-ctv` default to `q8_0` (D8: the only lossy default this fork allows). The build is
CPU-only (D21), and a quantized V cache makes libllama enable flash-attn by itself
(`enabling flash_attn since it is required for quantized V cache`), so the two defaults are
consistent — no extra flag is needed.

```sh
llama-server -m model.gguf -c 131072           # K (q8_0), V (q8_0), flash-attn on
llama-server -m model.gguf -ctk f16 -ctv f16  # lossless KV cache
```

Things to know:

- The type applies to the layers that own a KV cache. MLA models (DeepSeek/DeepSeek V4.1, GLM-DSA)
  keep their compressed KV/indexer state in F32 inside `src/llama-kv-cache-dsv4.cpp` regardless of
  `-ctk/-ctv`; only the raw/SWA layers follow the flag.
- A quantized K cache needs `n_embd_head_k` to be a multiple of the type's block size (32 for q8_0);
  a model that violates it fails to load with an explicit error — pass `-ctk f16` for that model.
- `-ctkd/-ctvd` (draft/speculative cache) are separate and still default to f16.

### Prompt-prefix reuse is on by default (`cache_prompt`)

`cache_prompt` defaults to true, so a client that resends a growing conversation only pays for the
new tokens. Verified end-to-end for the DSV4 and GLM-DSA caches (task 049,
`docs/research/prefix-cache.md`): in-place append, context checkpoints (after generation),
`--cache-ram` state moves between slots and `--slot-save-path` save/restore all reuse the prefix and
leave the numbers bit-identical to a from-scratch prefill of the same prompt with the same batching
(`scripts/prefix-cache-check.py`).

Two things to know:

- On these models the whole prefix is reused and only the tail is re-prefilled: without generation in
  between, `timings.cache_n` equals the shared prefix; after generation the server restores the newest
  context checkpoint and re-prefills at most `n_batch + 4` tokens. `-ctxcp 0` disables the checkpoints,
  which also disables that path (the prompt is then re-prefilled in full).
- `--cache-reuse N` (K-shift on a prompt chunk that *moved*) is refused with a warning for the DSV4 and
  GLM-DSA caches: the shift re-rotates cached MLA rows and produced wrong continuations there, so
  `llama_kv_cache_dsv4::get_can_shift()` / `llama_kv_cache_dsa::get_can_shift()` return false and the
  request is answered from a full re-prefill. `ctx_shift` is off by default for the same family.

### Waiting for a router model to unload

`POST /models/unload` returns after requesting shutdown. Use `POST /models/unload?wait=1`
or `?wait=true` to wait until the stopped process exits and releases its slot. A subsequent
load can then use that slot under `--models-max`.

### Threads

The thread defaults are unchanged (physical cores). They are *not* tuned for the target: the field
kit's machine profile (D6/D18) sets `-t`, `-tb` and the CPU affinity for the 4-socket box, so leave
those flags alone there. `--help` says so for `-t` and `-tb`.
