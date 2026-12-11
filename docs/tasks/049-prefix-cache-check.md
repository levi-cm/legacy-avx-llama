# 049 — Prefix-cache reuse end-to-end for DSV4.1 / GLM-5.3 on CPU (#34 lever 5)

Wave B · branch `task/049-prefix-cache` · D2, D7, D8 (lossless).

## Why
A 128K prompt costs tens of minutes to prefill on the target (#34). For chat use most of each request is the previous
conversation: if `llama-server` reuses the cached KV of the shared prefix (`cache_prompt`, `--cache-reuse`, slot save/restore),
only the new tokens are prefilled. Nobody has checked that this works with the DSV4 KV cache (`src/llama-kv-cache-dsv4.cpp`:
compressed KV, SWA ring, indexer cache, compressor state) and GLM's MLA + DSA caches on CPU.

## Work
1. On tiny `deepseek41` and `glm-dsa` (`.dev/models/tiny/`): two requests where the 2nd extends the 1st by a few tokens →
   verify (server logs / timings / a counter) that only the suffix is evaluated, and that greedy output equals a fresh full-prompt
   run (`--temp 0`). Also `--cache-reuse N` (shifted prefix) and slot save/restore if supported for these caches.
2. Fix what breaks for these cache types (smallest change; upstream fixes per UPSTREAM.md if they exist), or document unsupported
   modes and make the server fall back safely (full re-prefill, never wrong output).
3. Kit (task 042 merged?): enable the working mode by default in `server.env` with a comment.
4. `bash scripts/gate.sh` PASS; servers loopback, high port, killed after; ≤ 2 threads; tiny models only.
