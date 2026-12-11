# 078 — llama-server on the LAN (D27): API-key handling, request limits and resource exhaustion review

Review + tests (+ small fixes) · branch `task/078-server-lan-review` · Opus lane · covers `tools/server/`, `kit/serve.sh` (#4, #13,
#30, #42 defaults), `common/arg.cpp` server flags.

## Why
D27: the box serves on the LAN with an API key by default. #13 made non-loopback binds require a key and #4 keeps the key out of argv,
but nobody has reviewed what an authenticated or unauthenticated LAN client can do to a 1 TB, 4-socket box that takes minutes to
reload a 501 GB model: requests that pin all slots, giant `n_predict` / context / `n_probs`, huge prompts that trigger a 2.7 h prefill,
slot save/restore paths (`--slot-save-path`), `/props` or `/metrics` leaking settings, the models router (`--models-*`, #41 picks),
CORS defaults, timing-unsafe key comparison, logging the key, and which endpoints skip the key check.

## Work
1. Map every HTTP endpoint the kit's `serve.sh` command line exposes: auth required or not, what it reads/writes, resource bound.
2. Check the key path end to end (file/env → compare → logs), and the kit defaults (bind, key, slots, ctx, `n_predict` cap, timeouts).
3. For each gap: add a test (`tools/server/tests` unit tests runnable on Windows, or `kit/` tests) and fix it if small and clearly
   right (e.g. a default cap in the kit, constant-time compare, an endpoint that should require the key); else report with severity.
   Changes to upstream server code stay minimal and are listed for `UPSTREAM.md`.

## Oracle / proof
- Server tests via `bash scripts/oracle-run.sh -- ...` on loopback + high port with tiny models only (`.dev/models/tiny/`), 1–2 threads;
  kill every server you start.
- `bash scripts/gate.sh` PASS (incl. the server smoke). Builds via `scripts/snb-build.sh` (lock).

## Done when
Endpoint × auth × resource-bound table; every gap tested and fixed or reported; kit defaults documented; gate green.
