# 042 — Kit serving defaults: parallel streams + speculative decoding, from #27 / #30

Wave B / M1 kit · branch `task/042-kit-serving-defaults` · D1 (1–3 streams), D2 (128K), D7, D8, D27; proposals in
`docs/research/spec-decoding-snb.md` (#27) and `docs/research/multi-stream-serving.md` (#30).

## Why
#27 and #30 documented but deliberately did not apply serving defaults. The server owner runs `kit/serve.sh` once with
whatever the kit writes into `kit/server.env`; those values must be the recommended ones.

## Work
1. `kit/run.sh` server stage / `kit/serve.sh` / `server.env`:
   - `-np 3` (D1), context per slot 128K → `LLAMA_CTX = 3 × 131072` (configurable `KIT_CTX_PER_SLOT`, `KIT_SLOTS`), show
     the KV RAM cost per model from #30's table in the generated summary;
   - speculative decoding **only if a drafter is available**: `--model-draft`/DSpark GGUF path given via `--draft PATH`
     (kit option) or found next to `--model`; DSV4.1: `--spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0.5`;
     GLM (MTP inside the model): `--spec-type mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5`; n-gram off; enforce
     `slots × (1 + n_max) ≤ 16` (#27's batch-invariance bound, `GGML_CPU_BATCH_INVARIANT_N`) — clamp and log;
   - keep D27 (API key via env, never argv; LAN bind), q8_0 KV (D8), `--tune-profile` if task 033 merged.
2. Detect the model family from the GGUF header (`general.architecture`: `deepseek41` / `glm-dsa` / other) without loading
   tensors (`gguf-py` or a tiny reader); unknown archs → no spec decoding, streams default still applied.
3. Update `kit/README.md` (owner-facing: what the defaults are and how to change them) and the kit tests
   (`kit/tests/run-tests.sh`: argv/env assertions for each family, clamp rule, no key in argv).

## Oracle / proof
`bash kit/tests/run-tests.sh` green (PCAlina + Athlon via `.dev/ssh/athlon.sh`, scratch `~/lavx-scratch/042/`, delete after);
a real `kit/serve.sh` start on PCAlina with a tiny model (`.dev/models/tiny/`, loopback, high port, `-t 1`, killed after) and
with the tiny DSpark/MTP models from #27 (`scripts/tiny-models/gen_spec_tiny.py`) showing the spec flags are accepted by
`llama-server`; `bash scripts/gate.sh` PASS if any non-kit file changes. Lanes 029/033/038 edit the kit in parallel: keep edits
small, rebase before the PR.

## Done when
`kit/serve.sh` starts the server with the recommended streams/spec/KV/key settings per model family, tests green, README updated.
