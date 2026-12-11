# 093 — Serving determinism: streams × spec decoding × prefix cache × fake NUMA give single-stream outputs

M2 · correctness · branch `task/093-serving-determinism` · Astra lane (user request 2026-12-11)

## Why
Each serving feature was proven alone: multi-stream (#30), lossless spec decoding (#27/#59/#60), prefix cache + checkpoints (#38/#46),
NUMA placement (#53/#62). The box will run them together. A combination bug (e.g. a shared batch mixing a verify batch with another
stream's decode, a checkpoint restored onto a replicated KV) would change answers only under load.

## Work
End-to-end tests with `llama-server` on loopback (high port, tiny `deepseek41` / `glm-dsa` models with DSpark/MTP drafters from
`scripts/tiny-models/`): 1–3 parallel streams, spec decoding on/off, prefix reuse across requests, `GGML_NUMA_FAKE_NODES=2
--numa replicate`; every response must equal the same request served alone without spec decoding (greedy, same ubatch shapes where
#38 §3 requires). Wire a short version into the gate (≤ 60 s under SDE) and keep a long version as a script. Report any mismatch with
file:line; fix small clear bugs.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
