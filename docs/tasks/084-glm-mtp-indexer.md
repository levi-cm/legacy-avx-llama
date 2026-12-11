# 084 — GLM-5.3 MTP layer: use its own DSA indexer like the reference (draft quality + long-context draft cost)

M2 · model · branch `task/084-glm-mtp-indexer` · Astra lane (user request 2026-12-11)

## Why
#67 (`docs/research/graph-reference-review.md` difference #2): our GLM MTP draft layer runs **dense** attention over the MTP KV and has
no indexer, while the reference MTP layer has its own indexer (vLLM `index_share_for_mtp_iteration`). Drafts are verified by the trunk
(output unchanged) but acceptance can drop and long-context drafts read the whole MTP KV per draft token.

## Work
Build the MTP layer's attention like the trunk's DSA path (its own indexer weights if the GGUF has them; else share per the reference),
top-k mask, sparse FA (#35). Keep MTP spec decoding lossless (`test-spec-batch-invariance`, #27). Extend `graph-ref-check` (#67) with the
MTP block if the tiny model can carry one (add it to the tiny-model generator if needed).

## Oracle / proof
graph-ref-check incl. the MTP block; spec decoding token-identical to non-spec on tiny `glm-dsa` with MTP; KV bytes read per draft token
before/after at long context (model).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
