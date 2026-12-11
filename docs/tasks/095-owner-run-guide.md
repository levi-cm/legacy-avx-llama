# 095 — Owner's first-run guide for the box: from clone to served model, checked command by command

docs · kit · branch `task/095-owner-run-guide` · Astra lane (user request 2026-12-11)

## Why
M1 is done; the next step is the owner running the field kit on the 4-socket box (D25: no server access for us). `kit/README.md` grew
over many PRs. The owner needs one short, correct path: prerequisites, clone, `kit/run.sh`, what each stage prints, how to read
`NUMA-CHECK` lines and the report, how to start serving (DSV4.1 / GLM-5.3, spec decoding, streams, key), what to send back.

## Work
1. Write `docs/OWNER-RUN.md` (concise, numbered steps, expected output snippets, troubleshooting table keyed by the actual WARN/FAIL
   strings the kit and engine print — grep them from the code).
2. Verify every command and flag against the current scripts (`kit/run.sh --help`, `kit/serve.sh`, `llama-server --help`): run the kit's
   `--dry-run` and tests on PCAlina; fix doc/flag mismatches in the kit where trivial.
3. Link it from `README.md` and `kit/README.md`.

## Oracle / proof
`bash kit/tests/run-tests.sh` OK; every command in the guide appears in a dry-run transcript in the PR.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
