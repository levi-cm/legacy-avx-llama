# 099 — Gate coverage map for the target models' ops; add the missing cases

M2 · tests · branch `task/099-gate-coverage-map` · Sol lane (user request 2026-12-11)

## Why
The gate's oracle runs (`scripts/tbo.sh --sde-subset`, unit tests, model tests, graph-ref-check) grew task by task. Nobody has a map of
which (op × type × shape-class × path) combinations that DSV4.1 / GLM-5.3 actually execute are covered under the ISA oracle, and which
only natively or not at all.

## Work
1. Dump the op list the two tiny target-arch models execute (`LLAMA_OP_DUMP`, TG + PP + NUMA fake nodes, with spec decoding) with
   types/shape classes and the kernel path taken (`GGML_KERNEL_PATH` / NUMA trace).
2. Cross-reference with every gate step's coverage (tbo groups, unit tests, graph-ref-check variants). Produce
   `docs/research/gate-coverage.md` (matrix + gaps ranked by risk).
3. Add cheap SDE cases for the top gaps (test-backend-ops `snb_gate=1` eval cases or unit tests) within ≤ 60 s extra gate time.

## Oracle / proof
New cases pass under SDE; planted bug in one newly covered path makes the gate fail; gate wall time delta stated.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head.
