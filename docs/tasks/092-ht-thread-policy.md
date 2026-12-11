# 092 — Thread policy after #66: 32 vs 64 threads (HT) per phase, model + autotune defaults

analysis · tune · branch `task/092-ht-thread-policy` · Astra lane (user request 2026-12-11)

## Why
#56 found 64 threads (HT) slower than 32 in the model because FA decode split heads across more threads. #66 now splits the KV range
instead. Autotune (#26) picks threads on the box, but the defaults and the cost model should reflect the new kernel.

## Work
1. Update `tools/costmodel.py` for #66's KV split (chunk grid, merge cost) and HT sharing (#45's HT rule), and re-render TG/PP for
   DSV4.1 / GLM-5.3 at 32 vs 64 threads, 4K / 32K / 128K.
2. If the model now prefers HT for some phase (e.g. PP compute-bound parts), propose and implement the autotune default/candidate
   change in `tools/snb-tune` + `src/llama-tune-profile.cpp` (tests `test-tune-profile`).
3. Document in `docs/research/perf-budget-v2.md` (dated addendum).

## Oracle / proof
`costmodel.py --selftest` PASS; `test-tune-profile` PASS; no PCAlina timings as claims (D30).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
