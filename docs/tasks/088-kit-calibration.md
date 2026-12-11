# 088 — Field-kit report → cost-model calibration: ingest the box's measurements and show model vs measured

analysis · tools · branch `task/088-kit-calibration` · Astra lane (user request 2026-12-11)

## Why
D30: target speed comes from the cost model until the box runs. The owner's first kit run (`kit/`, #4/#36/#38/#65) will produce a
report with the per-op profile, bench numbers, tune profile and NUMA self-checks. We need a tool that turns that report into
calibrated constants and a clear "model vs measured" table, so the next tasks rank on real numbers.

## Work
1. `tools/costmodel/calibrate.py` (extend if it exists): read a kit report directory (format from `kit/lib/report.py`), fit/override
   `tools/costmodel/target.json` constants (per-node BW, QPI, barrier cost, per-op rates where measurable), print model vs measured per op
   class and the residual, and write a calibrated profile file. No numpy (stdlib only).
2. Test with the QEMU rehearsal report from #65 (structure only — numbers are emulation) and synthetic fixtures with known constants
   (round-trip: generate a report from the model, calibrate, recover the constants).
3. Document the flow in `kit/README.md` (what the owner sends back) and `tools/costmodel/README.md`.

## Oracle / proof
`python tools/costmodel.py --selftest` + new calibrate tests PASS; round-trip error within tolerance.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
