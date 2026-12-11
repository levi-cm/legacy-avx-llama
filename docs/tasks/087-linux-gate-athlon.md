# 087 — Run the full gate's Linux path on the Athlon (gcc, the target compiler) and fix what breaks

infra · Linux · branch `task/087-linux-gate-athlon` · Astra lane (user request 2026-12-11)

## Why
The target binary is built with gcc on Linux, but the gate runs on Windows/MSVC; #68 showed Linux-only breakage slips through and the
new `linux-syntax-check` only parses. The kit rehearsal (#65) built on the Athlon once. We need a repeatable full Linux gate.

## Work
1. Make `scripts/gate.sh`'s Linux path run on the Athlon X4 (Void Linux, gcc/clang/cmake, `qemu-x86_64 -cpu SandyBridge` as the ISA
   oracle) via a wrapper `scripts/gate-linux-remote.sh` that syncs the tree to `~/lavx-scratch/gate/` (rsync/tar over
   `.dev/ssh/athlon.sh` / `athlon-cp.sh`), builds with `-march=sandybridge` (`nice -n 19`, `-j2`), runs the ELF scan
   (`snb_scan.py` / `scan-isa.sh` with the reviewed dr_flac exception), and the gate's tests under qemu (a time-boxed subset where the
   full set is too slow; say which).
2. Fix gcc-only warnings/errors in touched-by-us code (not upstream noise), report anything bigger.
3. Leave nothing running on the Athlon; delete scratch when done (keep the script able to recreate it).

## Oracle / proof
The remote gate PASS on current main, with timings; a planted gcc-only error makes it FAIL.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
