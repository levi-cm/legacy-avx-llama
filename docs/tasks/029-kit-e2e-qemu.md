# 029 — Field kit end-to-end on Linux under QEMU SandyBridge (M1 exit item)

Wave B · branch `task/029-kit-e2e-qemu` · PLAN §3 M1 exit criterion "kit dry-run … QEMU SNB", D12/D18/D25.

## Why
`kit/run.sh` (#4) only ran its probe/server/report stages for real; build → ISA scan → tests → tune → bench were
dry-run-verified. The server owner gets one shot (D25): every stage must have run end-to-end on Linux at least once.
The Athlon X4 (Void Linux, no AVX) can build natively with gcc `-march=sandybridge` and run the binaries under
`qemu-x86_64 -cpu SandyBridge` — close enough to rehearse the kit, except for apt (no apt there) and speed.

## Work
1. Add a test-only switch to the kit so every stage that executes a built binary can run it through an emulator
   prefix (e.g. `KIT_EXEC_PREFIX="qemu-x86_64 -cpu SandyBridge"`), default empty. Don't change real-box behaviour.
   Also wire what landed since #4: `scripts/gate.sh`-equivalent scan (`docs/toolchain/scan-isa.sh` /
   `snb_scan.py`), `scripts/tbo.sh` (Linux: `--native-subset` on the box; under the prefix here), `llama-snb-tune
   --quick` (#1; under QEMU use `--dev`), tiny models via `scripts/tiny-models/gen_tiny.py` if task 003 merged, else a
   < 500M real GGUF copied over (never anything larger, D29/D30).
2. Run the whole kit on the Athlon: `bash kit/run.sh --skip-apt --yes` (+ the prefix), scratch dir
   `~/lavx-scratch/029/` (clone or `git archive` of your branch), `nice -n 19`, build `--jobs 2`. Expect hours; that's
   fine, but keep the Athlon usable (it is shared: nice, -j2, no parallel heavy steps). Delete the scratch dir after,
   leave nothing running.
3. Fix kit bugs you hit (in `kit/`), keep fixes minimal; anything in engine code → Follow-ups.
4. Attach the produced (redacted) `REPORT.md` and stage table to the PR.

## Oracle / proof
Stage table from the Athlon run with all stages OK (or SKIP with an explicit reason that holds on the real box too),
`kit/tests/run-tests.sh` green on PCAlina and the Athlon, no secret/hostname in the report (`grep`).

## Done when
Every kit stage ran for real once on Linux (under QEMU where the CPU needs it), report attached, kit fixes merged-ready.
