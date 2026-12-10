# STATUS

Updated by the orchestrator on every merge. Plan: `docs/PLAN.md`. Tasks: `docs/tasks/`.

## Milestone: M0 (setup) → M1

### Done
- 2026-12-10 · Base import (mainline 39e0748, GPU backends removed), research, PLAN v1, decisions D1–D30.
- 2026-12-10 · First SNB-flag MSVC build on PCAlina (`.dev/build-snb-msvc`, 200/200, exit 0).
  Under SDE `-snb`: `llama-cli --version` exit 0, `test-quantize-fns` exit 0 (~9 s).
- 2026-12-10 · `scripts/snb-build.sh`: SNB/ref-profile MSVC build with a machine-wide 2-slot lock (`-j4`).
- 2026-12-10 · Wave A task specs 001–006 + lane protocol (`docs/tasks/README.md`).

### Running (Wave A, Pi DeepSeek V4.1 Flash lanes)
| task | lane | PR | state |
|---|---|---|---|
| 001 gate-scripts | – | – | starting |
| 002 costmodel | – | – | starting |
| 003 tiny-models-kld | – | – | starting |
| 004 fp16-free-audit | – | – | starting |
| 005 engram-mxfp8 | – | – | starting |
| 006 topology-autotune-skeleton | – | – | starting |

### Next (Wave B candidates, spec after the gate + KLD harness land)
- 007 reference CPU backend so `test-backend-ops` really tests the CPU kernels (today it says "Skipping CPU backend").
- MXFP4 TG GEMV kernel (D26: first kernel priority), Q8_0 TG kernel, hierarchical barrier, NUMA
  placement planner + mbind loader, repack-at-load layouts, field kit v1 (probe first, D25; API key + LAN bind, D27).

### Known facts / gotchas
- `test-backend-ops` with only the CPU backend tests nothing (skips CPU). Don't count it as a pass.
- PCAlina has no objdump; `snb_scan.py` needs a dumpbin backend (task 001).
- `snb_scan.py` denylist has false positives (`vpcmpeqb`/`vpinsrb`/`vpextrb` xmm are AVX1-legal) and gaps (task 001).
- Linux oracle: Athlon X4 (qemu `-cpu SandyBridge`, gcc/clang/cmake) via `.dev/ssh/athlon.sh`; it is
  shared and loaded (~5 on 4 cores) → `nice`, `-j2`.

### Open questions / needs
- PBJLEUE WSL has only other projects' distros (asg-build, sweep-build, cliproxy-test; Debian 12, 4 cores,
  5 GB). No dedicated distro for this repo. Fake-NUMA (`numa=fake=4`) also needs a custom WSL kernel
  cmdline. Until decided, NUMA logic is tested with sysfs fixtures + QEMU on the Athlon.
