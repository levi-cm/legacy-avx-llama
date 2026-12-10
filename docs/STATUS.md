# STATUS

Updated by the orchestrator on every merge. Plan: `docs/PLAN.md`. Tasks: `docs/tasks/`.

## Milestone: M0 (setup) → M1

### Done
- 2026-12-10 · Base import (mainline 39e0748, GPU backends removed), research, PLAN v1, decisions D1–D30.
- 2026-12-10 · First SNB-flag MSVC build on PCAlina (`.dev/build-snb-msvc`, 200/200, exit 0).
  Under SDE `-snb`: `llama-cli --version` exit 0, `test-quantize-fns` exit 0 (~9 s).
- 2026-12-10 · `scripts/snb-build.sh`: SNB/ref-profile MSVC build with a machine-wide 2-slot lock (`-j4`).
- 2026-12-10 · Linux baseline (planning thread, `f5827e4`): mainline builds clean with gcc `-march=sandybridge`;
  `docs/toolchain/scan-isa.sh` clean on 3.76M insns except 48 `lzcnt` in `libmtmd.so` (dr_flac `rep bsr`,
  CPUID-guarded → whitelisted false positive). ik_llama can't be configured for SNB (3 blockers) →
  port ideas, not code. See `docs/research/build-baseline.md`.
- 2026-12-10 · **006 merged (#1)**: `llama-snb-tune` (tools/snb-tune): sysfs topology, BW/latency/barrier
  microbenches, profile schema v1 (`tools/snb-tune/PROFILE.md`), 4-node + 1-node sysfs fixtures, ctest
  `snb-tune-profile`. SDE `-snb` + QEMU SandyBridge exit 0. Target `--quick` estimate ≈ 13–15 s, 352 MiB/node.
  Unverified until the box: mbind/THP behaviour, real wall time.
- 2026-12-10 · Wave A task specs 001–006 + lane protocol (`docs/tasks/README.md`).

### Running (Wave A, Pi DeepSeek V4.1 Flash lanes)
| task | lane | PR | state |
|---|---|---|---|
| 001 gate-scripts | – | – | starting |
| 002 costmodel | – | – | starting |
| 003 tiny-models-kld | – | – | starting |
| 004 fp16-free-audit | – | – | starting |
| 005 engram-mxfp8 | – | – | starting |
| 006 topology-autotune-skeleton | pi | #1 | **merged** |
| 007 backend-ops-ref-gate | – | – | starting |
| 008 mxfp4-tg-kernel (Opus) | – | – | starting |
| 009 hier-barrier | – | – | starting |
| 010 numa-placement-planner | – | – | starting |
| 011 field-kit-v1 | – | – | starting |
| 012 op-inventory | – | – | starting |
| 013 server-defaults | – | – | starting |
| 014 bf16-snb-paths | – | – | starting |

### Next (Wave B candidates, spec after the gate + KLD harness land)
- Q8_0 TG kernel (after 008 lands the SNB repack framework), mbind loader + per-node replication
  (consumes 010's plan), per-node expert execution, fused MoE up/gate, IQ4_NL/Q4_0 kernels.

### Known facts / gotchas
- `test-backend-ops` without `-b CPU` skips CPU and tests nothing. `-b CPU` compares against the CPU
  `use_ref` reference path: a real oracle, but slow under SDE (MUL_MAT alone > 10 min) → filtered subsets (007).
- PCAlina has no objdump; `snb_scan.py` needs a dumpbin backend (task 001). Linux/ELF gate scanner:
  `docs/toolchain/scan-isa.sh` (whitelist the dr_flac `lzcnt` hits in libmtmd).
- `snb_scan.py` denylist has false positives (`vpcmpeqb`/`vpinsrb`/`vpextrb` xmm are AVX1-legal) and gaps (task 001).
- Linux oracle: Athlon X4 (qemu `-cpu SandyBridge`, gcc/clang/cmake) via `.dev/ssh/athlon.sh`; it is
  shared and loaded (~5 on 4 cores) → `nice`, `-j2`.

### Open questions / needs
- PBJLEUE WSL has only other projects' distros (asg-build, sweep-build, cliproxy-test; Debian 12, 4 cores,
  5 GB). No dedicated distro for this repo. Fake-NUMA (`numa=fake=4`) also needs a custom WSL kernel
  cmdline. Until decided, NUMA logic is tested with sysfs fixtures + QEMU on the Athlon.
