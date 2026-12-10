# 011 — Field kit v1 (`kit/run.sh`)

Wave B · branch `task/011-field-kit-v1` · D12, D18, D19, D25, D27, PLAN §2.7.

## Goal
The server owner (no shell help from us, D25) runs **one script** on the Debian/Ubuntu target and gets a
`report/` folder + `REPORT.md` he pastes into a GitHub issue (D19). v1 = skeleton with all stages wired;
stages whose tools don't exist yet (tune, NUMA plan, bench on real model) detect that and report
"not available in this version" instead of failing.

## Stages (each: log file, status line, timing, never abort the whole kit unless the build fails)
0. `kit/run.sh [--yes] [--model PATH] [--skip-apt] [--out DIR] [--dry-run]`; `--dry-run` prints every
   command without running anything that changes the system.
1. **Probe (D25, first)**: `lscpu`, `/proc/cpuinfo` flags (assert avx yes, avx2 no → warn if not SNB-class),
   `numactl -H` (if present) else sysfs, `dmidecode -t 17` (sudo; DIMM speed/population), kernel version,
   `/proc/sys/kernel/numa_balancing`, THP enabled/defrag, hugepages, cpufreq governor, C-state limits,
   `free -g`, disk free, BIOS/board strings. Write `report/probe.json` + human summary. Flag known bad
   settings (numa_balancing=1, governor≠performance, node interleave on in BIOS = only 1 NUMA node seen).
2. **Deps**: `apt-get install -y build-essential cmake git python3 numactl` (only with `--yes` or prompt;
   `--skip-apt`).
3. **Build**: cmake with `-march=sandybridge -mtune=sandybridge` + the `GGML_*` flags from
   `scripts/snb-build.sh` (Linux equivalent), `-j$(nproc)`, Release, into `build-kit/`.
4. **ISA scan**: `python3 docs/toolchain/snb_scan.py` on all built binaries (objdump present on Debian).
5. **Tests**: `test-quantize-fns`, `test-backend-ops -b CPU` subset (reuse `scripts/tbo.sh` if present),
   native (this *is* the target CPU).
6. **Tune**: `llama-snb-tune --quick --out report/profile.json` if the binary exists.
7. **Bench**: tiny model smoke run (generate a tiny model via `scripts/tiny-models/gen_tiny.py` if present,
   else skip); if `--model` given: `llama-bench` TG/PP at a few thread counts and `numactl` modes, with a
   hard time limit.
8. **Server config (D27)**: generate an API key (`openssl rand -hex 32` or python secrets), write
   `kit/server.env` (bind address = the primary LAN IPv4, port 8080, `--api-key`, KV cache q8_0) and a
   `kit/serve.sh` that starts `llama-server` with it. Don't start it automatically. Never print the key
   into `REPORT.md`.
9. **Report**: `report/REPORT.md` (machine summary, stage status table, key numbers, warnings, attached
   file list) + `report.tar.gz`. Redact hostnames/IPs/serials/MACs from the report by default
   (`--no-redact` to keep).

## Oracle / proof
- `shellcheck` clean if available (on the Athlon or via any Linux host), `bash -n` everywhere.
- Dry run on the Athlon (Void Linux, not Debian: apt stage must detect "no apt" and skip cleanly):
  `.dev/ssh/athlon.sh`, `~/lavx-scratch/011/`, `nice -n 19`; `--skip-apt --dry-run` full pass, then a
  real run of stage 1 (probe) and 9 (report) only. No build there (CPU too weak/shared); delete scratch.
- Fixture test for the probe parser: commit sample outputs (`lscpu`, `numactl -H`, `dmidecode -t 17`) for
  a 4-socket E5-4650 box (write them from `docs/research/target-hardware.md` facts) and assert the
  summary flags.
- PR shows a sample `REPORT.md` from the Athlon run (redacted).

## Done when
`kit/run.sh` + `kit/README.md` (for the server owner: 1 page, plain English) + fixtures + tests; dry run
and probe/report run shown in the PR.
