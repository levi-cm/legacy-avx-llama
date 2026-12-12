# 108 — Field kit: save the full system and RAM configuration as JSON

M2 · kit · branch `task/108-kit-sysinfo` · orchestrator (owner request 2026-12-12: "include a script that saves the full RAM
configuration and the full system information as a JSON file")

## Why
Before the first test run on the target box, the owner wants one file that records the machine exactly as it is. That means every
DIMM slot, the memory arrays and ECC state, per-node memory, CPU, BIOS and board, kernel knobs, sensors and the hardware event log.
The kit's probe stage (stage 1) already captures most facts, but only inside a full kit run, and its `probe.json` deliberately
leaves out serials, empty slots and most raw detail.

## Work
1. `kit/sysinfo.sh`: standalone and read-only. It reuses `kit/lib/probe_capture.sh` and adds:
   - full `dmidecode`, `lshw -json`, per-node meminfo and huge pages, `lsmem`, EDAC counters (`/sys/devices/system/edac`,
     `edac-util`) and `vm.*` sysctls;
   - CPU vulnerabilities, frequency and turbo state, and `lscpu -J/-e/-C`;
   - `ipmitool` FRU/SDR/SEL, `sensors -j`, hardware lines from `dmesg`, `lspci`, `lsblk -J` and the toolchain.

   Root-only parts are recorded as skipped, never prompted for. Each command has a 60 s timeout. Network configuration is never
   collected.
2. `kit/lib/sysinfo.py`, stdlib only: turns the raw directory into one JSON document (`lavx-sysinfo/1`):
   - `summary`;
   - `memory.config`: every slot with all DMI fields, plus arrays, mapped ranges and a summary;
   - per-node memory and EDAC counters;
   - the `cpu`, `numa`, `board`, `kernel`, `sensors`, `logs`, `storage`, `pci` and `toolchain` sections;
   - `checks`: the probe rules plus ECC errors, mixed DIMM speeds or parts, and BMC memory/thermal events;
   - `availability`, `capture_rc`, and `raw` (every file verbatim).

   `--redact` applies the report's redaction rules to every string, and also redacts the values of serial and UUID keys.
3. Documentation: `kit/README.md` and `docs/OWNER-RUN.md` (new step 2, before the kit run).

## Oracle / proof
- `python3 kit/tests/test_sysinfo.py`: fixture tests. They cover a full capture as root (32 of 33 slots populated, 1024 GiB, ECC,
  EDAC 3 CE), DMI list fields, per-node meminfo, IPMI parsing, redaction leaving no secret, a capture without root, an empty
  directory, and the CLI.
- `bash kit/tests/run-tests.sh`: syntax checks, the tests above, and `sysinfo.sh --print-only`, which must write nothing.
- A real run on a Linux host, the Athlon, without root.

No compiled code changes, so the gate steps for the build, SDE tests and graph checks are not affected.
