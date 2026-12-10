# 006 — Topology probe + autotune skeleton (`llama-snb-tune`, profile JSON)

Wave A · branch `task/006-topology-autotune-skeleton` · PLAN §2.1 (probe), §2.5 (autotune), D6, D13,
D25 (the kit starts with a probe step).

## Goal
A standalone tool that measures the machine it runs on and writes a **profile JSON** the engine (later
tasks) loads: NUMA topology, per-node read bandwidth, node-to-node bandwidth and latency matrices,
barrier cost. On the target it is the first thing the field kit runs. This task builds the skeleton and
the measurements; NUMA placement and kernel-variant tuning come later and only *add* fields.

## Design constraints
- C (C11) or C++17 in `tools/snb-tune/` (new CMake target `llama-snb-tune`, `LLAMA_BUILD_TOOLS`),
  shared code in `common/` only if two tools need it. No new external deps: **no libnuma required**
  (use raw `mbind`/`set_mempolicy`/`sched_setaffinity` syscalls on Linux; optional `numa.h` if found).
  Windows: compile and run as a single-node fallback (dev host only) via
  `GetNumaHighestNodeNumber`/`GetNumaNodeProcessorMaskEx`, so the MSVC gate builds it.
- SNB ISA only (AVX1 loads/streams, `_mm256_load_ps`/`_mm_stream_si128`, no AVX2). The BW kernel is
  a read-reduce with 4–8 independent accumulators over a buffer ≫ L3 (≥ 4× L3 total), plus a NT-store
  variant. Latency = pointer chase over a randomized cyclic permutation in 2 MB-page-sized regions
  (try `MADV_HUGEPAGE`; record whether THP was granted).
- Topology from Linux sysfs: `/sys/devices/system/node/node*/{cpulist,distance,meminfo}`,
  `/sys/devices/system/cpu/cpu*/topology/{physical_package_id,core_id,thread_siblings_list}`, cache
  sizes from `/sys/devices/system/cpu/cpu0/cache/index*/`. Also record kernel knobs the kit preflight
  cares about (D25): `/proc/sys/kernel/numa_balancing`, THP `enabled`/`defrag`, cpufreq governor,
  `intel_idle` max_cstate if visible, `/proc/cpuinfo` flags (assert: `avx` yes, `avx2`/`fma`/`f16c` no
  → warn if the box is not SNB-like).
- Modes: `--quick` (≤ 5 min on the target, D6: BW per node with 1, half and all cores of that node;
  local vs remote BW per node pair with 1 core and with all cores; latency matrix; barrier cost for
  {per-node, all-threads flat, hierarchical 2-level} at 1 thread/core and 2 threads/core) and `--deep`
  (placeholder flag, prints "not implemented yet", exit 0). `--max-threads`, `--max-seconds`,
  `--out profile.json`. On PCAlina, default `--max-threads 2` and a tiny buffer (`--dev`) so it runs
  in < 30 s (D29).
- Barrier microbench: implement a sense-reversing spin barrier, flat and 2-level (per-node then root),
  128 B-padded counters. Report ns per barrier round. This is a measurement, not yet the engine's
  barrier (that is a Wave B task), but write it so it can be reused.

## Profile JSON (schema v1, document in `tools/snb-tune/PROFILE.md`)
`{ "schema": 1, "tool_version", "timestamp", "host": {hostname, kernel, cpu_model, flags_ok, …},
"topology": {nodes:[{id, cpus:[…], mem_bytes}], distance:[[…]], packages, cores, threads_per_core,
caches}, "kernel_knobs": {…}, "bw_gbs": {local:[…per node, per thread count], matrix:[[…]]},
"latency_ns": [[…]], "barrier_ns": {flat:{…}, hier:{…}}, "warnings": […] }`.
Also ship a JSON Schema file and validate the output in the test.

## Oracle / proof
- Windows (PCAlina): build via `scripts/snb-build.sh` (target `llama-snb-tune`), run
  `sde.exe -snb -- llama-snb-tune --dev --max-threads 2 --out tmp/p.json` → exit 0, JSON validates.
  Run once natively too (`--dev`, 2 threads) for a sanity number; never present it as target speed.
- Linux: build on the Athlon (`.dev/ssh/athlon.sh`, `nice -n 19`, `-j2`, `~/lavx-scratch/006/`;
  only the `llama-snb-tune` target + deps; or zig-cross-compile on PCAlina inside the build lock and
  copy the binary). Run it under `qemu-x86_64 -cpu SandyBridge` with `--dev` → exit 0 + valid JSON. The
  Athlon is single-node, so also add a **sysfs fixture test**: `--sysfs-root DIR` reads a fake tree;
  commit fixtures for (a) the target: 4 nodes × 8 cores × 2 threads, distances 10/20/20/30-style
  (one 2-hop pair, see `docs/research/target-hardware.md` §1) and (b) 1 node. The test checks the
  parsed topology for both. Delete the scratch dir afterwards.
- `snb_scan.py` on the built binary once task 001 is merged (else say "SDE only").

## Budget
`--quick` total runtime on the target ≤ 5 min (estimate it from your loop sizes and the target BW
numbers; show the arithmetic). Binary must not allocate more than 1 GB per node in `--quick`.

## Done when
Tool + schema + fixtures + tests committed; SDE and QEMU runs exit 0 with valid JSON; PR shows the
`--dev` JSON from both, the fixture test output, and the target runtime estimate.
