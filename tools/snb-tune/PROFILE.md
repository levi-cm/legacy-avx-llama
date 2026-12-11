# `llama-snb-tune` profile JSON — schema v1

`llama-snb-tune` measures the machine it runs on and writes one JSON file. The engine turns this
into its NUMA placement plan and kernel-variant choices (later tasks); the field kit runs it as its
first step so a report always starts with real numbers instead of the estimates in
`docs/research/target-hardware.md`.

```
llama-snb-tune --quick --out profile.json          # field kit: <= 5 min on the target
llama-snb-tune --dev --max-threads 2 --out p.json  # dev host: tiny buffers, < 30 s
llama-snb-tune --deep                              # placeholder, prints "not implemented yet"
llama-snb-tune --no-bench --sysfs-root DIR --out p.json   # topology/knobs only (tests)
```

Compatibility rule: **schema v1 fields are never removed or renamed.** Later tasks only add fields
(or add optional object members). Unknown extra fields must be ignored by readers. The machine
readable form of this document is `profile.schema.json`; the test in `tests/test_snb_tune.py`
validates every profile it produces against it.

All numbers in the file are *measurements from the machine that ran the tool*. Numbers from
PCAlina/Athlon are dev-host sanity checks and must never be used as target performance
(`AGENTS.md`, D30).

## Top level

| field | type | meaning |
|---|---|---|
| `schema` | int | profile schema version, currently `1` |
| `tool_version` | string | `llama-snb-tune` version that wrote the file |
| `timestamp` | string | UTC, `YYYY-MM-DDTHH:MM:SSZ` |
| `mode` | `"quick"` \| `"dev"` | budget mode used for this run |
| `config` | object | resolved parameters (see below) |
| `host` | object | machine identity and CPU flags |
| `topology` | object | NUMA nodes, distances, packages/cores/threads, caches |
| `kernel_knobs` | object | preflight values the kit cares about (D25) |
| `placement` | object \| null | how memory was placed; `null` with `--no-bench` |
| `bw_gbs` | object (optional) | memory bandwidth, local per node and node-to-node |
| `latency_ns` | matrix (optional) | node-to-node load latency |
| `latency_meta` | object (optional) | latency probe details and THP status |
| `barrier_ns` | object (optional) | barrier cost, flat / hierarchical / per-node |
| `selftest` | object | `read_reduce`, `barrier_rounds`: `"ok"` \| `"fail"` |
| `timing` | object | wall time of the run and its budget |
| `warnings` | array of string | everything the tool wants a human to read |

Benchmark sections (`bw_gbs`, `latency_ns`, `latency_meta`, `barrier_ns`) are absent in
`--no-bench` mode and present otherwise.

## `config`

| field | meaning |
|---|---|
| `max_threads` | worker-thread cap for every measurement |
| `max_seconds` | whole-run budget (quick default 240, dev 20) |
| `buffer_bytes` | bandwidth buffer **per node**; `--quick` uses `max(4 × total L3, 256 MiB)`, capped at 1 GiB |
| `latency_region_bytes` | pointer-chase region per node (quick 32 MiB, dev 2 MiB) |
| `latency_stride_bytes` | pointer spacing, one pointer per cache line (64) |
| `barrier_rounds` | requested barrier rounds per measurement |
| `bw_reps_local`, `bw_reps_matrix` | passes over the buffer per bandwidth point |
| `seed` | latency permutation seed (deterministic with the same seed) |
| `sysfs_root` | sysfs tree that was read (`/sys` normally, fixture dir in tests) |
| `benchmarks` | `false` when `--no-bench` skipped the microbenchmarks |

## `host`

`hostname`, `os` (`linux` | `windows`), `kernel`, `cpu_model`, `arch` (`x86_64`),
`logical_cpus`, `flags_source` (`proc-cpuinfo` | `cpuid`), `flags_ok`, and `flags` with the
booleans `avx`, `avx2`, `fma`, `f16c`, `avx512f`, `bmi1`, `bmi2`, `lzcnt`, `ssse3`, `sse4_2`,
`popcnt`.

`flags_ok` means "this looks like Sandy Bridge": `avx` present and `avx2`, `fma`, `f16c`,
`avx512f`, `bmi1`, `bmi2`, `lzcnt` absent. A dev host normally reports `false`, and the tool adds
a warning; it does not refuse to run (the SDE/QEMU oracles cover ISA correctness).

## `topology`

| field | meaning |
|---|---|
| `source` | `sysfs` (Linux, real or `--sysfs-root`) or `windows-api` |
| `nodes[]` | `{id, cpus[], mem_bytes}` — `cpus` are the online logical CPUs of that node, `mem_bytes` from `nodeN/meminfo` (`null` if unknown) |
| `distance` | SLIT matrix from `nodeN/distance`; identity `10`s with `distance_known: false` if unreadable |
| `packages` | distinct `physical_package_id` values |
| `cores` | distinct (package, core) pairs = physical cores (threads excluded) |
| `threads_per_core` | logical CPUs / physical cores |
| `l3_bytes_total` | sum of distinct level-3 cache sizes on the box |
| `caches[]` | `{level, type, size_bytes, line_bytes, ways, shared_cpus}` from `cpu0/cache/index*` (Linux) or the LPI cache records (Windows) |

The 4-socket target fixture (`tests/fixtures/sysfs-target`) has 4 nodes × 8 cores × 2 threads and
the E5-4650 ring distances `10/20/20/30`: sockets `0-1-2-3-0` are one hop, the diagonals `0-2` and
`1-3` are two hops.

## `kernel_knobs`

Read where available, `null` otherwise: `numa_balancing` (`/proc/sys/kernel/numa_balancing`),
`thp_enabled` / `thp_defrag` (`/sys/kernel/mm/transparent_hugepage/*`, bracket token only),
`cpufreq_governor` (`cpu0/cpufreq/scaling_governor`), `intel_idle_max_cstate`
(`/sys/module/intel_idle/parameters/max_cstate`), `zone_reclaim_mode`
(`/proc/sys/vm/zone_reclaim_mode`). No knobs on Windows.

## `placement`

| field | meaning |
|---|---|
| `mbind` | `ok` (every node buffer bound), `partial`, `failed`, or `unavailable` (no binding: Windows dev host, or a non-Linux build) |
| `madvise_hugepage` | at least one `MADV_HUGEPAGE` call was accepted |
| `thp_granted` | `true`/`false` from `/proc/self/smaps` `AnonHugePages`, `null` if the platform cannot tell |

## `bw_gbs`

| field | meaning |
|---|---|
| `local[]` | per node: `{node, results[]}`; `results[]` = one entry per thread count (1, half the node's cores, all of its cores, clamped to `max_threads`) with `threads`, `read`, `nt_store` (GB/s, decimal), `read_seconds`, `store_seconds`, `read_bytes`, `store_bytes` |
| `matrix` | `[src][dst]` read GB/s with **all** cores of the source node reading a buffer bound to the destination node (buffer size = `buffer_bytes`) |
| `matrix_1t` | same matrix with **one** core of the source node |
| `matrix_nt_store` | same as `matrix`, non-temporal stores (write bandwidth) |
| `matrix_threads` | all-cores thread count used per source node |

## `latency_ns` / `latency_meta`

`latency_ns[src][dst]` is the dependent-load latency in ns: a thread pinned to one CPU of the
source node walks a randomized cyclic permutation in a region bound to the destination node (one
pointer per 64 B line, 2 MiB pages requested with `MADV_HUGEPAGE`). Each cell is the mean over one
full pass over the region after a verification pass. `latency_meta`:

| field | meaning |
|---|---|
| `region_bytes` | region size per destination node |
| `stride_bytes` | pointer spacing (64) |
| `hops` | lines in the permutation (= hops per measured pass) |
| `permutation_ok` | the permutation is a single cycle covering every line (false = measurement invalid) |
| `thp_granted` | `1` granted, `0` not granted, `-1` unknown, per destination node (replicated per cell) |

## `barrier_ns`

Three groups, each `{rounds, points[]}`; a point is
`{node?, threads, nodes, threads_per_core, rounds, ns_per_round}`:

| group | what it measures |
|---|---|
| `flat` | one sense-reversing flat barrier over all participants (one thread per physical core, then one per hardware thread) |
| `hier` | two-level barrier: per-node group barrier then a root barrier across the group leaders |
| `pernode` | flat barrier inside a single node only, one point per node (`node` set) |

`ns_per_round` is the slowest participant's wall time divided by completed rounds, so it is the
barrier's cost, not an average over threads. Barriers use 128 B padded control words
(`docs/research/target-hardware.md` §1: adjacent line prefetch pulls 128 B pairs) and `PAUSE`
spinning — no futex, matching the token-loop requirement.

## How the measurements work (short)

- **Bandwidth**: 8 independent `vaddps ymm` accumulators over `vmovaps ymm` loads (SNB: one 256-bit
  load per cycle, no FMA) with each thread streaming its own slice; the non-temporal variant uses
  `vmovntps` and counts store bytes. Each point streams `reps × buffer_bytes`.
- **Latency**: `p = *(char * volatile *)p` over a shuffled single-cycle permutation; a wrong cycle
  makes `permutation_ok` false rather than producing a plausible wrong number.
- **Barrier**: sense-reversing with padded `count`/`sense` words; 2-level variant has per-node
  counters plus a 4-way root. Bookkeeping is checked in `selftest`.
- **Selftest**: the AVX read-reduce is compared against a scalar reference and both barrier types
  are checked for early release; a failing selftest exits non-zero (3).

## Budget (`--quick`, target box: 4 × E5-4650, 80 MiB L3 total, DDR3-1333)

`buffer_bytes = 4 × 80 MiB = 320 MiB` per node; 1.28 GiB across 4 nodes, ≤ 1 GiB per node.
Wall-clock estimate from the loop sizes and the roofline numbers (`target-hardware.md` §0/§2.2,
read ≈ 30 GB/s per socket, remote 1-hop ≈ 4.4 GB/s at 8 threads, 1-core remote ≈ 1.5 GB/s):

| phase | work | estimate |
|---|---|---|
| local BW | 4 nodes × 3 thread counts × 2 variants × 4 passes × 320 MiB | ≈ 4 × 3 × 2 × 1.28 GiB / 12-30 GB/s ≈ 2 s |
| node matrix | 4×4 pairs × (1-core read + all-core read + all-core NT store) × 2 passes | 12 remote 1-core cells ≈ 12 × 0.64 GiB / 1.5 GB/s ≈ 5 s, rest ≈ 3 s |
| latency | 4×4 cells, 512K hops × 2 passes at ~90-200 ns | 16 × 2 × 512K × 150 ns ≈ 2.5 s |
| barrier | 3 groups × 2 sizes × 2000 rounds at 1-10 µs | ≈ 0.3 s |
| buffers | first touch 4 × 320 MiB at ~10-30 GB/s | ≈ 0.2 s |
| **total** | | **≈ 15 s**, hard cap `--max-seconds 240` |

The tool also stops each measurement early when `--max-seconds` expires and marks the profile
partial, so a slow/busy box still produces a valid file.

## Known limits (v1)

- Windows is a single-node dev fallback: no `mbind`, no THP information, `distance_known: false`.
- `--deep` (30-60 min, kernel-variant autotuning) is a placeholder for Wave B.
- Cache topology is read from `cpu0` only (sysfs repeats it per CPU).
- Bandwidth is read/reduce and NT-store; no STREAM triad/copy (the engine streams weights one way).
- Barrier numbers are a microbenchmark, not the engine's threadpool barrier (Wave B task).
