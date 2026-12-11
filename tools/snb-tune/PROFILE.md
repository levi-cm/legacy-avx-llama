# `llama-snb-tune` profile JSON — schema v2

`llama-snb-tune` measures the machine it runs on and writes one JSON file. The engine turns this
into its NUMA placement plan and kernel-variant choices (later tasks); the field kit runs it as its
first step so a report always starts with real numbers instead of the estimates in
`docs/research/target-hardware.md`.

```
llama-snb-tune --quick --out profile.json          # field kit: <= 5 min on the target
llama-snb-tune --dev --max-threads 2 --out p.json  # dev host: tiny buffers, < 30 s
llama-snb-tune --deep                              # placeholder, prints "not implemented yet"
llama-snb-tune --no-bench --sysfs-root DIR --out p.json   # topology/knobs only (tests)
llama-snb-tune --dev --no-tg --out p.json          # skip the TG kernel/thread sweep (no `tuning`)
```

Compatibility rule: **schema v1 fields are never removed or renamed.** Later tasks only add fields
(or add optional object members). Unknown extra fields must be ignored by readers. The machine
readable form of this document is `profile.schema.json`; the test in `tests/test_snb_tune.py`
validates every profile it produces against it.

**v2** (task 033) adds the `tuning` section — the choices the engine can apply — and
`selftest.tg_kernel`. Both are optional, so v1 files keep loading (an engine that sees a v1 profile
still gets the NUMA strategy from the bandwidth matrix, and its own thread defaults).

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
| `tuning` | object (optional, v2) | the choices the engine applies: threads/HT, NUMA mode, barrier, prefetch |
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

## `tuning` (schema v2, task 033)

The measured answers to the questions the engine has to decide on the target. Written only when the
TG sweep ran (so absent with `--no-bench` and with `--no-tg`, and absent from v1 files).

| field | meaning |
|---|---|
| `timestamp` | when the tuning measurements ran |
| `threads_per_node` | best threads **per NUMA node** for TG, out of the swept set (`tg.thread_counts`) |
| `ht_tg` | `1`/`0`/`-1`: does TG want both hyperthreads of a core |
| `ht_pp` | `1`/`0`/`-1`: does the 4-column (PP proxy) measurement want them |
| `pp_threads_per_node` | the thread count the 4-column comparison was won at, per node (0/absent = derive from `ht_pp` and `threads_per_node`) |
| `numa_mode` | `replicate` when remote/local read bandwidth < 0.5, else `distribute`; `null` on one node |
| `barrier` | `hier` when the hierarchical barrier beats flat by > 2 % at the chosen thread count, else `flat`; `null` on one node |
| `prefetch_bytes` | best MXFP4 GEMV prefetch distance of the sweep; `0` = off, `-1` = not swept |
| `tg` | the per-node TG sweep: `weights_bytes`, `k` (=4096), `columns` (`1` = TG, `4` = PP proxy), `thread_counts`, `kernel_selftest_ok`, `points[]` (`node`, `threads`, `cores`, `ht`, `columns`, `reps`, `weights_per_s`, `gbs`, `seconds`, `weights`, `bytes`) and one `all_nodes` point at the chosen setting |
| `barrier_at` | the flat/hier comparison the choice used: `{threads, flat_ns, hier_ns}` |
| `prefetch` | `{swept, best_bytes, points[]}` with `bytes`, `weights_per_s`, `gbs` per distance |
| `why` | one sentence per decision, with the numbers it came from (the engine logs these) |

Rules the numbers follow:

- A thread count is only raised above the previous best when it is **> 2 % faster** (headroom, D20);
  preferring fewer threads costs nothing and leaves the box responsive.
- `ht_pp` is decided on the 4-column point (the kernel's widest batched shape), not on a GEMM.
- `numa_mode` uses the measured bandwidth ratio; the tool cannot run the engine, so "replicate" is
  an inference from the matrix, not an A/B run of `--numa replicate`.
- Everything is a *model of the engine kernel*: the same 68-byte R4 block layout, the same 4.25 bpw
  DRAM stream and the same instruction mix per weight (see below). Numbers are for ranking choices
  on this box, not for claiming absolute speed.

## How the engine applies a profile (task 033)

```
llama-cli     --tune-profile profile.json ...     # or LLAMA_TUNE_PROFILE / LLAMA_ARG_TUNE_PROFILE
llama-server  --tune-profile profile.json ...
llama-bench   -tp profile.json ...                 # same flag and environment
              --no-tune-profile                   # never apply one, not even the default location
```

- **Default location** (used when the flag is absent): `kit/profile.json`, found by walking up from
  the binary's directory to the repository root (the directory with `CMakeLists.txt`, at most 6
  levels), then `kit/profile.json` in the working directory. `build-kit/bin/llama-cli`,
  `.dev/build-snb/bin/llama-cli` and a run from the repo root all find it. The kit writes it there
  after its tune stage, so `kit/serve.sh` needs no extra flag.
- **Explicit flags always win.** `-t`, `-tb`, `--numa`, `-C`/`-Cr`/`--cpu-strict` and the
  `GGML_BARRIER` / `GGML_MXFP4_SNB_PREFETCH` environment variables are never overridden; the profile
  only fills what is unset, and the engine logs each decision:
  `common_apply_tune_profile: machine profile ... -> -t 32, -tb 64, numa replicate, GGML_BARRIER=hier`
  (plus one line per decision at `-lv 3`).
- **What is applied**: `-t` = `threads_per_node × nodes`, `-tb` = `pp_threads_per_node × nodes` (a
  profile without that field falls back to doubling `threads_per_node` when `ht_pp` is set), the NUMA
  strategy, `GGML_BARRIER` (multi-node only), and `GGML_MXFP4_SNB_PREFETCH` (runtime override of the
  kernel's compile-time distance; `0` = off).
- **Pinning**: with more than one node the engine pins thread *i* to node *i % nodes* through the
  NUMA strategy (the same mapping `--numa replicate` uses for its per-node weight copies). A user
  cpumask (`-C`/`-Cr`) or `--cpu-strict` wins: the profile's NUMA strategy is then **not** applied at
  all (it would replace the user's mask with a whole node), unless the user also passed `--numa`.
- **One node** (dev host, Windows): nothing NUMA-specific is applied and the flat barrier stays; the
  thread counts and the prefetch distance still apply.
- **Clamping**: a thread count above this host's logical CPUs is clamped, with a log line, so a
  profile from another machine cannot ask for more threads than exist here.
- **llama-bench** has one thread count for TG and PP, so `-tp` fills `-t`, `--numa` and the two
  environment settings (and `--numa replicate` was added there for the same reason).
- A profile that fails to parse is a warning, never a fatal error: the run continues with defaults.

## How the measurements work (short)

- **Bandwidth**: 8 independent `vaddps ymm` accumulators over `vmovaps ymm` loads (SNB: one 256-bit
  load per cycle, no FMA) with each thread streaming its own slice; the non-temporal variant uses
  `vmovntps` and counts store bytes. Each point streams `reps × buffer_bytes`.
- **Latency**: `p = *(char * volatile *)p` over a shuffled single-cycle permutation; a wrong cycle
  makes `permutation_ok` false rather than producing a plausible wrong number.
- **Barrier**: sense-reversing with padded `count`/`sense` words; 2-level variant has per-node
  counters plus a 4-way root. Bookkeeping is checked in `selftest`.
- **TG kernel**: synthetic weights in the repacked MXFP4 **R4** layout of the engine kernel
  (task 008): 68 B per 32 weights x 4 rows (64 B packed nibbles + 4 B E8M0 scales, 4.25 bpw), inner
  loop = `pshufb` LUT decode + `pmaddubsw` against pre-broadcast q8 quads + one `pmaddwd` per 32
  weights, two blocks per `ymm` float step. Each thread streams its own slice of the per-node
  buffer; a point is at least `reps` passes and at least 0.5 s (0.2 s in `--dev`) long.
- **TG self-test**: the kernel is compared against a scalar decoder of the same layout (even and odd
  block counts, 1 and 4 columns) before any timing; a mismatch skips the whole sweep and exits 3.
- **Selftest**: the AVX read-reduce is compared against a scalar reference, both barrier types are
  checked for early release, and the TG kernel against its scalar reference; a failing selftest
  exits non-zero (3).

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
| TG sweep (v2) | 4 nodes × 5 thread counts × 2 column settings × 64 MiB at ~30 GB/s | 40 × 2.2 s ≈ 90 s |
| TG all nodes + prefetch | (4 × 64 MiB at 4 × 30 GB/s) + 5 × 2.2 s | ≈ 14 s |
| **total** | | **≈ 2 min**, hard cap `--max-seconds 240` |

The TG points are additionally capped per point (`measure_max_seconds = 3 s`) and as a phase
(`--max-seconds` minus what the earlier phases used), so a slow or busy box finishes the quick pass
in ≈ 2.6 min worst case and marks the profile partial instead of overrunning. TG weights are
`max(2 × node L3, 64 MiB)` per node (capped at 256 MiB): 64 MiB is > 3× the 20 MB L3 of an E5-4650,
so the stream is DRAM-bound, which is what the thread/HT decision needs.

The tool also stops each measurement early when `--max-seconds` expires and marks the profile
partial, so a slow/busy box still produces a valid file.

## Known limits (v2)

- Windows is a single-node dev fallback: no `mbind`, no THP information, `distance_known: false`.
- `--deep` (30-60 min, kernel-variant autotuning) is a placeholder for Wave B.
- Cache topology is read from `cpu0` only (sysfs repeats it per CPU).
- Bandwidth is read/reduce and NT-store; no STREAM triad/copy (the engine streams weights one way).
- Barrier numbers are the microbenchmark of task 006/009, not the engine's own `ggml_barrier` with a
  real graph; the comparison is the same flat-vs-two-level algorithm, so the ranking holds, the
  absolute number does not.
- The TG kernel is a *model* of the engine's MXFP4 R4 kernel (same layout, stream and instruction
  mix), not the engine object it measures; it is not linked against ggml on purpose (the tool stays
  standalone for the field kit).
- Only MXFP4 exists in this tree; the Q8_0 / Q4_K repack kernels of lanes 020/025 are not measured
  yet (they fall back to their plain `vec_dot` in the engine, which is what the tool does not model).
- The PP proxy is a 4-column GEMV, not a GEMM: `ht_pp` is a direction, not a promise.
- `numa_mode` is inferred from the bandwidth matrix; nobody runs the engine A/B on the box.
- The prefetch sweep runs on node 0 with one column; a distance that wins there is assumed to win
  everywhere (the kernel is the same code on every node).
- The engine's default location for a profile is `kit/profile.json` (next to the binary or in the
  working directory), which is what the kit writes; there is no system-wide location.
