# NUMA on a real 4-socket box: review and hardening (task 056)

Scope: every NUMA-touching path, read end to end for a 4 × E5-4650 Linux box (sysfs layout of
`tools/snb-tune/tests/fixtures/sysfs-target`: node k = cpus `8k..8k+7, 32+8k..32+8k+7`, HT siblings 32 apart):
#18 replicas (`CPU_NUMA_REPL`, mbind), #19 hierarchical barrier, #29 `CPU_NUMA_SHARD` + MMID row-split hook,
#26 tune profile → threads / NUMA mode / pinning, `llama-snb-tune` affinity + mbind, `set_numa_thread_affinity`.
Line numbers: "main" = `origin/main` c1428aa, "now" = this branch.

## What was checked and holds

* **Thread → node mapping is consistent everywhere**: pin `ith % n_nodes` (`set_numa_thread_affinity`), replica
  `ith % n_replicas` (`ggml_cpu_numa_repl_data`), shard node `ith % n` (`ggml_cpu_mmid_work_init`), barrier group
  `ith % n_groups` (`ggml_barrier_hier_wait`). All four use the node count from `ggml_numa_init`, so they agree as
  long as `n_nodes ≤ 8` (the target has 4). The pin is by node cpuset, not by CPU number, so the sysfs numbering
  (siblings 32 apart, nodes not `i % 4`) does not matter.
* **mbind**: mask of 2 longs, `maxnode = 129` → nodes 0..127; flags 0 on fresh anonymous mappings (nothing to
  move). Replicas are bound before the loader's `set_tensor`; shard parts are bound in `init_tensor`, which runs at
  allocation, before any write; parts start on page boundaries (`GGML_NUMA_SHARD_PART_ALIGN` from a page-aligned
  base). `vm.max_map_count`: ≈ 480 VMAs for DSV4.1 (40 layers × 3 expert tensors × 4 parts), far below 65530.
* **Hierarchical barrier**: correct for any partition (design §, test-barrier-hier); group = node when pinned.
* **Shard split when `nth < n`**: thread `ith` takes whole nodes `k ≡ ith (mod nth)` — correct, partly remote.

## Failure modes found

| # | sev | where (main) | failure on the real box | consequence | status |
|---|---|---|---|---|---|
| 1 | high | `ggml-cpu.c:2952-3002` `set_numa_thread_affinity` | pins thread `i` to *all* CPUs of node `i % n` from sysfs, ignoring the inherited affinity (taskset, `numactl -N/-C`, cgroup cpuset). With `numactl`/`taskset` the pin succeeds and the threads leave the restriction; under a cgroup cpuset every pin fails with EINVAL | kit stage 7 "node0" bench (`numactl --cpunodebind=0 --membind=0` + the kit profile's `--numa replicate`) actually ran on all 4 nodes with replicas mbind-ed to nodes 1-3 (VMA policy beats `--membind`); in a container: all threads unpinned (silent remote reads) | **fixed**: nodes and their CPU lists are cut to the inherited affinity (`ggml_numa_cut_to_affinity`, now `ggml-cpu.c:901`); replicas, shard parts and barrier groups follow the cut node count; mbind uses the real sysfs id (`ggml_cpu_numa_node_id`) |
| 2 | high | same, `:2996-2999` | a failed pin prints `warning: pthread_setaffinity_np() failed` **per thread per graph** (once per token in TG, ×32 threads) and nothing else | log flood, the real problem (threads floating) is never stated | **fixed**: one `NUMA-CHECK FAIL pin` line + counters in the summary |
| 3 | high | `ggml-cpu.c:942-955` node CPU lists | a node without CPUs (memory-only node: CXL/NVDIMM, or all its CPUs offline) gets an empty cpuset → pin EINVAL, and a replica / expert part / barrier group for a node no thread runs on | 1/n of the threads unpinned, the rows of that part computed by floating threads | **fixed** by the same cut (CPU-less nodes dropped) — proven in the QEMU guest with a memory-only node 4 |
| 4 | med | `ggml-cpu.c:3004-3025` `clear_numa_thread_affinity` | resets the main thread to *all* CPUs after every graph | main thread escapes a taskset/numactl restriction between graphs; under a cgroup it fails and warns per graph | **fixed**: restores the affinity the process started with |
| 5 | med | nothing checked that a thread is on its node | e.g. a CPU of the mask offline/isolated, scheduler quirks, wrong mapping after a future change | silent remote reads | **added**: every thread verifies once per node with `getcpu` right after its pin (the syscall migrates synchronously); `NUMA-CHECK <OK/WARN/FAIL> threads: ...` summary with per-node thread split, pin ok / wrong node / failed, barrier mode + groups |
| 6 | med | `numa-repl.cpp:91-109` mbind failure | `GGML_LOG_WARN` per region, then first-touch placement; `llama-cli` runs at `-lv 0` (errors only) so the warning is not even printed | replicas/parts silently on the loader's node; the whole point of `--numa replicate` lost without a trace | **added**: every bound region is recorded; after the first graph `move_pages(2)` (query mode) samples 8 pages per region: `NUMA-CHECK FAIL placement: ... N on another node (node a -> node b)` / `OK`. Printed with `fprintf`, independent of `-lv` |
| 7 | med | MPOL_BIND, `numa-repl.cpp:96` | `MPOL_BIND` never spills: if a node runs out (other tenants, hugepage reservations, a replica policy that does not fit), the kernel **OOM-kills** the process, no error path | load dies without a message | **added**: per-node sum of bound bytes vs the node's `MemFree + file pages` at its first binding → `NUMA-CHECK WARN memory` before it can happen |
| 8 | med | `tools/snb-tune/bench.cpp:602` | bandwidth buffers are first-touched by the (unpinned) main thread; when mbind fails (container, old kernel) all 4 "node" buffers land on one node | the remote/local matrix — the input of the `numa_mode` decision — measures nothing, silently | **fixed**: first touch from a CPU of the node when the bind failed (as `tgbench.cpp` already did) |
| 9 | med | `bench.cpp:727` + `:306` latency matrix | `measure_latency` pins the main thread to node i's CPU and never unpins; the next region is built (first-touched) while pinned to the previous node, and the main thread stays pinned for the rest of the run | wrong latency matrix when unbound; later phases start from a pinned main thread | **fixed**: region built pinned to its own node, unpinned after the matrix |
| 10 | med | `platform.cpp` `pin_current_thread` callers (`bench.cpp:141,306,334`, `tgbench.cpp:383`) ignore the return value | a refused pin (restricted affinity) leaves that measurement on a floating thread | the profile's per-node numbers / thread decision are not per node, silently | **fixed**: refused pins counted → `NUMA-CHECK FAIL tune pin` in the profile's `warnings`; `NUMA-CHECK WARN tune affinity` when CPUs are outside the process affinity |
| 11 | med | `common/common.cpp:466`, `llama-bench.cpp` profile clamp | the profile's thread count (8 × 4 nodes) is clamped to `hardware_concurrency()`, which ignores the affinity | under taskset/numactl/cgroup: more spinning threads than allowed CPUs → oversubscribed spin barriers, order-of-magnitude stalls | **fixed**: clamp to the affinity count (`common_tune_logical_cpus`) |
| 12 | low | env test switches | `GGML_NUMA_FAKE_NODES` left set on the box: no pinning, no mbind; `GGML_BARRIER_FAKE_NODES`: barrier groups ≠ nodes | silent | **added**: `NUMA-CHECK WARN replicas` / `threads ... groups != nodes` |
| 13 | low | thread count not a multiple of the node count (`-t 30`) | node with fewer threads is the critical path for its rows (shard) | silent slowdown | **added**: WARN in the threads summary |
| 14 | low | `ggml-cpu.c:904-910` node enumeration stops at the first missing `nodeN` | nodes after a gap (offline node) are not seen | only on boxes with sparse node ids; not the target | listed |
| 15 | low | x1 tensors (Engram table, norms, non-replicated weights) come from the GGUF mmap | page cache placement = whichever thread faults first; `kit/serve.sh` does not add `numactl --interleave=all` (design §3.2) | possible hot node for Engram rows | listed → lane 055 (KV / single-copy placement) |
| 16 | low | pin is per node, not per core | with 8 threads on a 16-HT node two threads may share a core until the load balancer spreads them | short transient; HT decision comes from the tune sweep | listed |
| 17 | info | kit | the kit never ran the engine's own NUMA paths at the tuned thread count when `--no-profile`; probe did not capture `Cpus/Mems_allowed_list`, `vm.max_map_count` | restricted kit shells unnoticed | **added**: `report/numa-check.log` run (`--numa replicate`, tuned threads), probe warnings `affinity_restricted`, `mems_restricted`, `max_map_count_low`, REPORT.md "NUMA self-checks" table built from every `NUMA-CHECK` line under `report/` |

## Self-check lines (stderr, unconditional, prefix `NUMA-CHECK <OK|WARN|FAIL> <topic>:`)

| topic | when | source |
|---|---|---|
| `init` | `--numa` given but no/one node visible (BIOS node interleaving, `numa=off`, no sysfs) | `ggml_numa_init_impl` |
| `affinity` | the process affinity covers only part of the machine (which nodes the engine uses) | `ggml_numa_cut_to_affinity` |
| `pin` | first pin failure / first thread on a wrong node | `set_numa_thread_affinity` |
| `threads` | after the first graph and on every thread-count change (TG/PP): nodes, per-node split, pin counters, barrier | `ggml_numa_selfcheck` |
| `placement` | after the first graph that follows new bindings: `move_pages` sample of every bound region | `ggml_cpu_numa_placement_check` |
| `memory` | bound bytes would exceed a node's free memory + page cache | `numa_mbind_range` |
| `replicas` | `GGML_NUMA_FAKE_NODES` on a real multi-node box | `ggml_cpu_numa_repl_init` |
| `tune affinity`, `tune pin` | llama-snb-tune ran restricted / had refused pins (in the profile's `warnings`) | `tools/snb-tune/main.cpp` |

`kit/lib/report.py` collects all of them (deduplicated, FAIL first) into REPORT.md § 5 "NUMA self-checks".
