# 056 — Review: will the NUMA code work on a real 4-socket Linux box? (we only tested fake nodes)

Review / hardening · branch `task/056-numa-review` · Opus lane · D25 (the server owner runs once, no second chance).

## Why
#18 (dense replicas, `CPU_NUMA_REPL`), #19 (hierarchical barrier), #29 (`CPU_NUMA_SHARD`, row-split hook), #26 (tune profile → pinning,
NUMA mode), #1/#26 (`llama-snb-tune` mbind/affinity) were verified with fake nodes on Windows/QEMU and one real node (Athlon `bind:0`).
Real multi-socket behaviour (CPU numbering across sockets, HT sibling layout, `mbind` with MPOL_BIND/strict on 4 nodes, page sizes/THP,
`vm.max_map_count`, first-touch vs bind order, thread→node mapping when cpus are not `i % 4`, `numactl`/cgroup restrictions, failure paths)
is untested.

## Work
1. Read every NUMA-touching path end to end and list concrete failure modes on a 4 × E5-4650 box (Linux sysfs layout from
   `tools/snb-tune/tests/fixtures/sysfs-target`), each with file:line, likelihood, and consequence (crash / silent slowdown / wrong
   output).
2. Fix the real bugs you find (small, tested), add startup self-checks that log loudly when placement silently degrades (e.g. mbind failure,
   thread on wrong node, replica count ≠ node count), and extend the kit's report to capture them (`kit/` probe/report).
3. Prove with the sysfs fixtures + QEMU `-numa` if feasible (qemu-system with 4 NUMA nodes on the Athlon is allowed if it stays small:
   ≤ 2 GB RAM, nice, cleaned up) or targeted unit tests. `bash scripts/gate.sh` PASS.
