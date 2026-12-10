# 009 — Hierarchical, NUMA-aware threadpool barrier

Wave B · branch `task/009-hier-barrier` · PLAN §2.2, M1 (D13).

## Why
TG on the target is BW + sync bound. A DSV4.1 token runs hundreds of graph nodes, each ending in a
`ggml_barrier`. Mainline's barrier (`ggml/src/ggml-cpu/ggml-cpu.c` ~:585-616) is one flat atomic
counter + `n_barrier_passed` spin over all threads: with 32–64 threads on 4 sockets every arrival is a
cross-socket cache-line transfer (~140–200 ns per hop, `docs/research/target-hardware.md`). Budget from
research: hierarchical barrier ≈ 1–1.5 µs at 32–64 threads.

## Work
1. Sense-reversing **2-level barrier**: per-NUMA-node group (threads of one socket arrive on a node-local,
   128 B-padded counter; the last arriver of each node goes to a 4-way root), release by a root sense flag
   each node's threads spin on (one line per node, written once by the root winner → one broadcast per
   node). Spin with `_mm_pause`; keep mainline's hybrid poll/sleep behaviour intact around it.
2. Group mapping: from the threadpool's CPU affinity / NUMA mode (`set_numa_thread_affinity`
   ~:2335-2402 and `ggml_numa_init`). When NUMA is off or there is 1 node: flat barrier behaviour must be
   identical to today (same code path or proven equivalent). Expose the mode via an env var
   `GGML_BARRIER=flat|hier` (default `hier` when > 1 node is detected) for A/B on the target.
3. Keep `ggml_barrier` API unchanged. No change to op scheduling, chunking or numerics.
4. Microbench `tests/test-barrier.c` (or extend an existing test): N threads × K rounds, each round
   threads write a per-thread slot before the barrier and check all slots after → detects a broken barrier.
   Runs with 2 threads on PCAlina (D29) and up to 16 on the Athlon under QEMU (functional only).
5. Model the cost on the target (no timing from dev HW): count cross-socket line transfers per barrier
   for flat vs hier at 32 and 64 threads, multiply with the latency numbers from
   `target-hardware.md`; put the table in the PR.

## Oracle / proof
- `test-barrier` under SDE `-snb` (2 threads, flat and hier, 10^5 rounds) exit 0; under
  `qemu-x86_64 -cpu SandyBridge` on the Athlon (Linux build, `nice -n 19`, `-j2`, `~/lavx-scratch/009/`,
  delete after) with 4 and 16 threads, plus a fake 4-node mapping (env override for the node of each
  thread, e.g. `GGML_BARRIER_FAKE_NODES=4`, test-only).
- `test-backend-ops -b CPU -o MUL_MAT` subset and `test-quantize-fns` still pass (SDE, 1 worker).
- Bit-exact: no numerics change → `llama-perplexity` on a tiny model (from `.dev/models/`, `-t 2`)
  identical output to main's build.

## Done when
Barrier + test + cost model in the PR; flat path unchanged when NUMA is off; all oracles green.
