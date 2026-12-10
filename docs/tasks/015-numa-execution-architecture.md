# 015 — NUMA execution architecture: per-node CPU devices (design + working prototype)

Wave B · branch `task/015-numa-exec` · PLAN §2.1 (D15 "smart routing", D13 "NUMA-aware load") ·
difficulty: very high (Opus lane).

## Problem
TG on the target is bandwidth-bound per socket (≈ 30 GB/s local, remote ≈ 4 GB/s per 8 threads). Today
mainline ggml-cpu has **one** copy of every weight, one threadpool and only first-touch placement
(`--numa distribute`: static split, first-touch; `ggml-cpu.c` ~:1507-1560, :1847, :2335-2402;
`llama-mmap.cpp` ~:710-760). There is no replication and no expert-to-node placement. Cost model
(`tools/costmodel.py`, PR #2): DSV4.1 D26 profile ideal/replicate ≈ 9.3 t/s, shard ≈ 7.3, naive
interleave ≈ 5.2. Model size at D26 ≈ 298 GB weights + 203 GB Engram → full ×4 replication does
**not** fit; feasible = dense ×4, experts ×1–×2, Engram ×1 (PLAN §2.1).

## Two candidate designs — evaluate both, build one
**A. Meta backend over per-node CPU devices.** Mainline already has a tensor-parallel meta device
(`ggml/src/ggml-backend-meta.cpp`: split axes 0/1, `MIRRORED`, `PARTIAL`; `src/llama.cpp` ~:160-200
`LLAMA_SPLIT_MODE_TENSOR` creates `ggml_backend_meta_device(...)`; per-tensor split states in
`src/llama-model.cpp` ~:443-1120 `llama_meta_device_get_split_state`). Today it skips CPU devices
("skipping ... for tensor parallelism"). Idea: register **N CPU devices, one per NUMA node** (each with
its own threadpool pinned to that node's cores and a buffer type whose allocations are `mbind`-ed /
first-touched on that node), and run DSV4.1/GLM under the meta device: dense weights `MIRRORED` (=
replicated per node), large matmuls split by rows/columns (TP across sockets), partial sums reduced.
Questions to answer: how many sync points/reductions per layer does the meta device add (each costs a
cross-socket barrier ~1–1.5 µs + bytes over QPI)? Can routed experts be placed by expert id (shard)
instead of split? Does it handle `MUL_MAT_ID`, DSV4.1's CSA/mHC/Engram ops, the DSV4 KV cache?
**B. In-backend replicas.** One CPU backend, one threadpool spanning all nodes; weights carry per-node
replica pointers (`tensor->extra` / a NUMA buffer type), each thread reads `src0` from its node's replica
in mul_mat/mul_mat_id/get_rows; experts are sharded by placing each expert's rows on one node and routing
the expert's work to that node's threads. Questions: how invasive in `ggml-cpu.c`'s mul_mat/mul_mat_id
work split; how barrier counts change (none added); interaction with the repack extra-buffer type
(task 008) and with `--numa` first-touch.

## Work
1. `docs/research/numa-exec-design.md`: both designs with file:line evidence, sync/bytes per token per
   layer for DSV4.1 (use `tools/costmodel.py` and `docs/research/target-hardware.md` numbers), RAM per
   node, code-change size, risks; a decision with reasons. Use the planner interface of task 010
   (`docs/tasks/010-numa-placement-planner.md`: per-tensor replicate/shard/interleave; it runs in
   parallel — consume its plan as a simple struct/JSON and adapt when it merges).
2. Implement the chosen design as a **working prototype behind an opt-in flag** (e.g. `--numa replicate`
   or `--split-mode numa`), Linux real path + a **fake-node mode** usable on Windows/single-node Linux
   (`GGML_NUMA_FAKE_NODES=4`: N logical nodes, separate buffers/threads, no mbind) so correctness is
   testable here. Scope for this PR: dense tensors replicated per node + experts unchanged (×1, first-touch)
   is acceptable if expert sharding is too big; say what is in and what is a follow-up.
3. Off by default; default behaviour bit-identical to today.

## Oracle / proof
- Bit-exactness: with the flag on in fake-node mode (4 nodes, 1 thread per node → 4 threads; PCAlina
  limit is 2 threads per run (D29), so use 2 fake nodes × 1 thread here and 4 × 1 under QEMU on the
  Athlon), `llama-perplexity` / logits on tiny models (`.dev/models/tiny/` from task 003 if merged, else
  any < 500M GGUF) identical to the flag-off run — or, if the design changes summation order (TP partial
  sums), KLD within the task-003 noise floor; say which and why.
- `test-backend-ops -b CPU` filtered subset still passes under SDE `-snb` (single worker).
- Linux: build + run on the Athlon under `qemu-x86_64 -cpu SandyBridge` (`.dev/ssh/athlon.sh`,
  `nice -n 19`, `-j2`, `~/lavx-scratch/015/`, delete after). The Athlon has 1 real node → exercise the
  mbind path for node 0 and the fake-node path for N > 1; check `/proc/self/numa_maps` shows the binding.
- Modelled effect: TG bytes local vs remote per token and syncs per token, before vs after, from the cost
  model (no dev-hardware timing, D30).

## Done when
Design doc with a decision, prototype behind a flag, bit-exact (or KLD-bounded) in fake-node mode on
PCAlina and QEMU, follow-up list for the full M1/M2 path (expert sharding, per-node expert execution,
Engram placement).
