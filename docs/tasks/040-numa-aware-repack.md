# 040 — NUMA-aware repacked layouts: SNB kernels and node-local weights together

M2 · branch `task/040-numa-aware-repack` · builds on #18 (`--numa replicate`, `CPU_NUMA_REPL`), #29 (`CPU_NUMA_SHARD`, the
row-split hook), #8/#21 (MXFP4 R4 repack), #32 (Q8_0 R4, `CPU_SNB_Q8_0`) and the coming Q4_K / Q6_K / IQ4 repacks (025b, 034,
035) · difficulty: very high (Opus lane).

## Problem
Every SNB kernel lives in an extra buffer type that is registered **before** the NUMA buffer types (static list vs. runtime
append in `ggml-cpu.cpp` / `numa-repl.cpp`). The loader gives a weight to the first buffer type whose `supports_op` accepts it,
so on the target (`--numa replicate`) you get **either** the repacked SNB kernel **or** node-local placement:
- #32 (Q8_0) had to add a guard that steps aside under `--numa replicate`, so dense Q8_0 weights (≈ 45 % of DSV4.1 d26 bytes:
  attention + shared expert + head) run the plain path with the fp16 LUT on the target.
- #29 solved it for MXFP4 *experts* by routing repacked experts through `CPU_NUMA_SHARD` + a row-split hook; dense repacked
  weights and the other formats are not covered.

## Goal
On the target, every weight gets **both** its SNB repacked kernel **and** node-local placement, with one generic mechanism:
- dense weights: replicated per node (#18 semantics) **or** row-sharded by node (×1 RAM, same per-node bytes when each node's
  threads compute their own rows — evaluate; pick by RAM and by whether all matmul splits are static per node),
- routed experts: row-sharded (#29),
- for every repack format: MXFP4 R4, Q8_0 R4, and the hook ready for Q4_K / Q6_K / IQ4 types (025b/034/035 land later).

## Work
1. Design note `docs/research/numa-repack-design.md`: how a weight's *layout* (repack traits) and its *placement* (per-node copies
   or node row ranges) compose: e.g. NUMA buffer types that wrap a repack traits object (repack in `set_tensor` per node copy /
   per node row range), or repack buffers that accept a placement policy; how compute finds the traits and the node-local data
   (`ggml_cpu_src_data`, #29's row-split hook); `view_src`/offset handling (lesson from #32); memory/`mbind` granularity (#29's
   per-node contiguous ranges).
2. Implement it for MXFP4 R4 (dense + experts) and Q8_0 R4 (dense, `GET_ROWS` for tied embeddings), remove #32's guard, keep
   `GGML_NUMA_SHARD_EXPERTS=0` / `GGML_NUMA_REPL_EXPERTS=1` / `--no-repack` escape hatches; non-NUMA runs unchanged.
3. Document in `docs/tasks/README.md` (protocol) how a new repack format plugs in (so 025b/034/035 can adopt it in a follow-up).

## Oracle / proof
- Logits byte-identical: NUMA off vs `--numa replicate` with fake nodes (`GGML_NUMA_FAKE_NODES=2` on PCAlina, 4 under QEMU on the
  Athlon) for tiny models with Q8_0 dense + MXFP4 experts (`.dev/models/tiny/*-mxfp4-moe.gguf` are Q8_0 + MXFP4), MXFP4-dense, and
  pure Q8_0; with repack on and off.
- Placement proof: log/introspection shows every Q8_0/MXFP4 weight in a NUMA-aware buffer **and** using the SNB kernel (e.g.
  `GGML_KERNEL_PATH` from #30 if merged, or a counter), and a poison test (zero one node's copy/range → only that node's rows change),
  like #18/#29's tests.
- `test-backend-ops -b CPU --repack` subsets, `tbo.sh --sde-subset`, `bash scripts/gate.sh` PASS; Athlon native `numa_maps` binding.
- Cost model: DSV4.1 d26 / GLM q4k TG with SNB kernels + NUMA placement vs today's "either/or".
- Builds via `scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`); runs via `scripts/oracle-run.sh` (lock); ≤ 2 threads on PCAlina;
  tiny models only; bytes rule 6a.

## Done when
SNB repacked kernels and NUMA placement compose for MXFP4 + Q8_0 (dense and experts), #32's guard removed, generic hook documented,
all proofs in the PR.
