# 060 — NUMA opt-in (node replicas + expert row-shards) for the Q4_K / Q4_0 / IQ4_NL / IQ4_XS (/ Q6_K) R4 repacks

M2 · branch `task/060-r4-numa-opt-in` · **starts after #42 (task 040) lands** · builds on #42 (`CPU_NUMA_REPL_PACKED`, layout
interface in `traits.h`, plug-in steps in `docs/tasks/README.md` "Repack × NUMA"), #29 (`CPU_NUMA_SHARD`), #25 (Q4_K R4),
#33/#39 (Q4_0/IQ4 R4 + PP GEMM), 034 (Q6_K R4, if merged).

## Why
After #42 only MXFP4 R4 and Q8_0 R4 are NUMA-aware. Every other SNB repack stays ×1 in its own buffer under `--numa replicate`:
dense weights get the SNB kernel but no node-local copy (≈ 3 of 4 reads remote / interleaved), routed experts get no row-shard and
fall back to the plain layout without in-loop prefetch (#40 §6.2). #42's cost model: GLM-5.3 q4k with dense Q4_K ×1 on the repack
kernel is the "kernel wins" branch, **5.10 … 3.49 t/s vs 5.03** with placement → GLM-5.3 (second target model) depends on this.

## Work
Follow #42's plug-in steps 1–5 for each format, **Q4_K first** (GLM-5.3), then Q4_0/IQ4_NL/IQ4_XS (one traits template, #33), then
Q6_K if 034 has merged:
1. `layout_traits(t)` on the buffer type; `layout_name`, `repack`, `repacked_size`, `layout_supports_op` on the traits.
2. Every kernel reads the weight via `ggml_cpu_src_data(params, src0)` → `numa_repl_ok() = true`.
3. MUL_MAT_ID (incl. the PP GEMM of #39 and any fused path) splits rows with `ggml_cpu_mmid_work_init` and reads experts with
   `ggml_cpu_mmid_expert_data`; the R4 layout keeps row r at `r * nb01` → `numa_shard_ok() = true`. Keep the duplicate-id row-map
   sizing (hotfix 3da0ce3) and the #27 batch-invariance bound (n ≤ 16 on the per-column path) per part.
4. No layout or byte change (protocol 6a). No "step aside under NUMA" guards.

## Oracle / proof
- `tests/test-numa-repack.cpp` rows per format (probe + bit-identical vs the format's own buffer + poison), `test-numa-shard`
  extended, under SDE via `bash scripts/oracle-run.sh --sde -- ...`, single worker, `GGML_NUMA_FAKE_NODES=2` and `=4`.
- Logits byte-identical NUMA off vs `GGML_NUMA_FAKE_NODES=2 --numa replicate` on tiny `glm-dsa` q4_k, `qwen3moe` q4_0/iq4_nl, and
  `GGML_NUMA_TRACE=1` showing each weight's buffer type + layout. One 4-node QEMU run on the Athlon (`-cpu SandyBridge`).
- `tools/costmodel.py` GLM-5.3 q4k row before/after (D30: model only).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Every SNB R4 format gets node replicas (dense) and row-shards (experts) with its own kernel under `--numa replicate`; logits
byte-identical; gate green.
