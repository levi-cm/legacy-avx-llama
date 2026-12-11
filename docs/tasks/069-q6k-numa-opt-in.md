# 069 — NUMA opt-in (node replicas + expert row-shards) for the Q6_K R4 repack

M2 · branch `task/069-q6k-numa-opt-in` · builds on #42 (layout interface, plug-in steps in `docs/tasks/README.md` "Repack × NUMA"),
#49 (task 060: Q4_K / Q4_0 / IQ4 opted in — copy its pattern), #31 (task 034: Q6_K R4).

## Why
#31 (Q6_K R4) merged after 060 started, so Q6_K is the only SNB repack still ×1 under `--numa replicate`. Q4_K_M/XL GGUFs (GLM-5.3 q4k)
carry Q6_K tensors (typically `output`, some `attn_v` / `ffn_down`); without the opt-in they get the SNB kernel but no node-local copy.

## Work
Follow #42's plug-in steps 1–5 exactly as #49 did for Q4_K: `layout_traits`, `layout_name`, `repack`, `repacked_size`,
`layout_supports_op`; weights via `ggml_cpu_src_data` / `ggml_cpu_mmid_expert_data` → `numa_repl_ok()` / `numa_shard_ok()`. No layout
or byte change. Keep #31's 2-row PP path and batch invariance.

## Oracle / proof
- `tests/test-numa-repack.cpp` / `test-numa-shard.cpp` rows for Q6_K (probe, bit-identical vs Q6_K's own buffer, poison), under SDE,
  `GGML_NUMA_FAKE_NODES=2` and `=4`.
- Logits byte-identical NUMA off vs `GGML_NUMA_FAKE_NODES=2 --numa replicate` on a model with Q6_K tensors (quantize a tiny model or
  SmolLM2-135M from `.dev/models/real/` with `llama-quantize ... Q6_K`; note 576-wide rows fall back to Q8_0, so pick tensors that are
  multiples of 256), `GGML_NUMA_TRACE=1` showing Q6_K in `CPU_NUMA_REPL_PACKED` / `CPU_NUMA_SHARD`.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Q6_K gets node replicas and expert row-shards with its own kernel; logits byte-identical; gate green.
