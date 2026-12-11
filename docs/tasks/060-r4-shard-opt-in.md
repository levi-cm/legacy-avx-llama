# 060 — Row-shard opt-in for the Q4_K / IQ4_NL / IQ4_XS / Q4_0 / Q8_0 (/ Q6_K) R4 repacks

M2 · branch `task/060-r4-shard-opt-in` · **starts after 040 lands** (040 makes repack and NUMA compose; this extends it to every
format) · builds on #29 (`CPU_NUMA_SHARD`, row-split hook, MXFP4 R4 `numa_shard_ok`), #25 (Q4_K R4), #33/#39 (Q4_0/IQ4 R4),
#32 (Q8_0 R4), 034 (Q6_K R4, if merged).

## Why
Only the MXFP4 R4 traits return `numa_shard_ok() == true` (`ggml/src/ggml-cpu/repack.cpp`, `traits.h:42`). On the target, routed
experts are row-sharded by node (D26-note, #29). Sharded experts of any other format fall back to the plain layout and
`ggml_compute_forward_mul_mat_id`: no SNB kernel and no in-loop prefetch, so each 4 KiB page of a ~216 KiB slice restarts cold
(#40, `docs/research/expert-prefetch-model.md` §6.2). GLM-5.3 q4k (the second model) runs every routed expert this way.

## Work
1. For each R4 traits class: implement what #29 needed for MXFP4 R4 (repack per node part, row ranges in multiples of the 4-row
   interleave, compute on the local rows only) and return `numa_shard_ok() = true`. Reuse 040's code paths; no per-format copies of
   the shard logic.
2. MUL_MAT_ID duplicate-id row map sizing (hotfix 3da0ce3 pattern) and the #27 batch-invariance bound must hold per part.
3. Bytes rule (protocol 6a): no layout change; the per-node part is the same bytes as its rows.

## Oracle / proof
- `GGML_NUMA_FAKE_NODES=2` and `=4` with `--numa replicate`: `test-numa-shard` extended to every format (incl. odd row counts that are
  not multiples of 4 × nodes → refusal path), `test-backend-ops -b CPU --repack` MUL_MAT_ID groups, under SDE via
  `scripts/oracle-run.sh --sde`, single worker.
- KLD bitexact (sharded vs unsharded, same build) on tiny `glm-dsa` (Q4_K) and `qwen3moe` with IQ4/Q4_0/Q8_0 experts.
- Linux: one fake-NUMA run on the Athlon (QEMU `-cpu SandyBridge -numa`) per format.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh`, 1–2 threads (D29).

## Done when
Every SNB R4 format can serve row-sharded experts with its own kernel; oracles green; the planner (010/024) lists the formats.
