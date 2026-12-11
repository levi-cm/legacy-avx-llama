# 071 — Lossless speculative decoding under `--numa replicate` (every repack format), as a gate test

M1/M2 correctness · branch `task/071-numa-spec-invariance` · builds on #27 (task 031: `GGML_CPU_BATCH_INVARIANT_N`,
`test-spec-batch-invariance`), #18/#29/#42/#49 (NUMA replicas + row-shards per format), #30 (multi-stream).

## Why
#27 proved verify batches n = 2..16 are bit-identical to n = 1 decode — on one node. On the target every weight is a node replica or a
row-shard (#42, #49) and the per-node split decides which thread computes which rows. If any path (sharded MUL_MAT_ID, fused gate/up,
packed replicas, the hier barrier, src1 pack reuse) makes a row's result depend on the batch size or the node split, speculative
decoding stops being lossless on the box only. No test covers that combination today.

## Work
1. Extend `tests/test-spec-batch-invariance.cpp` (or a new `test-numa-spec-invariance`) to run its n = 1 vs n = 2..16 comparison
   with `GGML_NUMA_FAKE_NODES=2` and `=4` + `--numa replicate`, repack on, for models whose weights hit every SNB format that opts in:
   MXFP4 R4 (experts + dense), Q8_0 R4, Q4_K R4, Q4_0 / IQ4_NL / IQ4_XS R4, Q6_K R4 (quantize tiny models with `llama-quantize`
   `--tensor-type` as needed). Also with 2 streams (#30) if cheap.
2. Plus a NUMA-off vs NUMA-on logits identity check at n = 1 on the same models (it should already hold; make it a test).
3. If anything is not invariant: find the cause (file:line) and fix it if small; otherwise report it as a blocker.

## Oracle / proof
- The new test cases under SDE via `bash scripts/oracle-run.sh --sde -- ...` (1–2 threads), and one QEMU `-cpu SandyBridge -numa` run on
  the Athlon (`.dev/ssh/athlon.sh`, `nice -n 19`, `~/lavx-scratch/071/`, delete when done). Wire into `scripts/gate.sh` MODEL_TESTS with a
  runtime budget ≤ 60 s under SDE.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Spec-decoding batch invariance and NUMA-off/on identity are proven per repack format under fake NUMA in the gate.
