# 075 — Independent review of MUL_MAT_ID across the SNB repack kernels and NUMA shards: edge cases + tests

Review + tests (+ small fixes) · branch `task/075-mmid-edge-review` · covers the R4 MUL_MAT_ID paths of MXFP4 (#8/#21, fused gate/up
#17), Q4_K (#25), Q4_0 / IQ4_NL / IQ4_XS (#33/#39), Q6_K (#31), the NUMA row-shard execution (`CPU_NUMA_SHARD`, #29/#42/#49,
`ggml_cpu_mmid_work_init` / `ggml_cpu_mmid_expert_data`), the duplicate-id row-map hotfix (3da0ce3), and the plain-path fallback.
Lane 069 (Q6_K NUMA opt-in) runs in parallel: review its branch too if open, don't edit its files.

## Why
Every format grew its own MUL_MAT_ID row map, chunking and shard split; each was tested by its author. The target routes DSV4.1 (256
experts top-6 + hash-routed layers) and GLM-5.3 (256 top-8) with row-sharded experts on 4 nodes. A silent mistake here (a row map one
short, an expert skipped on one node, a column written twice, an id of -1 mishandled — #41 noted the fused path zeroes rows of id -1
before the barrier) gives plausible but wrong output only on the box.

## Work
1. For each format's MUL_MAT_ID (+ fused) path and the shard split, list its assumptions and test coverage: ids -1 / out of range,
   all tokens on one expert, every expert used once, duplicate ids in one token row (n_used = n_as), n_tokens = 1 / 16 / 17 / 512,
   n_as large (256) with few used, `ne11 = 1` broadcast vs per-slot src1, expert row counts not divisible by 4 × nodes (refusal path),
   shards of unequal size, 1/2/4 fake nodes × 1/2 threads, src1 pack reuse (#23) across two MUL_MAT_IDs sharing an input, and
   batch invariance (n ≤ 16) per format under sharding.
2. Add a test for every uncovered case (`test-backend-ops` eval cases with `snb_gate=1` where cheap, or the per-format unit tests /
   `test-numa-shard`); run them.
3. Fix real bugs only if small and clearly correct (e.g. move #41's id -1 zeroing after the barrier if it is reachable); otherwise add a
   failing test and report.

## Oracle / proof
- New cases under SDE via `bash scripts/oracle-run.sh --sde -- ...` (single worker) with `GGML_NUMA_FAKE_NODES=1|2|4 --numa replicate`
  where relevant; logits byte-identical NUMA off vs on on a tiny MoE model per format if you touch execution code.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Assumption × format coverage table; every gap tested; bugs fixed or reported with a failing test; gate green.
