# 051 — Prefetch each node's expert row-shards right after top-k (owner idea)

M2 · branch `task/051-expert-prefetch` · Opus lane · PLAN §2.1 (owner input 2026-12-11).

## Why
With experts row-sharded by node (#29), every node knows, as soon as the router's top-k is done, exactly which rows of which experts its
threads will read next. On DDR3 with ~90–190 ns latency the first lines of each expert slice start cold; the gap between the top-k node and
the expert MUL_MAT_ID (gather of activations, barrier) can hide that latency.

## Work
1. Model first (cost model + target latencies, `docs/research/target-hardware.md`): how much of a MoE layer's expert read time is the cold
   start per expert slice (6 experts × 3 matrices × row slice per node) vs streaming; what a prefetch window of the barrier gap buys. If the
   model says < 1 % TG, write it up and stop.
2. If worth it: after the top-k node (or at the start of the MUL_MAT_ID op before the pack barrier), each thread issues software prefetches
   for the first N cache lines of its own row ranges of each selected expert (gate/up and down), N tunable (`GGML_EXPERT_PREFETCH_LINES`,
   picked by `llama-snb-tune` later). No numeric change.
3. Bit-identical logits, gate PASS, uiCA/model numbers in the PR. Builds via `scripts/snb-build.sh`; runs via `scripts/oracle-run.sh`;
   ≤ 2 threads; tiny models; fake nodes on PCAlina (2×1) and QEMU on the Athlon (4×1..4).
