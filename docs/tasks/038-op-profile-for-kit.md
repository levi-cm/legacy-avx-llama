# 038 — Opt-in per-op profile (time + achieved GB/s) captured by the field kit

Wave B / M5 prep · branch `task/038-op-profile-for-kit` · D12, D19, D25 (one shot on the real box), D30 (all our perf
numbers are modelled — the first real report must be maximally informative).

## Why
Nobody here can run on the target. When the server owner runs `kit/run.sh` (D25: probably once), the report must let us
recalibrate the cost model and see where a token's time really goes: per op type, per weight type, per NUMA mode. Today the
kit's bench stage would only give `llama-bench` tok/s.

## Work
1. **Profiler** in ggml-cpu, off by default, near-zero cost when off (one predictable branch per node): `GGML_CPU_PROFILE=1`
   (or a cplan flag) records per graph node: op, src0 type, src0/src1/dst bytes, wall time of the node on thread 0 plus the
   max over threads (barrier wait vs work: record per-thread compute end time relative to node start, or at least min/max),
   for the decode graph. Aggregate per (op, src0 type) and per layer role (from tensor names: attn / shared / experts / head /
   indexer / engram) over N decode tokens; achieved GB/s per MUL_MAT/MUL_MAT_ID from src0 bytes actually read (for MUL_MAT_ID:
   only the active experts' rows), barrier/idle share per node class. Works with the engine's own threadpool
   (`GGML_OPENMP=OFF`), the hierarchical barrier and `--numa replicate`.
2. **Output**: a JSON + a small markdown table, written by a `llama-bench`/`llama-cli` option or env
   (`LLAMA_PROFILE_OUT=path`); include the build config (repack types active, numa mode, barrier mode, threads/node, HT).
3. **Kit**: the bench stage runs a short decode benchmark (tiny model always; the real model if `--model` given) with the
   profiler for each of {`--numa distribute`, `--numa replicate`} × {barrier flat, hier} at the tuned thread count, and puts the
   tables into `report/` + a summary in `REPORT.md` (redaction rules unchanged). Lanes 029 and 033 are editing the kit in parallel:
   keep kit edits small and rebase.
4. **Cost model hook**: a small script `tools/costmodel/calibrate.py` that reads a profile JSON and prints measured vs modelled
   per-op bytes/time and the effective BW per node — so the first real report goes straight into the model (M5).

## Oracle / proof
- Profiler off: logits byte-identical to main and no measurable change in the gate's tests; profiler on: identical logits too.
- Profile of a tiny `deepseek41`/`glm-dsa` decode on PCAlina (2 threads; numbers are only a format check, D30) and under SDE once;
  JSON schema documented; calibrate.py run on it.
- `bash scripts/gate.sh` PASS; `kit/tests/run-tests.sh` green. Builds via `scripts/snb-build.sh` (lock); runs via
  `scripts/oracle-run.sh` (lock), ≤ 2 threads; tiny models only.

## Done when
Opt-in profiler + output format + kit integration + calibrate script, all proofs in the PR.
