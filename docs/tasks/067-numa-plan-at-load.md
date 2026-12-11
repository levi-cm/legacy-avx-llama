# 067 — Run the NUMA placement planner at model load (replace env policy), with a per-node RAM budget check

M2 · branch `task/067-numa-plan-at-load` · **starts after #42 (task 040) lands** · builds on #12/#22 (`src/llama-numa-plan.{h,cpp}`,
`tools/numa-plan`, planner v2 with `expert-rows`), #18 (`--numa replicate`, design B), #29 (expert row-shard), #42 (repack × NUMA:
`CPU_NUMA_REPL_PACKED`, `ggml_cpu_layout_traits`), #26 (tune profile).

## Why
The planner (010/024) decides per tensor class (dense replicate / experts row-shard / single-copy: Engram, embeddings, output, KV)
from the topology and RAM, but the engine ignores it: placement at load comes from env policy and buffer-type order
(`GGML_NUMA_SHARD_EXPERTS`, `GGML_NUMA_REPL_EXPERTS`, …). On the 1 TB box DSV4.1 (≈ 501 GB) and GLM-5.3 q4k (≈ 420 GB) only fit with
the right mix, and nothing checks the per-node budget before 500 GB of mmap is touched. (STATUS follow-ups: "call the 010 planner at
load", "per-node RAM budget check", "explicit placement of single-copy weights + KV".)

## Work
1. At load with `--numa replicate`, build the planner input from the real model (tensor list, types incl. #42's repacked sizes via
   `ggml_cpu_layout_traits`, topology from the tune profile / sysfs) and apply its decisions through the existing buffer types (dense →
   `CPU_NUMA_REPL(_PACKED)`, experts → `CPU_NUMA_SHARD`, single-copy → interleaved or node-local as planned). Env switches stay as
   overrides and are logged.
2. Refuse (clear error, before allocation) when a node's planned bytes exceed its free RAM minus a margin; suggest the next plan
   (e.g. dense row-split) when one exists.
3. Log the plan summary (bytes per node per class) at load; `--numa-plan-dry-run` prints it and exits (for the field kit).

## Oracle / proof
- `test-numa-plan` extended: plan from a tiny model + fixture topologies (`tools/snb-tune` 4-node / 1-node fixtures) equals the
  placement the loader applies (`GGML_NUMA_TRACE=1` from #42), under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
- Logits byte-identical vs today's env-policy placement on tiny `deepseek41` / `glm-dsa` with `GGML_NUMA_FAKE_NODES=2` and `=4`.
- Dry-run output for DSV4.1 d26 and GLM-5.3 q4k shapes (from `tools/costmodel/configs`, no real model, D30) on the 4 × 256 GB target.
- One QEMU `-numa` run on the Athlon. `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via
  `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Load-time placement comes from the planner, the per-node budget is checked before allocation, plans are printable for the kit, gate green.
