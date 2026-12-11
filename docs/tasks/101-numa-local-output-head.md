# 101 — Node-local output head under `--numa replicate` (TG lever 1 of perf budget v3)

M2 · NUMA · branch `task/101-numa-local-output-head` · Sol lane (D36 medium) · from #93 (`docs/research/perf-budget-v3.md`, lever 1)

## Why
`llama_numa_load_preference` (`src/llama-numa-plan.cpp` ~147) places `output.weight` (and `token_embd.weight`) **interleaved**, so in
TG every node's threads read three quarters of their head rows over QPI. v3 models the head at 10.55 ms/token for DSV4.1 and
11.71 ms/token for GLM-5.3, against node-local DRAM floors of 5.86 and 6.51 ms. Making the head local is worth **+3.78 % DSV4.1 TG** and
**+2.01 % GLM TG** at 128K/32T. This is the largest TG lever left.

## Work
1. Make the output head's MUL_MAT read node-local memory under `--numa replicate`. Choose between two ways and justify the choice in
   the PR:
   - **(a) row-split**: each node holds and computes a contiguous range of vocab rows. This adds no RAM. Reuse the `CPU_NUMA_ROWS`
     (Engram, #57) or `CPU_NUMA_SHARD` machinery if it can run a 2-D MUL_MAT with node-owned row ranges. The work split must follow
     row ownership.
   - **(b) replicas**: use the packed replica driver (`CPU_NUMA_REPL_PACKED`). This costs 0.53 / 0.59 GB per node.

   Prefer (a) if it is byte-neutral and the threads already split by rows.
2. Load plan (#53/#62/#78): budget the chosen layout in the per-node RAM check. If it does not fit, fall back to interleave and say so
   in the plan trace. The plan stays the single source of truth.
3. Tied embeddings: when `output.weight` is absent and `token_embd.weight` serves as the head, GET_ROWS (embedding lookup) must keep
   working. Keep the lookup interleaved and handle the head use correctly, or document why the tied case keeps today's layout.
4. Works for every format the head uses: Q8_0 (DSV4.1), Q6_K (GLM), and plain F16/F32 for tiny models. Keep `GGML_NUMA_TRACE` lines
   so the gate's executed-kernel checks can see the new layout.

## Oracle / proof
- SDE: `test-numa-repack` / `test-numa-repl` / `test-numa-plan` rows for the head (Q8_0 and Q6_K), on 2 and 4 fake nodes, with a tied-embedding
  case and an over-budget fallback case.
- Logits byte-identical NUMA off vs 2/4 fake nodes on tiny `deepseek41` and `glm-dsa` (`-t 2`). The trace shows the head on the new layout.
- `tools/costmodel.py`: switch the head term to the new layout and confirm ≥ +1 % TG at 128K/32T on both presets.
- `test-spec-batch-invariance` and gate step `numa-spec-invariance` unchanged (run the script through `oracle-run.sh`).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. Under **D35**:
- build only what you need via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots) at 1–2 threads with tiny models;
- **no full `scripts/gate.sh`**: the orchestrator gates.
