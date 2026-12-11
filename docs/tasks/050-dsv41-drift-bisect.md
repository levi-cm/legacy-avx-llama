# 050 — Bisect the DSV4.1 numerics drift (M1 quality check)

Investigation + fix · branch `task/050-dsv41-drift` · Opus lane · blocks the M1 report.

## Facts (orchestrator, M1 check on main ca05ff7+)
SNB build vs SSE2 reference build (`SNB_BUILD_PROFILE=ref`), `llama-perplexity` ctx 128, 4 chunks, -t 2, `scripts/tiny-models/kld-text.txt`,
q8_0 tiny models, **with #34's FA prefill OFF** (`GGML_FA_PREFILL_SNB=0`, now the default): deepseek41 mean KLD **0.075** (task 003's floor
for this model/quant at base c399d10: 0.0048), glm-dsa 0.0054 (floor 0.0014), qwen3moe 0.021 (floor 0.087). So something DSV4-specific
drifted ~15×. Candidates merged since c399d10 touching the DSV4 graph: #13/#20 tiny ops (HC_PRE/POST/COMB claimed bit-exact; RMS_NORM /
NORM / SUM_ROWS reduction order), #16 fused indexer, #17 fused MoE, #23 src1 pack reuse, #28 FA decode, #18/#29 NUMA paths, #8/#21/#32
repacks.

## Work
1. Bisect with the env switches first (`GGML_CPU_DISABLE_SNB_VEC=1`, `GGML_CPU_DISABLE_FUSION=1`, `GGML_CPU_DISABLE_MOE_FUSION=1`,
   `GGML_INDEXER_REF=1`, `GGML_SRC1_PACK_REUSE=0`, `--no-repack`), then by commit (build older mains in your worktree via the lock) if needed,
   then per-node dumps (`LLAMA_OP_DUMP`, `GGML_SCHED` eval callback) to the first divergent node.
2. Decide: bug (fix it, regression test) or legitimate reduction-order change amplified by this chaotic random model (show the per-node
   error is at fp32 rounding level and argue with numbers; e.g. compare both builds against a float64/f32-KV reference).
3. Re-run the M1 KLD table (all 5 tiny archs × q8_0/mxfp4-moe/q4_k, SNB vs ref build) after the fix; put it in the PR.

## Oracle / proof
`scripts/kld.sh` numbers, unit/regression tests under SDE (`bash scripts/oracle-run.sh --sde -- ...`), `bash scripts/gate.sh` PASS for any fix.
Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), ≤ 2 threads; tiny models only.
