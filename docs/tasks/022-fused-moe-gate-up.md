# 022 — Fused MoE gate+up (+SwiGLU) for repacked MXFP4 experts

Wave B/M2 · branch `task/022-fused-moe-gate-up` · PLAN §2.2 (fused MoE up/gate + SwiGLU), op-inventory §8.1 #3
· difficulty: high (Opus lane).

## Why
Per MoE layer and token the graph runs `MUL_MAT_ID(gate_exps)`, `MUL_MAT_ID(up_exps)`, `GLU/SWIGLU`
(DSV4.1: swiglu with clamp limit 10, `src/llama-graph.cpp` ~:2560-2690 `build_moe_ffn`), then
`MUL_MAT_ID(down)`. Each MUL_MAT_ID re-gathers and re-packs the same activation rows per expert, has its own
pack barrier and node barrier (op-inventory §5/§7: on the 4-socket box each barrier ≈ 1.25 µs hierarchical,
5–10 µs flat), and writes/reads a [n_ff × n_expert_used] F32 intermediate twice. The graph already supports a
merged `gate_up_exps` tensor (one MUL_MAT_ID then two views; `llama-graph.cpp` ~:2615), but the GGUFs carry
separate `gate`/`up`.

## Work
1. **Merge at load (D4)**: when a model has separate `ffn_gate_exps` and `ffn_up_exps` with identical type
   and shape, create the merged `gate_up` layout at load time in the SNB MXFP4 repack buffer (task 008's
   `GGML_REPACK_MXFP4_R4_SNB`, `ggml/src/ggml-cpu/repack.cpp`, `arch/x86/repack.cpp`): per expert, gate rows
   and up rows interleaved so one pass over the activation produces matching gate/up outputs. Keep it opt-out
   (`--no-repack` disables, plus an env to disable only the merge for A/B). Memory stays the same (no copy kept).
2. **Fused op on CPU**: either (a) make the graph use the merged path (`gate_up_exps`) when the loader
   merged the tensors, plus a CPU fusion that recognises `MUL_MAT_ID(gate_up) → views → SWIGLU(_clamp)` and
   computes SwiGLU in the matmul epilogue (no F32 intermediate round-trip, no separate GLU node/barrier); or
   (b) a fused op recognised by `ggml_cpu_try_fuse_ops`-style matching on the existing graph. Pick the design
   that keeps the graph builder change smallest and the fusion robust; explain the choice.
3. Respect the clamp variant (`ggml_swiglu_clamp`, DSV4.1 swiglu_limit 10) exactly.
4. TG (n ≤ 4 tokens per expert) is the target; PP must stay correct (fallback to unfused is fine).

## Oracle / proof
- New unit test with random MXFP4 experts: fused vs unfused (gate MUL_MAT_ID, up MUL_MAT_ID, SWIGLU/clamp)
  for n_tokens 1..4 and a PP size, n_expert_used 6/8, with and without clamp — integer parts bit-identical,
  float results within a stated ulp bound; under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
- `test-backend-ops -b CPU -o MUL_MAT_ID` + `-o GLU` filtered subsets under SDE (single worker) still pass.
- KLD on tiny `deepseek41` and `qwen3moe` MXFP4-expert models (`.dev/models/tiny/`): fused vs unfused,
  same flags (KV default q8_0), mean KLD within the noise floor; `scripts/kld.sh` if task 003 merged.
- Nodes / barriers / bytes per MoE layer before vs after (use `LLAMA_OP_DUMP`, merged #3) and the modelled
  token-time effect on the target from `docs/research/op-inventory.md` §7 numbers.
- uiCA (Athlon) for the fused inner loop if it differs from 008's kernel.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.
- Lanes 018 (src1 pack reuse) and 015 (NUMA execution) touch the same `mul_mat_id` area in parallel: keep the
  change modular, rebase before the PR.

## Done when
Merged gate_up at load + fused SwiGLU epilogue (or documented reason for the alternative design), oracles green,
node/barrier/byte table in the PR.
