# Speculative decoding on the SNB build: lossless verification, cost per op, modelled gain (task 031)

DSpark (DeepSeek-V4.1 drafter, arch `dflash`), MTP (GLM-5.3 NextN layer) and the n-gram self-drafters run on the
CPU/SNB build through the mainline `common/speculative.cpp` + `llama-server` paths. This note covers the three things
the task asked for: (1) lossless, (2) the verification batch stays on the small-n paths, (3) what it buys on the
target, by the cost model only (D30: no timings from dev hosts).

## 1. Lossless = batch invariance

Greedy speculation is token-identical to plain decoding only if the target gives every token **bit for bit** the
same logits inside a verification batch of n = 1 + n_draft tokens as in an n = 1 decode. On `main` it did not:

- `llamafile_sgemm` (tinyBLAS, `GGML_USE_LLAMAFILE=ON`) takes every Q8_0 / Q4_0 / F32 matmul with n ≥ 2, and the
  tiled K-quant matmul (`tiled.cpp`) every K-quant matmul with n ≥ 8. Both order the dot-product reduction
  differently from the per-column `vec_dot` path that n = 1 uses (the AVX1 `ggml_vec_dot_q8_0_q8_0`, for example,
  sums two blocks per step into one ymm accumulator), so the last bits differ.
- `test-spec-batch-invariance --trace` on the tiny DSV4.1 model named the first differing node:
  `MUL_MAT(blk.0.attn_q_a.weight:q8_0, attn_norm-0:f32[256x2])`, max |diff| 2.4e-7, growing to 2.9e-6 in the logits.
- End to end (`scripts/spec-lossless.sh`, llama-server, 256 greedy tokens): DSpark n_max 3 and the self-draft check
  diverged from the no-spec output at token 16. On the tiny llama, n-gram drafts of up to 48 tokens (default
  `size_m`) diverged at token 167 for the same reason (49-token verification batch → tinyBLAS).

Fix (two lines of policy, no kernel change):

- `ggml-cpu`: `GGML_CPU_BATCH_INVARIANT_N = 16` (`ggml-cpu-impl.h`). A matmul whose src1 has ≤ 16 columns never
  takes tinyBLAS or the tiled path (also `MUL_MAT_ID` with ≤ 16 tokens). Prompt batches above 16 are unchanged.
  `GGML_CPU_TILED_MM_FORCE=1` still forces the tiled path for its tests.
- `common/speculative`: drafts are capped at `COMMON_SPECULATIVE_N_DRAFT_LOSSLESS_MAX = 15` tokens, so a
  single-sequence verification batch is ≤ 16. DSpark (n_max ≤ 5) and MTP are not affected; n-gram drafts
  (`size_m` up to 48, `ngram-mod` up to 64) are truncated.

What the per-column paths guarantee: each (row, column) dot product is computed the same way for any n: `vec_dot`
per element; the MXFP4 R4 SNB kernel (#8) per column (shown empirically: identical on the MXFP4-expert models, where
tokens share experts and the kernel runs 1..4-column calls); the fused gate/up/GLU (#17) is bit-identical to unfused. FA, the fused lightning indexer, norms, RoPE, softmax and the
AVX1 tiny ops are per-row. `test-spec-batch-invariance` checks this end to end (below). The fusions that
`--trace` disables (the eval callback splits the graph) are covered by the untraced runs.

Limits (documented, not fixed here):

- **Total** batch ≤ 16 tokens. With `-np` streams, one server batch carries all slots' verification tokens:
  `n_parallel × (1 + n_draft) ≤ 16` (3 streams × (1 + 4) = 15 is fine, 3 × (1 + 5) = 18 is not). Task 036
  (1–3 streams) relies on the same invariance for "concurrent = sequential".
- Kernels in flight (Q8_0 #020, Q4_K #025, Q6_K #034, IQ4 #035) must keep the per-column arithmetic independent
  of the number of columns per call; `test-spec-batch-invariance` is in `gate.sh` for that reason.
- Sampling with temperature > 0 is lossless in distribution through the usual speculative-sampling acceptance
  rule; that is the mainline code and was not re-verified here (the task is greedy).

### Proof runs (PCAlina, 2 threads, tiny random-weight models, `-ctk q8_0 -ctv q8_0`)

`test-spec-batch-invariance` (decode a 24–40 token stream one token at a time, then again in verification batches
of n = 2..n_max with partial-acceptance rollback `seq_rm`; every logit row must be bitwise equal):

| model | options | n | result |
|---|---|---|---|
| tiny-deepseek41 mxfp4-moe, q4_k; tiny-glm-dsa mxfp4-moe, q4_k, f32; tiny-llama q8_0; tiny-qwen3moe q4_k | FA auto | 2–6 | all IDENTICAL |
| tiny-deepseek41 mxfp4-moe, tiny-glm-dsa q4_k, tiny-llama q8_0 | FA on, 40 steps | 2–16 | IDENTICAL; n = 17 DIFFERENT (max \|diff\| 2.9e-6 / 0.25 / 0.16, the last with 7 argmax flips) |
| tiny-deepseek41 mxfp4-moe, tiny-llama q8_0 | FA off, f16 KV | 2–6 | IDENTICAL |
| tiny-glm-dsa + MTP block | `--nextn` (MTP target graph) | 2–5 | IDENTICAL |
| tiny-deepseek41 mxfp4-moe | `--layer-inp 1,2,3` (DSpark target graph) | 2–6 | IDENTICAL |
| tiny-llama with every attn/FFN weight MXFP4 (`llama-quantize --tensor-type ...=mxfp4`), after rebasing on #21 (MXFP4 PP GEMM for > 4 columns) | FA auto, 40 steps | 2–16 | IDENTICAL (n ≥ 5 runs the #21 GEMM + GEMV tail: bit-identical per column to the GEMV); n = 17 DIFFERENT |
| tiny-deepseek41 / glm-dsa / qwen3moe mxfp4-moe, after #21 | FA auto, 40 steps | 2–16 | IDENTICAL |
| tiny-deepseek41 mxfp4-moe, before the fix | – | 2–5 | DIFFERENT, all rows (first node: Q8_0 MUL_MAT) |

`scripts/spec-lossless.sh` (llama-server, `/completion`, temperature 0, 256 tokens, `return_tokens`, ids
compared), native and under **SDE `-snb`**:

| target | case | native | SDE -snb | drafts accepted |
|---|---|---|---|---|
| tiny-deepseek41 mxfp4-moe | DSpark n_max 3 | IDENTICAL | IDENTICAL | 2/753 |
| | DSpark n_max 5 (n = 6) | IDENTICAL | IDENTICAL | 1/1255 |
| | ngram-simple (n 2, m 4) | IDENTICAL | IDENTICAL | 0/4 |
| | ngram-map-k (n 1, m 4) | IDENTICAL | IDENTICAL | 1/40 |
| | self-draft (draft-simple, same model, n_max 4) | IDENTICAL | IDENTICAL | 158/251 = 63 % |
| tiny-glm-dsa + MTP block | MTP n_max 1 / 2 / 4 | IDENTICAL | IDENTICAL | 0/254, 0/507, 0/1010 |
| | ngram-map-k (n 1, m 4) | IDENTICAL | IDENTICAL | 0/88 |
| | self-draft n_max 4 | – | IDENTICAL | 161/373 = 43 % |
| tiny-llama q8_0 | ngram-map-k / ngram-simple (n 1, m 48), 15-token cap | IDENTICAL (MISMATCH at 167 without the cap) | – | 10/264, 26/464 |
| | ngram-mod defaults | IDENTICAL | – | no drafts |
| | self-draft n_max 5 | IDENTICAL | – | 208/232 = 90 % |

Random-weight drafters accept almost nothing, so DSpark/MTP prove that the drafter plumbing runs and rejects
correctly on CPU. The accepted-prefix paths (partial acceptance, rollback, verification rows ≥ 1) are exercised by
the self-draft cases (a draft model = the target, 43–90 % accepted; < 100 % because the draft context runs its own
f16 KV) and, at the logit level, by `test-spec-batch-invariance`. Tiny models: `scripts/tiny-models/gen_spec_tiny.py`
(GLM: `tiny-glm-dsa-f32` + one NextN block, 42.6 MB; DSpark: 3 DSV4.1 stages, top-2 of 8 experts, Markov rank 16,
block 5, target layers 1,2,3, 23.5 MB).

## 2. The verification batch on the SNB paths

Per op, per verify step of n tokens. The table is from the code and the cost model (`python tools/costmodel.py
--spec-grid`, "Per-op" section). DRAM cycles per 32 weights = the per-core share of 30 GB/s/socket at 2.9 GHz.
Compute = `compute.json` cycles/32 w per column, or the uiCA per-call numbers of the MXFP4 R4 kernel
(kernel-mxfp4-tg.md §4).

#### Per-op cost(n)/cost(1) on one SNB core (time per weight, memory vs compute)

`--scales lut` (today):

| op | type | DRAM cyc/32 w | n=1 | n=2 | n=3 | n=4 | n=5 | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| dense GEMV (attn, shared expert, head, indexer wq_b) - vec_dot | q8_0 | 26.3 | 1.00 | 1.00 | 1.00 | 1.08 | 1.35 | weights once from DRAM (16x16 tiles), n x vec_dot compute |
| routed experts, 1 column per expert (typical) | mxfp4 | 13.1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | tokens rarely share an expert: bytes scale with the expert union, see the MoE row |
| MXFP4 R4 GEMV, all n columns on one weight (shared expert as MXFP4, worst case) | mxfp4 | 13.1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.30 | n <= 4: one call; n = 5: 4 + 1 columns, 2nd pass from L2 |
| dense GEMV - vec_dot | q4_k | 13.9 | 1.00 | 1.00 | 1.23 | 1.65 | 2.06 | GLM q4k; compute-bound from n = 3 until task 025 |
| LM head GEMV - vec_dot | q6_k | 20.3 | 1.00 | 1.00 | 1.20 | 1.61 | 2.01 | GLM q4k head |
| router / gate GEMV - vec_dot | bf16 | 49.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| mHC hc_*_fn GEMV - vec_dot | f32 | 99.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | DSV4.1 |

`--scales fp32` (after the D4 repack):

| op | type | DRAM cyc/32 w | n=1 | n=2 | n=3 | n=4 | n=5 | note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| dense GEMV (attn, shared expert, head, indexer wq_b) - vec_dot | q8_0 | 26.3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | weights once from DRAM (16x16 tiles), n x vec_dot compute |
| routed experts, 1 column per expert (typical) | mxfp4 | 13.1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | tokens rarely share an expert: bytes scale with the expert union, see the MoE row |
| MXFP4 R4 GEMV, all n columns on one weight (shared expert as MXFP4, worst case) | mxfp4 | 13.1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.30 | n <= 4: one call; n = 5: 4 + 1 columns, 2nd pass from L2 |
| dense GEMV - vec_dot | q4_k | 13.9 | 1.00 | 1.00 | 1.00 | 1.01 | 1.26 | GLM q4k; compute-bound from n = 3 until task 025 |
| LM head GEMV - vec_dot | q6_k | 20.3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.23 | GLM q4k head |
| router / gate GEMV - vec_dot | bf16 | 49.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |  |
| mHC hc_*_fn GEMV - vec_dot | f32 | 99.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | DSV4.1 |

Routed-expert bytes of the slowest node per MoE layer, E[max node load](n) / E[max](1) (experts x2, least-loaded; union of the n tokens' top-k):

| model | experts, top-k | expert reuse | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dsv41 | 384, 6 | 0 | 1.00 | 1.74 | 2.45 | 3.11 | 3.86 | 4.44 |
| dsv41 | 384, 6 | 0.5 | 1.00 | 1.44 | 1.73 | 2.05 | 2.44 | 2.78 |
| glm53 | 256, 8 | 0 | 1.00 | 1.73 | 2.43 | 3.11 | 3.81 | 4.47 |
| glm53 | 256, 8 | 0.5 | 1.00 | 1.37 | 1.72 | 2.05 | 2.38 | 2.71 |
| dsv41 DSpark stage | 128, 3 | 0 | 1.00 | 1.98 | 2.93 | 3.86 | 4.77 | 5.66 |
| dsv41 DSpark stage | 128, 3 | 0.5 | 1.00 | 1.49 | 1.97 | 2.43 | 2.89 | 3.33 |

Not weight-bound, per verify step: FA decode and the fused lightning indexer read each KV / index-K slice once and loop the n queries over it (compute x n, bytes x 1); barriers x 1 (one graph); activation exchange, element-wise ops, Engram rows x n.

Findings:

- **No GEMM tiles, no per-sequence splits.** Since the fix every matmul of a ≤ 16-token batch is a GEMV-class
  path or a kernel that is bit-identical to one: MXFP4 R4 (1 GEMV call for n ≤ 4; above, row tiles of 64 KB stay in
  L2 while #21's column-pair GEMM plus a 1-column GEMV tail pass over them, so n = 5 reads DRAM once; the table's
  1.30× at n = 5 is the 4 + 1 GEMV split of #8, an upper bound since #21's GEMM is ~7 % cheaper per
  column than the 4-column GEMV), Q8_0/K-quant `vec_dot` in 16×16 row/column tiles (weights once from DRAM, decode
  repeated per column). The fused MoE gate/up/GLU (#17) runs for any n.
- **Q8_0 (DSV4.1 dense, head) stays memory-bound through n = 5.** With fp16 scales (today) it is 1.08× at n = 4
  and 1.35× at n = 5. After the D4 repack (#020) it is 1.00 throughout.
- **GLM `q4k` is compute-bound from n = 3** on the current Q4_K / Q6_K `vec_dot` (2.06× / 2.01× at n = 5). That
  makes the Q4_K (#025) / Q6_K (#034) TG kernels a prerequisite for MTP with n_max > 1 on GLM. With them: ≤ 1.26×
  at n = 5.
- **The real n-scaling is the expert union**, not any kernel. Every verify token routes to its own top-k, so the
  slowest node reads E[max](union) experts per layer: 3.1× the batch-1 expert bytes at n = 4 for DSV4.1 and GLM
  with independent routing, 2.05× if tokens reuse half their experts. Neither drafting nor kernels change that. It
  is why the gain below is far from "verification is free".
- FA decode and the fused lightning indexer loop the n queries over the same per-thread KV / index-K slice, which
  stays in L3: bytes × 1, compute × n. Barriers are once per step (same graph), so speculation also amortizes the
  5.0 / 6.4 ms of hierarchical barriers per token.

## 3. Modelled gain (target config: dense ×4, experts ×2 least-loaded, hier barrier, fp32 scales)

`tokens/step = 1 + a + … + a^d`, with `a` = per-position acceptance. t/s = tokens/step ÷ (verify(1 + d) + draft).
The drafter costs: DSpark = 3 DSV4 stages over d + 1 positions with top-3/128 MXFP4 experts, the shared Q8_0 LM head
(0.70 GB, once per pass), the Markov head and the fc injection, replicated ×4 (8 GB/node). MTP = d sequential NextN
passes (MoE layer + `eh_proj` + Q6_K head, 0.78 GB per pass). Expert reuse 0 is independent routing, i.e. the upper
bound of the verify cost. 0.5 is a sensitivity row; nobody has measured these models' token-to-token expert locality.

Published acceptance inputs, cited and not measured (D29/D30): DSV4.1 DSpark: Unsloth reports a 1.3–1.5× decode
speed-up with `--spec-draft-n-max 3` (GPU, acceptance not given). GLM-5.2 MTP: ik_llama.cpp reports **98.3 %**
acceptance with `n_max = 4, p_min = 0.5`, and ~1.5× measured by sokann on CPU+GPU (models.md §2.2, §2.7).

#### dsv41 `d26` + dspark, ctx 131,072, expert reuse 0: batch-1 7.80 t/s (12.85 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.5: t/s (x) | a=0.7: t/s (x) | a=0.85: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 11.9 | 168.4 | 15.2 | 8.17 (1.05x) | 9.26 (1.19x) | 10.08 (1.29x) | 0.43 |
| 2 | 3 | 17.7 | 206.9 | 16.9 | 7.82 (1.00x) | 9.78 (1.25x) | 11.49 (1.47x) | 0.50 |
| 3 | 4 | 23.4 | 243.1 | 18.7 | 7.16 (0.92x) | 9.68 (1.24x) | 12.17 (1.56x) | 0.56 |
| 4 | 5 | 29.1 | 283.7 | 20.4 | 6.37 (0.82x) | 9.12 (1.17x) | 12.19 (1.56x) | 0.62 |
| 5 | 6 | 34.6 | 315.6 | 22.1 | 5.83 (0.75x) | 8.71 (1.12x) | 12.29 (1.58x) | 0.65 |

#### dsv41 `d26` + dspark, ctx 131,072, expert reuse 0.5: batch-1 7.80 t/s (12.85 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.5: t/s (x) | a=0.7: t/s (x) | a=0.85: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 9.0 | 152.9 | 14.5 | 8.96 (1.15x) | 10.16 (1.30x) | 11.05 (1.42x) | 0.31 |
| 2 | 3 | 11.9 | 169.5 | 15.6 | 9.45 (1.21x) | 11.83 (1.52x) | 13.90 (1.78x) | 0.33 |
| 3 | 4 | 14.7 | 187.7 | 16.7 | 9.17 (1.18x) | 12.39 (1.59x) | 15.59 (2.00x) | 0.39 |
| 4 | 5 | 17.5 | 209.5 | 17.8 | 8.52 (1.09x) | 12.20 (1.56x) | 16.32 (2.09x) | 0.45 |
| 5 | 6 | 20.3 | 228.6 | 18.8 | 7.96 (1.02x) | 11.89 (1.52x) | 16.78 (2.15x) | 0.49 |

#### glm53 `q4k` + mtp, ctx 131,072, expert reuse 0: batch-1 4.16 t/s (23.53 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.5: t/s (x) | a=0.7: t/s (x) | a=0.85: t/s (x) | a=0.98: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 15.8 | 346.7 | 10.7 | 4.20 (1.01x) | 4.75 (1.14x) | 5.17 (1.24x) | 5.53 (1.33x) | 0.49 |
| 2 | 3 | 23.3 | 447.8 | 21.0 | 3.73 (0.90x) | 4.66 (1.12x) | 5.47 (1.32x) | 6.25 (1.50x) | 0.60 |
| 3 | 4 | 30.5 | 547.5 | 31.1 | 3.24 (0.78x) | 4.37 (1.05x) | 5.49 (1.32x) | 6.68 (1.60x) | 0.67 |
| 4 | 5 | 37.6 | 649.6 | 41.2 | 2.80 (0.67x) | 4.01 (0.96x) | 5.35 (1.29x) | 6.91 (1.66x) | 0.72 |

#### glm53 `q4k` + mtp, ctx 131,072, expert reuse 0.5: batch-1 4.16 t/s (23.53 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.5: t/s (x) | a=0.7: t/s (x) | a=0.85: t/s (x) | a=0.98: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 11.9 | 295.3 | 10.3 | 4.91 (1.18x) | 5.56 (1.34x) | 6.05 (1.45x) | 6.47 (1.55x) | 0.27 |
| 2 | 3 | 15.6 | 347.9 | 20.4 | 4.75 (1.14x) | 5.94 (1.43x) | 6.97 (1.67x) | 7.96 (1.91x) | 0.38 |
| 3 | 4 | 19.3 | 398.1 | 30.5 | 4.37 (1.05x) | 5.90 (1.42x) | 7.42 (1.78x) | 9.03 (2.17x) | 0.47 |
| 4 | 5 | 22.8 | 447.8 | 40.6 | 3.97 (0.95x) | 5.67 (1.36x) | 7.57 (1.82x) | 9.79 (2.35x) | 0.53 |

#### dsv41 `d26` + ngram, ctx 8,192, expert reuse 0: batch-1 7.81 t/s (12.83 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.3: t/s (x) | a=0.5: t/s (x) | a=0.7: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 17.7 | 206.8 | 0.0 | 6.72 (0.86x) | 8.46 (1.08x) | 10.59 (1.36x) | 0.43 |
| 4 | 5 | 29.1 | 283.6 | 0.0 | 5.02 (0.64x) | 6.83 (0.88x) | 9.78 (1.25x) | 0.58 |
| 8 | 9 | 50.7 | 420.7 | 0.0 | 3.40 (0.44x) | 4.74 (0.61x) | 7.60 (0.97x) | 0.71 |

#### dsv41 `d26` + ngram, ctx 8,192, expert reuse 0.5: batch-1 7.81 t/s (12.83 GB/token)

| d | n | experts/layer | verify ms | draft ms | a=0.3: t/s (x) | a=0.5: t/s (x) | a=0.7: t/s (x) | break-even a |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 11.9 | 169.4 | 0.0 | 8.21 (1.05x) | 10.33 (1.32x) | 12.93 (1.66x) | 0.26 |
| 4 | 5 | 17.5 | 209.4 | 0.0 | 6.81 (0.87x) | 9.25 (1.19x) | 13.24 (1.70x) | 0.39 |
| 8 | 9 | 28.4 | 283.6 | 0.0 | 5.04 (0.65x) | 7.04 (0.90x) | 11.28 (1.44x) | 0.55 |

Reading:

- **DSV4.1 + DSpark:** worth it from a ≈ 0.43 (d = 1) / 0.50 (d = 2) / 0.56 (d = 3). At a = 0.7: 1.19–1.25× (best
  d = 2–3). At a = 0.85: 1.47–1.58× (d = 2–5). Expert reuse 0.5 lifts this to 1.52–1.59× / 1.78–2.15×. Long drafts
  lose badly at a = 0.5 (d = 5: 0.75×).
- **GLM-5.3 + MTP (`q4k`):** worth it from a ≈ 0.49 (d = 1) / 0.60 (d = 2). At the published 0.98: 1.33×
  (d = 1) → 1.66× (d = 4). At a = 0.7 only d = 1–2 gain (1.12–1.14×), and d = 4 already loses (0.96×). This table
  assumes the fp32-scale (repacked) compute model; with today's Q4_K / Q6_K `vec_dot` the n ≥ 3 steps are
  compute-bound (§2), so d ≥ 2 waits for #025 / #034.
- **n-gram:** free drafter, but the same verify cost. With reuse 0 it pays from a ≈ 0.43 (d = 2) and loses at
  d = 8 unless a > 0.71. Only for repetitive output (code edits, quoting the prompt).
- Context (8K vs 128K) barely moves any of this (KV is < 3 % of the bytes per token on both models).

## 4. Proposed defaults (not applied in this PR)

| model | flags | why |
|---|---|---|
| DSV4.1 + DSpark | `--spec-type draft-dspark -md <DSpark.gguf> --spec-draft-n-max 3 --spec-draft-p-min 0.5` (start value; calibrate on the box) | n_max 3 is within 1–2 % of the best d at a = 0.7 and a = 0.85. `p_min` > 0 turns on the confidence-head cutoff (the "adaptive" of PLAN §2.6): a block's tail is not verified where the drafter is unsure, which avoids the a ≤ 0.5 losses of long drafts. Replicate the 8 GB drafter on every node. |
| GLM-5.3 + MTP | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5` now; `n_max 4` once #025/#034 are merged and the field kit measures a ≥ 0.9 | d = 2 never loses at a ≥ 0.6 and gains 1.12–1.50× from 0.7 to 0.98. d = 4 is best only at the published 98 % and is compute-bound on today's K-quant `vec_dot`. |
| n-gram | off by default; `--spec-type ngram-map-k --spec-ngram-map-k-size-m 4` as an opt-in for code/edit workloads | short drafts only. Long drafts are capped at 15 for losslessness anyway. |
| all | keep `-ctk q8_0 -ctv q8_0`, FA auto; `-np` × (1 + n_max) ≤ 16 | the batch-invariance limit (§1) |

Field-kit items that decide the final values: real acceptance per position for DSpark and MTP on the target's
prompts, and the token-to-token expert reuse of DSV4.1 / GLM-5.3 (it moves the speed-up by up to 1.4×, see the
reuse rows).
