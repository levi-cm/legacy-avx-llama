# Long-prompt prefill on SNB: where the time goes at 8K–256K, and the top lever (task 039)

Models: DeepSeek V4.1 Flash at the D26 profile (MXFP4 routed experts, Q8_0 rest) and GLM-5.3 at `q4k`,
KV cache q8_0 (the default since #5), ubatch 512, the target box (4 × E5-4650, 32 cores at 2.9 GHz,
120 GB/s). Every number is modelled: uiCA `-arch SNB` / llvm-mca `-mcpu=sandybridge` for kernels, the
roofline of `target-hardware.md` for memory, the code paths of this tree for what runs (D30: nothing is
timed on a dev machine). Generator: `python tools/costmodel.py --model {dsv41|glm53} --prefill all`
(constants and sources in `tools/costmodel/prefill.json`).

**Headline.**

* On main, the **flash-attention op is 25–32 % of DSV4.1 prefill and 44–48 % of GLM-5.3 prefill**, and
  for GLM it is the critical path at every prompt length. The cause is not the attention MACs, it is the
  per-(query row, head) CPU path that a q8_0 cache gets: 64 query heads share one latent K/V row, and
  each head walks the whole mask row, re-dots the row with a q8_0 copy of its query and dequantizes the
  V row into scratch on its own (≈ 580 SNB cycles per head and visible key instead of ≈ 140).
* This PR adds an SNB FA prefill path that processes up to 32 heads that share a K/V head together (one
  mask scan, one dequantization per visible row, KQ and PV as small fp32 GEMMs with the heads as vector
  lanes). Modelled whole-prefill gain: **DSV4.1 +24 % (8K) … +36 % (256K), GLM-5.3 +49 % … +62 %**;
  a 128K prompt goes from 47.8 → 36.6 min (DSV4.1) and 5.8 h → 3.7 h (GLM). Numerically it is closer to
  exact attention than the path it replaces (§8).
* After it, the critical path is the weight GEMMs: **Q8_0 PP** for DSV4.1 (main's Q8_0_R4 PP loop runs at
  4.44 MAC/cycle) and **Q4_K experts** for GLM (tiled AVX1 kernel, ~5 MAC/cycle with the per-call unpack).
  Those two are the next levers (+16–22 % and +43–62 %), both coupled to the repacked layouts of #32 /
  #25 (§9, follow-ups).

## 1. What runs in a long prefill (code paths in this tree)

| step | DSV4.1 (`src/models/deepseek41.cpp`) | GLM-5.3 (`src/models/glm-dsa.cpp`) |
|---|---|---|
| layers per prompt token | **21 of 40**: CED pruning (`prune_layer_id` = last KV source 20) runs layers 21–39 only for the last `n_swa` (128) tokens of the prompt (`pruning_helper`, `keep_window`) | all 78 |
| attention, 512-row ubatch | dense-masked path (`gather` needs ≤ 32 rows): K = `concat(raw window, all compressed rows)`, mask = `concat(raw mask, top-k mask)`; visible per query = window (≤ 128) + top-512 | `build_attn(dsa)`: K = whole MLA cache (576-d latent, V = first 512), mask = per-layer `top_k_mask(kq_mask, top_k)`; visible = min(2048, p+1) |
| FA kernel on a q8_0 cache (main) | `ggml_compute_forward_flash_attn_ext_f16_one_chunk`, one (query, head) at a time — `use_tiled`/`use_split_kv_path` need f32/f16 K/V (`ops.cpp`) | same |
| indexer | fused lightning indexer (#16) at the index sources ≤ 20 (2, 8, 14 at ratio 2; 20 = candidate source at ratio 1), f32 score tensor, `ggml_top_k` (partial_sort) | 21 IndexShare layers scan the whole causal prefix; `ggml_top_k` k = 2048 |
| weights | Q8_0 → Q8_0_R4 repack (#32); n > 4 columns run `snb_q8_0_gemm_q8`, one column at a time. MXFP4 experts → R4 GEMM (#21) / GEMV tails | Q4_K → tiled AVX1 microkernel (`tiled-kernel.cpp`), weight unpack per call |
| sync | ≈ 4 000 (DSV4.1) / 5 100 (GLM) barriers **per ubatch**, not per token | same |

## 2. Kernel rates used (SNB core, all-core 2.9 GHz)

uiCA 6ebeeab `-arch SNB -TPonly` on the loop bodies of gcc 14 `-O3 -march=sandybridge` output, Athlon
(`~/lavx-scratch/039`, deleted). llvm-mca 21.1.8 Block RThroughput in brackets.

| loop | cycles/iter | work/iter | rate | source |
|---|---:|---|---|---|
| **new** KQ block, `ggml_fa_pf_kq_block<2>` | 8.69 (8.0) | 16 heads × 4 keys × 1 d = 64 MAC | 7.36 MAC/cycle | this task |
| **new** PV block, `ggml_fa_pf_pv_block<2>` | 8.00 (8.0) | 2 heads × 32 dims × 1 key = 64 MAC | 8.0 MAC/cycle | this task |
| **new** q8_0 row dequant (once per unit) | 3.00 (2.8) | 8 values | 0.375 cyc/value | this task |
| **new** mask scan (once per unit) | 3.33 (2.5) | 8 keys | 0.42 cyc/key | this task |
| old q8_0 `vec_dot` AVX1 (per head) | 12.41 (11.8) | 2 blocks = 64 MAC | 5.2 MAC/cycle | `quants.c` |
| old `dequantize_row_q8_0` (per head) | 16.00 (13.8) | 1 block | 0.5 cyc/value | `ggml-quants.c` |
| old `ggml_vec_mad_f32` (per head) | 12.00 (12.0) | 32 floats | | `vec.h` |
| old mask walk (per head) | 3.00 (2.5) | 1 key | (fp16 table assumed in L1) | `ops.cpp` |
| main Q8_0 PP, `snb_q8_0_gemm_q8` | 28.86 (26.5) | 128 MAC | **4.44 MAC/cycle** | #32 |
| llamafile Q8_0 `gemm<4,2>` (pre-#32) | 53.00 (48.0) | 256 MAC | 4.83 MAC/cycle | `sgemm.cpp` |
| MXFP4 R4 GEMM 8 col / GEMV 1–4 col | | | 10.1 / 7.7–9.9 | #21, #8 docs |
| fused indexer, q8_0 K | 747 per row | 4 096 MAC | 5.48 MAC/cycle | #16 |
| Q4_K tiled AVX1 | — | — | 7.5 (static p0 count) + 1 cyc/weight unpack per call | **assumed** |

First uiCA pass found a codegen trap worth recording: with `__m256 acc[2][4]` arrays, gcc -O3 kept the
accumulators in memory and stored all 8 every iteration (16 cycles on p4 for an 8-cycle p0 loop). Named
accumulator variables fix it (both kernels are written that way).

Per (head, visible key) at DK = DV = 512: old ≈ 8 × 12.41 + 16 × (16 + 12) + 25 (scalar expf, assumed)
+ 10 (bookkeeping, assumed) ≈ **582 cycles**; new ≈ 512/7.36 + 512/8 + 2.5 (softmax, assumed) +
dequant/32 heads ≈ **142 cycles**. Per (head, *invisible* key) — the mask walk — old 3 cycles,
new 0.42/32 ≈ 0.013. With top-k masks over a 128K cache the second line matters as much as the first.

## 3. Prefill model: DSV4.1 Flash, profile `d26`, ubatch 512 (ms per prompt token)

Main (FA per-row path):

| component | 8K | 32K | 128K | 256K | bound | note @128K |
|---|---:|---:|---:|---:|---|---|
| weights q8_0 (attention, shared, Engram wkv, compressor, indexer wq_b) | 9.24 | 9.15 | 9.13 | 9.13 | compute | 3.76 GMAC/token at 4.44 MAC/cycle |
| weights bf16 + f32 (router, mHC) | 0.12 | 0.11 | 0.11 | 0.11 | compute | |
| routed experts mxfp4 (top-6 of 384) | 4.92 | 4.86 | 4.85 | 4.85 | compute | 8.0 tokens/expert, 9.91 MAC/cycle effective |
| **attention core (FA)** | **4.94** | **5.32** | **6.37** | **7.73** | compute | 64 heads, 512/512, window + top-512 |
| attention masks (build + concat) | 0.00 | 0.01 | 0.03 | 0.07 | memory | |
| indexer score pass | 0.08 | 0.33 | 1.32 | 2.64 | compute | 0.67 GMAC/token at 5.48 MAC/cycle |
| indexer top-k | 0.00 | 0.00 | 0.02 | 0.03 | memory | |
| barriers / QPI | 0.06 | 0.06 | 0.06 | 0.06 | | |
| **total** | **19.36** | **19.86** | **21.90** | **24.62** | | |
| PP tok/s | 51.7 | 50.4 | 45.7 | 40.6 | | |
| whole prompt | 2.6 min | 10.8 min | 47.8 min | 107.6 min | | |

After this PR (only the FA row changes): FA 1.18 / 1.22 / 1.23 / 1.23 ms → total **15.60 / 15.75 / 16.75 /
18.12** ms, 64.1 / 63.5 / 59.7 / 55.2 tok/s, 128K prompt **36.6 min**, 256K **79.2 min**. Critical path:
the Q8_0 weights (9.1 ms, 55 %).

Scaling: weights are constant per token (CED keeps 21 layers); the FA row grows only through the mask
walk on main (the visible set is window + 512 at any length) and is flat after this PR; the indexer is
the one term that grows linearly (0.08 → 2.6 ms, 15 % of the token at 256K after this PR).

## 4. Prefill model: GLM-5.3, profile `q4k`, ubatch 512 (ms per prompt token)

| component | 8K | 32K | 128K | 256K | bound | note @128K |
|---|---:|---:|---:|---:|---|---|
| weights q4_k (attention, dense FFN, shared, indexer) | 24.17 | 24.17 | 24.17 | 24.17 | compute | 16.6 GMAC/token at 7.5 MAC/cycle (assumed) |
| weights bf16 (router) | 0.21 | 0.21 | 0.21 | 0.21 | compute | |
| routed experts q4_k (top-8 of 256) | 47.80 | 47.80 | 47.80 | 47.80 | compute | 16 tokens/expert, 5.1 MAC/cycle incl. unpack (assumed) |
| **attention core (FA), main** | **58.05** | **66.17** | **75.64** | **86.47** | compute | 64 heads, 576/512, top-2048 |
| attention core (FA), this PR | 14.64 | 16.21 | 16.64 | 16.75 | compute | |
| attention masks | 0.01 | 0.04 | 0.17 | 0.34 | memory | 78 per-layer top-k masks |
| indexer score pass | 0.69 | 2.77 | 11.09 | 22.17 | compute | 5.6 GMAC/token at 5.48 MAC/cycle |
| indexer top-k | 0.01 | 0.03 | 0.14 | 0.28 | memory | |
| barriers / QPI | 0.25 | 0.25 | 0.25 | 0.25 | | |
| **total, main** | **131.2** | **141.5** | **159.5** | **181.7** | | critical: **FA** |
| **total, this PR** | **87.8** | **91.5** | **100.5** | **112.0** | | critical: experts |
| PP tok/s main → this PR | 7.6 → 11.4 | 7.1 → 10.9 | 6.3 → 10.0 | 5.5 → 8.9 | | |
| whole prompt main → this PR | 17.9 → 12.0 min | 77 → 50 min | 5.8 → 3.7 h | 13.2 → 8.2 h | | |

Scaling: FA on main grows with the mask walk (64 heads × cells × 3 cycles × 78 layers), after this PR it
is flat once p > 2048; the indexer grows linearly and is 20 % of the token at 256K after this PR (5.6 →
11 GMAC/token from 128K to 256K).

## 5. Expert gathering at ubatch 512 (GEMM vs GEMV regime)

Tokens per expert in one ubatch are Binomial(512, k/E) (a token draws k distinct experts):

| model | mean | experts with 1–4 / 5–7 / ≥ 8 tokens | MAC share 1–4 / 5–7 / ≥ 8 | MXFP4 effective MAC/cycle |
|---|---:|---|---|---:|
| DSV4.1, U = 512 | 8.0 | 9.8 % / 35.4 % / 54.8 % | 4.2 % / 27.2 % / 68.7 % | 9.91 |
| DSV4.1, U = 2048 | 32 | 0 / 0 / 100 % | 0 / 0 / 100 % | 10.08 |
| GLM-5.3, U = 512 | 16 | 0 / 0.9 % / 99.1 % | — | (Q4_K: unpack amortized over 16 columns) |

DSV4.1's experts are already in the GEMM regime: GEMV tails cost < 2 %. Every expert is used in every
ubatch (P(unused) = 3e-4), so the routed weights are read once per ubatch: 0.30 GB/token at U = 512 =
2.5 ms of DRAM time vs 4.9 ms of compute — compute-bound with a 2× margin (row-sharded experts read only
local rows, #29). For GLM the per-call Q4_K unpack (assumed 1 cycle/weight) amortized over 16 columns is
what makes ubatch 2048 worth +12–15 % there (§9).

## 6. NUMA, barriers, QPI

PP is compute-bound, so the NUMA design matters only through bytes that cross QPI and through barriers:

* barriers: ≈ 4 000 / 5 100 per **ubatch** (op-inventory §7) × 1.25 µs hierarchical (#19) = 5–6 ms per
  512 tokens = 0.01 ms/token. Negligible.
* QPI: with design B (#18) and row-sharded experts (#29) every matmul input is assembled from the four
  nodes' output rows: ≈ 8 hidden-size fp32 activations per layer, 3/4 remote, at ~48 GB/s aggregate
  (assumed) → 0.05 ms (DSV4.1) / 0.24 ms (GLM) per token, < 0.5 %.
* HT: the GEMM and new FA loops are p0-bound at 92–100 % (uiCA), so a second thread per core can add at
  most a few percent; the main FA path was latency-bound and would have gained more (moot after this PR).
  Not modelled; autotune (033) measures it.

## 7. Implemented lever: FA prefill on shared q8_0 K/V rows (`ggml/src/ggml-cpu/fa-prefill-snb.h`)

When it runs (`ggml_compute_forward_flash_attn_ext_pf_snb` in `ops.cpp`, else the per-row path):
≥ 17 query rows (spec-decoding verify batches ≤ 16 keep the n = 1 decode arithmetic, #27), K and V q8_0,
Q f32, ≥ 2 query heads per K/V head, f16 mask with one head plane, no ALiBi, no softcap, no `kv_rows`, no
indexed bias, not `use_ref`, AVX build. **Default OFF since the M1 check** (end-to-end it moved logits further from an
f32-KV run than the per-row path; see STATUS) — `GGML_FA_PREFILL_SNB=1` enables it;
`GGML_FA_PREFILL_SNB_DEBUG=1` prints the shapes it takes.

Debug switches for the numerics below (task 046), all off by default and all meant for `-t 1` runs:
`GGML_FA_PREFILL_SNB_Q8Q=1` puts Q on main's q8_0 grid (fp32 dot kept), `GGML_FA_PREFILL_SNB_MAIN_KQ=1`
takes the score from main's own `ggml_vec_dot_q8_0_q8_0` (bit-exact scores), `GGML_FA_PREFILL_SNB_CHECK=1`
re-runs each node the path takes on the per-row path into a scratch buffer and prints the diff plus both
paths' error against exact attention in double (§8.1), `GGML_FA_PREFILL_SNB_KVQ=1` does the same triple
check on an f16/f32-cache node (§8.2), `GGML_FA_PREFILL_SNB_SCORE_PERT=X` multiplies every score by 1+X and
`GGML_FA_PREFILL_SNB_OUT_PERT=X` multiplies every output element by a zero-mean pseudo-random 1±X
(perturbation controls only, they change the result on purpose), and `GGML_FA_PREFILL_SNB_Q8Q_NODE=n`
applies Q8Q/MAIN_KQ/OUT_PERT to the n-th FA node of the process only. With none of them set the path is
bit-identical to #34 (same PPL to the last digit).

Work unit = (query row, K/V head, block of ≤ 32 heads sharing it); 64 MLA heads → 2 units per row,
cyclic over the threads (neighbouring query rows, which have similar causal lengths, go to different
threads). Per unit:

1. Q of the unit's heads → `QT[d][h]`, pre-multiplied by the KQ scale (8-lane padded);
2. one pass over the mask row, 8 fp16 values per `pcmpeqw` against −inf; visible keys are collected in
   tiles of 32;
3. per tile: each visible q8_0 row dequantized once to fp32 (fp16 scales through the SNB converter of
   #6; V reuses the K rows when V is a view of K — GLM's MLA and DSV4.1's K = V);
4. KQ: 16 heads × 4 keys per inner step, a K element broadcast against two 8-head Q vectors;
5. online softmax per tile, vectorized over heads (one max/rescale per tile and head, not per key), the
   exp polynomial of `ggml_v_expf` (vec.h, SSE2 branch; duplicated because MSVC does not define
   `__SSE2__`);
6. PV: 2 heads × 32 output dims accumulate in registers over the tile's keys.

Sinks and the empty-row convention (`S == 0` → 0) are those of the per-row path. Work buffer:
`ggml_fa_pf_wsize(DK, DV)` floats per thread (≈ 280 KB at 576/512), added to the FA plan size.
Weights are not touched (no layout, bytes rule 6a not involved); the KV cache layout is unchanged.

## 8. Numerics

The new path does **not** round Q to q8_0 (the per-row path quantizes Q to the K type's `vec_dot_type`
before every dot), applies the scale to Q instead of the score, sums in a different order and uses the
polynomial exp. It is therefore not bit-identical to main; it is closer to exact attention:

* Kernel test (`tests/test-fa-prefill-snb.cpp`, 5 968 cases): max error vs a double reference over the
  same dequantized K/V ≤ 2e-6 × max|out| × max(1, Σ|q·k|·scale/4) (the fp32 score-rounding bound), worst
  2.2e-5 at |scores| ≈ 100. Native and under SDE `-snb`.
* Real model tensors (temporary verify mode, not committed): every FA output row of the tiny models
  compared with exact attention computed in double **with the per-row path's own indexing** (heads, mask
  row, sinks, K/V rows), 16 384 rows per model, 1 thread:

  | model | new path mean / worst rel. error | main per-row path mean / worst |
  |---|---|---|
  | glm-dsa (DK 64 / DV 32, V view of K) | 1.3e-7 / 6.3e-7 | 2.8e-3 / — |
  | llama (GQA 2) | 3.7e-7 / 1.4e-6 | 2.6e-3 / — |
  | deepseek41 (K = V, sinks) | 3.8e-7 / 1.4e-6 | 4.4e-3 / 1.4e-2 |

* KLD (`llama-perplexity`, same binary, `GGML_FA_PREFILL_SNB=0` vs default, `-c 512 -b 512 -ub 512
  --chunks 6 -t 2 --threads-batch 2 -fa on -ctk q8_0 -ctv q8_0`): glm-dsa 0.46, deepseek41 0.16, llama
  0.0031, qwen3moe 0.20 (re-measured with the committed switch; #34 reported 0.38 / 0.20 / 0.0029 / 0.16).
  These random-weight tiny models are chaotic: q8_0 vs f16 KV alone costs glm-dsa KLD 0.937, and against
  that f16 reference the two q8_0 paths score 0.937 (main) vs 0.936 (new). With the new kernel's Q rounded
  to main's q8_0 grid (a temporary emulation in #34, `GGML_FA_PREFILL_SNB_Q8Q=1` now) KLD to main drops to
  0.0070 (glm-dsa), 0.024 (deepseek41), 0.0031 (llama): the bulk of the difference is main's Q rounding,
  not a mapping error. The rest is fp32 ordering noise; §8.1 shows how much of it each model amplifies.

### 8.1 The residual KLD against main is chaos, not a DSV4.1 bug (task 046)

#34 left one number unexplained: with Q emulated onto main's grid, KLD to main fell to 0.00078 for glm-dsa
but only to 0.038 for deepseek41. The answer, measured per node and per model:

**1. No FA node of either model differs beyond fp32 ordering noise.** `GGML_FA_PREFILL_SNB_CHECK=1` runs
every node the prefill path takes, then re-runs the *same node* on the per-row path (same `wdata`, same
inputs, `-t 1`) into a scratch buffer, prints the diff and compares both paths with exact attention in
double for the worst (row, head). Tiny models, `-fa on -ctk q8_0 -ctv q8_0 -c 512`, one graph, all 4 FA
nodes of each model, `GGML_FA_PREFILL_SNB_Q8Q=1`:

| model | node shapes | pf − main | pf vs exact | main vs exact |
|---|---|---|---|---|
| deepseek41 (K = V, sinks, 2 streams) | DK 64 = DV 64, 4 heads / 1 KV head, n_kv 512 / 768 / 1024 / 2048 | max 7.7e-7 abs (3.8e-7 rel), mean 4.8e-8, **0** of 131 072 elements above 1e-6·max\|out\| | 1e-7 | 1e-2 |
| glm-dsa (V view of K, no sinks) | DK 64 / DV 32 | max 8.3e-7 (3.4e-7), mean 5.3e-8, 0 above | 1e-7 | 1e-2 |
| llama (GQA 2) | DK 64 = DV 64, 2 KV heads | max 1.2e-6 (4.8e-7), mean 5.2e-8, 0 above | 1e-7 | 1e-2 |
| qwen3moe (V a separate tensor) | DK 64 = DV 64, 2 KV heads | max 1.0e-6 (3.5e-7), mean 6.7e-8, 0 above | 1e-7 | 5e-3 |

Same for the 65 nodes the path takes in `test-backend-ops -b CPU -o FLASH_ATTN_EXT -p "type_K=q8_0"`
(GLM 576/512 with V a view of K, DSV4.1 512/512 K = V with sinks, GQA with a permuted Q, 3 streams, nb
16/17/75/513/1024, n_kv up to 8193): max abs diff ≤ 1.6e-7, mean ≤ 1.1e-8, and 433/433 tests pass. The
worst (row, head) pairs are scattered over the whole node (e.g. row 282 head 1, row 451 head 1, row 506
head 2) — no row block, no single head, no node where the error is O(1), which is what a mapping, sink,
mask or `kv_rows` error would look like. Increasing the context (`-c 1024`, n_kv 2048) or turning the
top-k mask off (`LLAMA_DSV41_SPARSE=0`) changes nothing. With the Q8Q emulation in place the two paths are
also equally far from exact attention (2.6e-3 vs 2.6e-3 in the table above), i.e. what is left is not
one path being more accurate.

**2. Bit-exact scores do not remove the residual either.** `GGML_FA_PREFILL_SNB_MAIN_KQ=1` calls main's
own `ggml_vec_dot_q8_0_q8_0` per (key, head), so the scores are bit-identical to the per-row path and only
the online-softmax/PV reordering (per tile instead of per key, polynomial vs libm exp) remains: node diff
3.5e-8 mean. Same binary, `GGML_FA_PREFILL_SNB=0` as base:

| KLD to main (mean, `-c 512 --chunks 6 -t 2`) | glm-dsa | deepseek41 | llama | qwen3moe |
|---|---|---|---|---|
| production (Q fp32) | 0.460 | 0.155 | 0.0031 | 0.198 |
| + Q8Q (Q on main's q8_0 grid) | 0.0070 | 0.024 | 0.0031 | 0.191 |
| + MAIN_KQ (scores bit-exact) | 0.012 | 0.028 | 0.0031 | 0.177 |
| control: every score × (1+1e-8) | −0 | −0 | — | — |
| control: every score × (1+1e-7) | 0.0019 | 0.021 | 0.0011 | 0.024 |
| control: every score × (1+1e-6) | 0.033 | 0.029 | 0.0014 | 0.048 |

The control rows perturb the scores by a *relative* amount of the same order as the fp32 differences the
kernel makes, i.e. they measure how much KLD a given model makes out of fp32 noise: at 1e-7 deepseek41
gives **0.021** where glm-dsa gives **0.0019**, a factor of 10. For each model the observed residual (the
+ Q8Q row) matches what its own noise control produces — 0.024 vs 0.021 (deepseek41), 0.0070 vs 0.0019
(glm-dsa), 0.0031 vs 0.0011 (llama) — so the residual is the model's amplification of fp32 noise, not a
difference in the kernel's mapping. Why glm-dsa drops 66x with Q emulated but deepseek41 only 6x is the
same effect at a different gain: deepseek41's decoder blocks (mHC/hyper-connections
with 2 Sinkhorn iterations at eps 1e-6, on top of 4 layers of a random-weight model with PPL 7.3e6) turn
a 1e-7 relative perturbation into ~10x the KLD that glm-dsa makes of it.

qwen3moe shows how saturated this metric is: its KLD to main stays at 0.18–0.20 while the per-node diff
drops by four orders of magnitude from the production path (1e-2) to bit-exact scores (3.5e-8). A metric
whose value does not move when the node-level error falls by 10⁴ cannot be used to judge a kernel; on
these models only the per-node comparison (1) and the error against exact attention mean anything.

**3. The residual is not a DSV4.1-specific bug.** No FA node differs beyond fp32 noise and both paths are
equally far from exact attention once Q is emulated. It is still not a *quality* statement: §8.2 shows what
a KLD between two cache precisions can and cannot measure, and that on a real model this path is the closer
one.

### 8.2 End-to-end vs an unquantized cache: a real model ranks the paths, random tiny models do not (046)

A run of the same build with `-ctk f32 -ctv f32` is the closest thing to a "no cache quantization"
reference we can produce (note: `build_attn_mha` casts an f32 cache to f16 before FA, and the per-row path
then rounds Q to f16, so this reference still quantizes both operands at 11 bits). KLD of the q8_0-cache
run against that reference, `-c 128 --chunks 4 -t 2 --threads-batch 2`, q8_0 tiny models / SmolLM2-135M:

| variant (q8_0 K/V cache) | deepseek41 | glm-dsa | qwen3moe | **SmolLM2-135M** (PPL 20) |
|---|---|---|---|---|
| per-row path (main, Q q8_0) | 0.2305 | 1.0541 | 0.2442 | 0.00326 |
| **this path (Q f32)** | 0.3605 | 1.0722 | 0.3727 | **0.00305** |
| Q8Q emulation (Q q8_0, fp32 dot) | 0.2078 | 1.0541 | 0.2497 | 0.00315 |
| MAIN_KQ (scores bit-exact = main) | 0.2173 | 1.0537 | 0.2369 | 0.00312 |
| this path + *random* ±5e-4 on the output of FA node 0 only | 0.2083 | 1.0651 | 0.3178 | 0.00316 |

On the real model the ranking matches the node-level measurement: this path is closer to the unquantized
cache than the per-row path in KLD (0.00305 vs 0.00326), TVD (0.02701 vs 0.02786) and top-1 agreement
(96.1 % vs 94.3 %). On the random-weight tiny models the same test says the opposite — and the last row
shows why that means nothing there: **a zero-mean pseudo-random ±5e-4 perturbation of this path's output at
the first FA node alone — pure noise, ~10x smaller than main's Q-rounding error — already "beats" main on
deepseek41 (0.2083 vs 0.2305) and moves qwen3moe half way (0.3178 vs 0.2442).** The metric rewards injected
noise, so it cannot be used to rank the two paths.

Two more measurements show the same thing directly on deepseek41 (`GGML_FA_PREFILL_SNB_Q8Q_NODE=n` applies
Q8Q to one node, OUT_PERT to one node's output):

| perturbation | KLD vs the f16-cache reference | TVD |
|---|---|---|
| none (this path, Q f32) | 0.3605 | 0.1272 |
| Q on main's grid at FA node 0 only (1 of 16 node executions) | 0.2056 | 0.0948 |
| Q on main's grid at node 1 only / 2 only / 3 only | 0.329 / 0.306 / 0.323 | 0.111 / 0.117 / 0.120 |
| Q on main's grid at every node (= Q8Q) | 0.2078 | 0.0895 |
| random ±5e-4 output noise, node 0 only | 0.2083 | 0.1039 |
| random ±5e-3 output noise, node 0 only | 0.1991 | 0.0977 |
| random ±1e-2 output noise, node 0 only | 0.1699 | 0.0944 |

* Perturbing *one* of 16 FA node executions reproduces the whole effect, and rounding at nodes 1/2/3 only
  does much less: the metric is not additive in the number of perturbed nodes, it is a bistable function of
  the first layer's perturbation, i.e. which trajectory a chaotic model takes.
* *More* noise is "better" (0.2083 → 0.1991 → 0.1699 as the random perturbation grows 5e-4 → 5e-3 → 1e-2).
  No accuracy claim survives that.
* A pure fp32 reordering (MAIN_KQ, 3.5e-8 mean node diff) also lands at 0.2173, i.e. inside the same band
  as main's 1e-2 Q-rounding error: on these models the metric's resolution at the 1e-7 level equals its
  resolution at the 1e-2 level.

**Consequences.** (1) Nothing to fix in the path: judged per node (§8.1) and on the only non-chaotic model
we have, it is the more accurate of the two. (2) "KLD of a q8_0-cache run against an f16/f32-cache run" is
not an acceptance test on random-weight tiny models — it can be satisfied by adding noise; use
`GGML_FA_PREFILL_SNB_CHECK=1`, a real model, or `scripts/kld.sh` against the per-row path on a real model
instead. (3) If bit-compatibility with the per-row path is preferred over accuracy, `Q8Q` is the switch to
build in (it reproduces main's Q rounding; per-node difference then drops from 3.8e-3 to 3.8e-7 relative),
at a few percent of the kernel, and it also lands at or below main in the table above on all four models.

## 9. Levers, ranked (modelled whole-prefill gain; on top of this PR unless noted)

| # | lever | DSV4.1 8K / 128K / 256K | GLM-5.3 8K / 128K / 256K | cost | owner |
|---|---|---|---|---|---|
| 1 | **FA prefill on shared q8_0 rows** (vs main) | **+24 / +31 / +36 %** | **+49 / +59 / +62 %** | medium, kernel + dispatch, lossless (closer to exact) | **this PR** |
| 2 | Q4_K PP GEMM on a load-time U4S/R4 layout (12.7 MAC/cycle mca → 11 realised, no per-call unpack) | — | **+62 / +50 / +43 %** | high: GEMM kernel + layout; must be byte-neutral (6a) and live on #25's Q4_K R4 layout | unowned; follows #25 |
| 3 | Q8_0 PP GEMM at the q8×q8 ceiling (7.1 MAC/cycle: decode once, several columns, scales converted once per row group) | **+22 / +20 / +18 %** | — | medium: GEMM on #32's Q8_0_R4 layout, same numerics | unowned; follows #32 |
| 4 | ubatch 512 → 2048 | +0.6 / +0.5 / +0.5 % | +15 / +13 / +12 % | trivial (default), compute buffers ×4 (masks [n_kv, n_ub]: 1 GB at 256K) | config; after #2 it shrinks |
| 5 | MXFP4 GEMM v2 (per-256 act. scales + int16 w-scales, +27 % on experts) | +8 / +7 / +6 % | — | high + **+5.9 % TG bytes** → blocked by rule 6a; not worth it | rejected |
| 6 | indexer prefill as a GEMM (K row decoded once for all query rows, ~7.5 MAC/cycle) | +0.1 / +2.3 / +4.3 % | +0.2 / +3.1 / +5.6 % | medium | unowned (#16 follow-up) |
| 7 | top-k by radix select | 0 | 0 | | not worth it |
| 8 | prefix KV reuse across requests (`--cache-ram`, slot save/restore) | saves the whole prefix | saves the whole prefix | low (exists in the server) | verified, #049 → `prefix-cache.md` |
| 9 | HT for PP | ≤ few % (p0-bound loops) | ≤ few % | autotune | 033 |

Prefix reuse: the DSV4 cache supports appending to a cached prefix and a short rollback (`seq_rm` with
`p0 > pos_max`, or within `rs_max`), and the server has a RAM prompt cache (`--cache-ram`, off by
default for decision models); arbitrary truncation inside the compressed history returns false and makes
the server re-prefill. For an agent re-sending a growing conversation that is exactly the case that
works, and it saves the entire prefix (minutes to hours at these PP rates).

**Verified** (#049, `docs/research/prefix-cache.md`): on tiny `deepseek41` and `glm-dsa` the in-place
append reproduces a from-scratch prefill of the same prompt byte for byte (saved slot states, 0 of
204 752 / 167 572 bytes differ), and checkpoints, `--cache-ram` and slot files reuse the prefix too —
only the suffix is evaluated (`timings.cache_n` = shared prefix). After generation the newest checkpoint
takes over, so at most `n_batch + 4` tokens are re-prefilled: for a chat turn appending ~500 tokens to
128K that is 516 instead of 131 072 tokens, i.e. the modelled 36.6 min (DSV4.1) / 3.7 h (GLM-5.3)
prefill drops to seconds. `--cache-reuse` (K-shift) had to be disabled for the MLA/DSA caches: the
shifted rows came out wrong (see that note).

## 10. Assumptions and what is not verified

* Kernel rates are uiCA/llvm-mca with L1-resident data; the FA working set (32-key fp32 K tile 74 KB at
  576-d, QT 74 KB) lives in L2, so the KQ loop streams QT from L2 (2 × 32 B per 8.7 cycles, well inside
  L2 bandwidth) — not measured. The fp16 table of the old mask walk is 256 KB — the 3 cycles/key of main are
  optimistic, so the gain is if anything under-stated.
* Assumed (marked in `prefill.json`): Q4_K tiled rate and unpack cost, scalar expf (25) and bookkeeping
  (10) cycles per key on main, softmax (2.5) per head and key on the new path, top-k 6 cycles/element,
  QPI 48 GB/s aggregate, f32/bf16 GEMM 6 MAC/cycle.
* Prefill from an empty cache; the decoder replay of DSV4.1's last 128 tokens and the head are amortized
  (one output row per prompt).
* Not modelled: the Engram row gathers (48 random 256-B rows per token, ≈ 12 KB), RoPE/norm/mHC element
  ops (< 1 % at these sizes), compute-buffer allocation, L3 sharing between threads.
* GLM with an f16/bf16 KV cache takes the existing tiled path instead (per head, f16 table
  conversions); not this PR.
