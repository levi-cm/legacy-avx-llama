# M1 performance budget audit (task 064)

**Scope:** base `eaac0bb` (2026-12-11), CPU-only, D26/D30. No engine changes, no timings from PCAlina, no model downloads. All figures are conditional projections, not target benchmarks. The target has 4 x 8 physical cores at 2.9 GHz, 30 GB/s/socket, 120 GB/s aggregate, 12.5 GB/s per remote source (interleaved traffic), 4.4 GB/s one-hop activation exchange, 1.25 us hierarchical barriers. These are unchanged `target.json` / `target-hardware.md` assumptions. Decimal GB/MB. `python tools/costmodel.py --m1-budget` reproduces the tables (JSON); older v1/v2 rows remain historical/idealized shape comparisons.

## What the model now matches

| Merged lever / code anchor at eaac0bb | Model treatment |
|---|---|
| #18/#29 NUMA replica + row-shard, `ggml/src/ggml-cpu/numa-repl.cpp:267-278,529-547,621-639`; `repack.cpp:5679` | Dense x4 *storage*, split rows at execution, not 4x bandwidth; MXFP4 experts x1 row-sharded, no expert imbalance / reduce. #42 still OPEN at base (PR head 4eed197): packed replicas compose Q8 with locality, MXFP4 rows remain local. Current pre-42 alternate uses plain Q8_0 as `arch/x86/snb-q8_0.cpp:193-199` explicitly steps aside. No claim that 42 has merged. |
| #25/#33/#39 `repack.cpp:5889-6040,6128-6352,6535-6540`, base `traits.h:42` | Q4_K, Q4_0, IQ4_NL/XS R4 do not opt into NUMA, x1 ordinary repack buffer. In particular GLM Q4_K experts also execute R4 on static row intervals (`6322-6352`), not node-bound portions. #42's PR describes the same limitation; task 060 plugs in these layouts. Use 75% remote issued bytes, **one-source bandwidth cap** (not 120 GB/s). Q6_K plain, task 034 pending. |
| #8/#21/#32/#25/#33 kernel throughput, docs `kernel-mxfp4-tg.md`, `kernel-q8_0-tg.md`, `kernel-q4_K-tg.md` and STATUS #39 | Actual byte-neutral R4 rates 7.7/5.1/7.88/6.67/4.57/4.15 w/cycle (MXFP4/Q8/Q4_K/Q4_0/IQ4_NL/XS). No fictional fp32-scale layout. Plain types retain v2 static LUT costs. Grouped DSV wo_a 3D Q8 remains plain. Q4_K PP 10.65 MAC/cycle (uiCA n=512) for R4, no separate tiled unpack; at expert columns 16/64 rate is optimistic pending 065. Q8_0 PP 4.44 (R4) or 4.83 (plain tinyBLAS), #39's prefill report. |
| #5 KV Q8 default, `common/common.h:632-633`, `src/llama-kv-cache-dsv4.cpp:1274,1378-1394`, `src/llama-kv-cache-dsa.cpp:35,61` | Use Q8_0 for all runtime KV classes (34 B/32), checkpoint dtype remains for historical profiles. Single-copy KV/Engram may be first-touched on one node (055). |
| #16 indexer, `ggml/src/ggml-cpu/ops.cpp:14019-14095`, `src/models/deepseek41.cpp:726-768` | One K row feeds 32 heads; v2 counted one head's MACs. Use 5.48 MAC/cycle (747 cycles / 4096 MAC), full scores at candidate source layer 20, cap only consumers. TOP_K/score traffic at 6 cyc/element, 12 B/element as `prefill.json`; approximate. |
| #28 FA decode `ops.cpp:9461-9483,9642-9674,10430-10454`; GLM `src/llama-graph.cpp:3759` | 64 heads, group h=2 @32T, h=1 @64T => per-head fallback. FA uses 5 MAC/cycle conservative uiCA from STATUS; h=1 uses #39 old row cost. 32/64 repetitions of logical KV loads (can hit cache); bounds one DRAM read vs all reads cold. GLM masked cells still scanned (3 cycles/head/cell assumption from prefill.json); DSV layers 0/1 SWA-only. 041 modeled as one row-read and shared mask scan; not implemented. |
| #19 `ggml-cpu.c:673-689`, #23 `1600-1605,1933-1940,2347-2350`; #17 `3890-3920`, `repack.cpp:5556-5679` | Hierarchical default on multiple NUMA groups. R4 private pack scratch bypasses generic slot reuse. Estimate eligible generic fraction 15% post-42, 65% DSV pre-42 (not measured); 34.5% saving midpoint of merged #23's 28-41% observed *counts*. #17 eliminates 3 barriers/layer (2 node + 1 pack) on MXFP4; no GLM Q4 fusion. Router and mHC mix graphs remain unfused; RMSNorm+MUL is existing fusion. |
| #15/#13/#20 Q8_K pack SIMD, tiny ops, #27 batch invariance, #26 autotune, #30 multistream, #38 prefix reuse, #43 KLD | No extra claimed speed from these: no reliable time inventory for tiny ops/pack; physical cores fixed even at 64 HT; profile may choose either. Single stream / no spec / cold prompt. Spec and reuse are orthogonal workloads, not losslessly additive to baseline. |
| #34 prefill path `ops.cpp:10171-10186` default OFF after c1428aa | Old per-row path is baseline; new path only an opt-in sensitivity until 046 quality gate. `prefill_model` default corrected, both paths still emitted by existing CLI. DSV CED pruning (`src/models/deepseek41.cpp:971-995,1052-1152`) retains 21 encoder layers plus 128 tail rows over 19 decoder layers. |

## TG: sum of per-op rooflines, not maximum across entire graph

For each component, logical bytes `B = params * bpw/8` (top-k experts only); for KV, selected positions * latent width * 34/32 B plus index rows * 128 * 34/32. Grouped Wo_a and model shapes are inherited from committed HF configs. `m1_tg` splits issued bytes across 4 nodes; for unplaced tensor fraction `f=.75`, node local `B(1-f)/4`, remote `Bf/4`. Memory time `B/120e9`, remote source `Bf/(4*12.5e9)`, compute `MACs/rate/(32*2.9e9)` or `weights/(R4 rate*32*2.9e9)`. Per-op time max of three, serialized alternative max(DRAM+QPI, compute); sum ops + `barriers*1.25us` + activation exchange from v2 (`2 L / 2 hidden *4 + SwiGLU *3/4` / 4.4 GB/s). The pure-byte ideal excludes compute, barriers and QPI. Each node's actual first-touch distribution, cache misses, and barrier stragglers are unknown. The reported interleaved case assumes equal source distribution; single-source KV QPI time sensitivity is printed separately (not additive if compute overlaps). Byte table is **logical minimum traffic** even for attention; cold repetition is not a claim of DRAM misses. No HT throughput bonus.

### TG summary (post-42 projection, 060/055/041 not landed)

| Model | ctx | threads | local/remote GB/node | sync ms | token ms | t/s | pure-byte ideal t/s | ideal attained | serial t/s | all FA loads cold t/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dsv41 | 4K | 32 | 3.206 / 0.003 | 4.82 | 116.46 | 8.59 | 9.35 | 92% | 8.59 | 8.37 |
| dsv41 | 4K | 64 | 3.206 / 0.003 | 4.82 | 122.86 | 8.14 | 9.35 | 87% | 8.14 | 7.95 |
| dsv41 | 32K | 32 | 3.207 / 0.006 | 4.82 | 117.44 | 8.51 | 9.34 | 91% | 8.51 | 8.31 |
| dsv41 | 32K | 64 | 3.207 / 0.006 | 4.82 | 123.84 | 8.07 | 9.34 | 86% | 8.07 | 7.89 |
| dsv41 | 128K | 32 | 3.210 / 0.013 | 4.82 | 119.45 | 8.37 | 9.31 | 90% | 8.37 | 8.17 |
| dsv41 | 128K | 64 | 3.210 / 0.013 | 4.82 | 125.85 | 7.95 | 9.31 | 85% | 7.95 | 7.76 |
| glm53 | 4K | 32 | 1.641 / 4.158 | 6.33 | 373.41 | 2.68 | 5.17 | 52% | 1.79 | 2.53 |
| glm53 | 4K | 64 | 1.641 / 4.158 | 6.33 | 414.95 | 2.41 | 5.17 | 47% | 1.67 | 2.26 |
| glm53 | 32K | 32 | 1.650 / 4.173 | 6.33 | 383.02 | 2.61 | 5.15 | 51% | 1.76 | 2.49 |
| glm53 | 32K | 64 | 1.650 / 4.173 | 6.33 | 424.56 | 2.36 | 5.15 | 46% | 1.64 | 2.23 |
| glm53 | 128K | 32 | 1.682 / 4.226 | 6.33 | 415.97 | 2.40 | 5.08 | 47% | 1.67 | 2.39 |
| glm53 | 128K | 64 | 1.682 / 4.226 | 6.33 | 457.51 | 2.19 | 5.08 | 43% | 1.56 | 2.15 |

### TG by op (128K, 32T; ms/token; GB/node logical issued bytes)

**dsv41** - 3856 estimated barriers, 1.12 ms activation QPI, 4.02 ms KV/Engram single-source QPI sensitivity; model storage ~132.6 GB/node (balanced allocation, excluding scratch). Pre-42: 8.38 t/s.

| op | local | remote | DRAM ms | QPI ms | compute ms | charged ms | bound |
|---|---:|---:|---:|---:|---:|---:|---|
| attn | 1.3453 | 0.0000 | 44.84 | 0.00 | 11.07 | 44.84 | DRAM |
| compressor | 0.0056 | 0.0000 | 0.19 | 0.00 | 0.04 | 0.19 | DRAM |
| indexer_w | 0.0116 | 0.0000 | 0.39 | 0.00 | 0.09 | 0.39 | DRAM |
| indexer_scan | 0.0033 | 0.0100 | 0.45 | 0.80 | 3.17 | 3.17 | compute |
| shared | 0.3760 | 0.0000 | 12.53 | 0.00 | 2.99 | 12.53 | DRAM |
| experts | 1.1280 | 0.0000 | 37.60 | 0.00 | 11.89 | 37.60 | DRAM |
| gate | 0.0393 | 0.0000 | 1.31 | 0.00 | 0.11 | 1.31 | DRAM |
| mhc | 0.0393 | 0.0000 | 1.31 | 0.00 | 0.05 | 1.31 | DRAM |
| misc | 0.0002 | 0.0000 | 0.01 | 0.00 | 0.00 | 0.01 | DRAM |
| engram_wkv | 0.0836 | 0.0000 | 2.79 | 0.00 | 0.66 | 2.79 | DRAM |
| head | 0.1758 | 0.0000 | 5.86 | 0.00 | 1.40 | 5.86 | DRAM |
| attn_core | 0.0008 | 0.0025 | 0.11 | 0.20 | 3.47 | 3.47 | compute |
| engram_rows | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 | 0.00 | QPI |
| top_k | 0.0012 | 0.0000 | 0.04 | 0.00 | 0.03 | 0.04 | DRAM |

**glm53** - 5065 estimated barriers, 2.58 ms activation QPI, 28.33 ms KV/Engram single-source QPI sensitivity; model storage ~108.8 GB/node (balanced allocation, excluding scratch). Pre-42: 2.40 t/s.

| op | local | remote | DRAM ms | QPI ms | compute ms | charged ms | bound |
|---|---:|---:|---:|---:|---:|---:|---|
| attn | 0.4525 | 1.3575 | 60.34 | 108.60 | 17.60 | 108.60 | QPI |
| dense_ffn | 0.0239 | 0.0717 | 3.19 | 5.73 | 0.93 | 5.73 | QPI |
| shared | 0.0995 | 0.2986 | 13.27 | 23.89 | 3.87 | 23.89 | QPI |
| experts | 0.7963 | 2.3888 | 106.17 | 191.10 | 30.97 | 191.10 | QPI |
| gate | 0.0590 | 0.0000 | 1.97 | 0.00 | 0.16 | 1.97 | DRAM |
| indexer_w | 0.0069 | 0.0208 | 0.92 | 1.66 | 0.27 | 1.66 | QPI |
| indexer_scan | 0.0234 | 0.0702 | 3.12 | 5.62 | 22.17 | 22.17 | compute |
| misc | 0.0006 | 0.0000 | 0.02 | 0.00 | 0.00 | 0.02 | DRAM |
| head | 0.1951 | 0.0000 | 6.50 | 0.00 | 2.61 | 6.50 | DRAM |
| attn_core | 0.0061 | 0.0183 | 0.81 | 1.47 | 44.79 | 44.79 | compute |
| engram_rows | 0.0000 | 0.0000 | 0.00 | 0.00 | 0.00 | 0.00 | DRAM |
| top_k | 0.0083 | 0.0000 | 0.28 | 0.00 | 0.18 | 0.28 | DRAM |
| mask | 0.0102 | 0.0000 | 0.34 | 0.00 | 0.00 | 0.34 | DRAM |

The DSV4.1 path already reaches ~90% of logical DRAM ideal. GLM's current placement is not the ideal row-shard path: Q4_K R4 local-read bandwidth and unplaced expert traffic, plus long-context mask/score compute, are distinct bottlenecks. The 70% M2 target is conditional on 060. Stragglers cannot be derived from the graph; sensitivity of adding 0.5 us per barrier (not a measurement) is in the lever table below. In particular full 64T has the same p0 and DRAM budgets as 32T and may regress FA due to head splitting; tune chooses using real box.

## PP: cold 128K prompt, TTFT before first generated token

`m1_pp` uses `prefill_model` and `prefill.json`: dense read once per ubatch (head once per prompt); independent top-k draws give per-expert Binomial(U,k/E) columns and union `E*(1-(1-k/E)^U)`. Multiply by expert weight bytes and divide by U. MXFP4 uses #21 GEMV/GEMM8 weighted over columns; Q4_K R4 10.65 MAC/cycle (upper throughput), Q8 4.44. Per-row FA compute: for each head and visible key `(DK/64)*12.41 + (DV/32)*(16+12) +25+10` cycles, plus full mask scan `3*cells`, Q quant `0.5*DK`; selected-row bytes at least logical rows * DK *34/32 (actual cached/uncached traffic unknown). Indexer cycles = 32 heads * 128 * eligible prefix rows / 5.48 MAC/cycle, scores/masks materialized per `prefill.json`. TOP_K 6 cyc/score. QPI lower bound as TG (weight and KV), activation exchange model separate (32 hidden bytes/layer*.75 / 48 GB/s). Sync amortized over U using #39 inventory (small, conservative). CED reduces weight compute to 21/40 + 19/40*128/131072. No prefix hit, no draft. PP bytes below are **per prompt token per node**, logical issued-byte estimate (not physical DRAM counters); pp time = sum max(compute, DRAM, QPI) plus activation/QPI+sync. TTFT seconds = mean ms * 131072 / 1000 + one generation step (sub-second, omitted at minutes scale).

| model | ubatch | local / remote MB/node | ms/token | prompt t/s | TTFT minutes |
|---|---:|---:|---:|---:|---:|
| dsv41 | 512 | 79.40 / 6.09 | 21.90 | 45.67 | 47.83 |
| dsv41 | 2048 | 22.34 / 6.09 | 21.89 | 45.67 | 47.83 |
| glm53 | 512 | 78.06 / 208.87 | 127.19 | 7.86 | 277.85 |
| glm53 | 2048 | 39.90 / 94.34 | 127.31 | 7.85 | 278.11 |

| Model/op class | 512 ms/token | 2048 ms/token | bound at 512 | 512 local / remote MB/node | 2048 local / remote MB/node |
|---|---:|---:|---|---:|---:|
| dsv41 / w_q8_0 | 9.132 | 9.132 | compute | 1.953 / 0.000 | 0.489 / 0.000 |
| dsv41 / w_bf16 | 0.075 | 0.075 | compute | 0.041 / 0.000 | 0.010 / 0.000 |
| dsv41 / w_f32 | 0.037 | 0.037 | compute | 0.040 / 0.000 | 0.010 / 0.000 |
| dsv41 / experts | 4.852 | 4.770 | compute | 74.070 / 0.000 | 18.523 / 0.000 |
| dsv41 / fa | 6.373 | 6.456 | compute | 0.421 / 1.264 | 0.421 / 1.264 |
| dsv41 / mask | 0.033 | 0.033 | memory | 0.987 / 0.000 | 0.998 / 0.000 |
| dsv41 / indexer | 1.320 | 1.320 | compute | 1.393 / 4.178 | 1.393 / 4.178 |
| dsv41 / top_k | 0.016 | 0.017 | memory | 0.493 / 0.000 | 0.499 / 0.000 |
| dsv41 / sync | 0.005 | 0.001 | compute | 0.000 / 0.000 | 0.000 / 0.000 |
| dsv41 / qpi | 0.054 | 0.054 | qpi | 0.000 / 0.646 | 0.000 / 0.646 |
| glm53 / w_q4_k | 16.775 | 16.775 | compute | 1.138 / 3.415 | 0.285 / 0.854 |
| glm53 / w_bf16 | 0.214 | 0.214 | compute | 0.116 / 0.000 | 0.029 / 0.000 |
| glm53 / w_q6_k | 0.000 | 0.000 | memory | 0.001 / 0.000 | 0.001 / 0.000 |
| glm53 / experts | 22.917 | 22.917 | compute | 49.766 / 149.299 | 12.442 / 37.325 |
| glm53 / fa | 75.638 | 75.762 | compute | 6.063 / 18.188 | 6.063 / 18.188 |
| glm53 / mask | 0.171 | 0.173 | memory | 5.132 / 0.000 | 5.192 / 0.000 |
| glm53 / indexer | 11.085 | 11.085 | compute | 11.698 / 35.095 | 11.698 / 35.095 |
| glm53 / top_k | 0.138 | 0.140 | memory | 4.145 / 0.000 | 4.193 / 0.000 |
| glm53 / sync | 0.012 | 0.003 | compute | 0.000 / 0.000 | 0.000 / 0.000 |
| glm53 / qpi | 0.240 | 0.240 | qpi | 0.000 / 2.875 | 0.000 / 2.875 |

### Ranked levers (independent what-ifs, 128K, 32T, PP U=512)

Gain = baseline latency / alternative latency - 1; do not add percentages. Confidence H = mechanism/ceiling solid, M = cost constants assumed, L = target/cache/quality unknown; effort S/M/L. Rankings compare projected throughput in its own phase; TG priority under D1. No quality-changing weight recipe proposed.

| Rank / lever | DS TG gain (t/s delta) | GLM TG gain (t/s delta) | DS PP gain | GLM PP gain | confidence / effort / task |
|---|---:|---:|---:|---:|---:|---|
| 1. Q4_K NUMA opt-in | 0.00% (+0.00) **<1%** | 54.71% (+1.32) | 0.00% (+0.00) **<1%** | 0.00% (+0.00) **<1%** | H/M / 060 (top TG lever) |
| 2. FA prefill quality fix | - | - | 30.72% (+14.03) | 86.52% (+6.80) | M/L / 046 (quality gate required) |
| 3. Q8 PP GEMM to 8 MAC/cycle | - | - | 22.79% (+10.41) | 0.00% (+0.00) **<1%** | M/M / 043 (static target, not measured) |
| 4. KV range split + shared mask | 0.00% (+0.00) **<1%** | 5.18% (+0.12) | - | - | M/M / 041 (cold-cache bound below) |
| 5. Indexer twice throughput | 1.34% (+0.11) | 2.74% (+0.07) | 3.11% (+1.42) | 4.56% (+0.36) | L/L / 048 PP / new TG tiling; 2x sensitivity only |
| 6. KV placement | 0.00% (+0.00) **<1%** | 0.00% (+0.00) **<1%** | - | - | L/M / 055 (mandatory locality/correctness investigation; compute-bound overlap may hide cost) |
| 7. mHC fuse, optimistic -920 barriers | 0.97% (+0.08) **<1%** | - | - | - | M/M / 059 (DS only, near 1% cutoff) |
| 8. Router top-k fuse | 0.34% (+0.03) **<1%** | 0.16% (+0.00) **<1%** | - | - | H/M / 063 (barrier-only stop candidate) |
| 9. RMSNorm-to-pack, 1 barrier/layer | 0.04% (+0.00) **<1%** | 0.02% (+0.00) **<1%** | - | - | M/M / 066 (stop candidate) |
| 10. all barriers gone (upper limit) | 4.20% (+0.35) | 1.55% (+0.04) | - | - | H/L / new, not achievable; bounds sync-only work |

- dsv41: 060+041+055 -> 8.37 t/s (0.0%); cold-FA-memory sensitivity 041 only: 2.5% upside. +0.5 us/barrier changes TG by -1.6%.

- glm53: 060+041+055 -> 4.03 t/s (67.5%); cold-FA-memory sensitivity 041 only: 5.7% upside. +0.5 us/barrier changes TG by -0.6%.

**Stop/scope:** 051 expert prefetch remains <=0.48% per its existing optimistic analysis; no code. Q6_K head alone <1% TG as long as compute stays under 6.5 ms DRAM; PP one output row per prompt. Q8/other TG kernel arithmetic-only tuning is <1% in fully local memory-bound GEMVs, but offers headroom for fewer cores/HT/spec and 065 correctness of margins. 043 only PP, not TG. Router/mHC/RMSNorm fusions may save unmodeled tiny-op/straggler time; barrier-only ceiling is not enough to prioritize them without profile evidence. 056 is correctness/placement review, 067 loader planning/RAM safety, 029/038 field-kit validation, 037 sparse long-context quality/correctness, 062 K-shift safety: do not cancel on a speed estimate. 049 prefix reuse, #27 MTP/DSpark and #30 multi-stream can be large workload-dependent wins, not single-stream base TG/empty-prefix PP claims. Draft acceptance/overlap measured only on box. No disk streaming levers.

## Small-batch correction after task 065 (#45)

The orchestrator supplied the merged #45 `kernel-margins.md` section 1 four-column margins (unique weights/cycle relative to the DRAM ridge): MXFP4 .95, Q8_0 1.21, Q4_K .90, Q4_0 .92, IQ4_NL .64, IQ4_XS .55; one-column margins 2.7-3.9x. This checkout's main ref still precedes #45, so the values are the orchestrator's reported uiCA results, not independent new measurements. In `invariant_weight_cycles`, the ridge is `30/8/2.9/(bpw/8)` weights/cycle; four-column cycles per unique weight = `1/(ridge*margin)`; n=1 uses M1 R4 uiCA w/cycle, n=2/3 interpolate cycles, and n>4 uses repeated 4-column tiles. This is an optimistic effective rate (weights reused in cache between tiles); the exact per-type rates and expert occupancy distribution should refine it when #45 is integrated. Plain types use the older type_cycles model. No extra physical cores for HT.

`invariant_batch_roofline` charges each dense weight once, per-expert union weights once at mean columns/expert `n*k/union` and slowest-node load, `n` query dots for KV/indexer with 32 indexer heads, and KV bytes once for same-sequence verify or n times for independent streams. Time = sum per-op max(bytes/BW, cycles/(32*2.9e9)) + QPI + barrier; DSpark/MTP draft passes likewise use per-class rates, including repeated Markov GEMV and shared head. `--spec` now uses D26-note rows x1, runtime Q8 cache, and the same per-op model for n=1. `--streams` uses per-op roof even at n=1 in the stream grid (explicit historical placement reports remain unchanged). This keeps gains comparable within the batch model; it assumes all-local placement, **not** current GLM #25 x1 remote path, and has not calibrated long-context FA masking/HT, so values differ from M1 TG above. Use `--kv q8_0` with `--streams` for runtime KV. #45 also finds Q8_0 PP fails protocol 6b (0.96x tinyBLAS): task 043 owns the fix. The Q8 PP baseline remains 4.44 MAC/cycle rather than pretending it is already faster.

| All-local, Q8 KV at 128K | n=1 aggregate | n=2 aggregate / each | n=3 aggregate / each | n=4 aggregate / each |
|---|---:|---:|---:|---:|
| DSV4.1 d26 | 8.42 | 12.28 / 6.14 | 14.55 / 4.85 | 16.06 / 4.01 |
| GLM-5.3 q4k (needs 060) | 4.04 | 5.01 / 2.51 | 5.47 / 1.82 | 5.67 / 1.42 |

| spec (a=.7, expert reuse=.5, all-local 128K) | draft d | verify ms | drafter ms | t/s | speedup vs same batch model n=1 |
|---|---:|---:|---:|---:|---:|
| DSV4.1 / DSpark | 1 | 144.3 | 14.5 | 10.71 | 1.27x |
| DSV4.1 / DSpark | 2 | 169.5 | 15.6 | 11.83 | 1.41x |
| DSV4.1 / DSpark | 3 | 194.4 | 16.7 | 12.00 | 1.43x |
| GLM-5.3 / MTP | 1 | 347.6 | 10.0 | 4.75 | 1.18x |
| GLM-5.3 / MTP | 2 | 447.5 | 19.9 | 4.69 | 1.16x |
| GLM-5.3 / MTP | 3 | 555.7 | 29.7 | 4.33 | 1.07x |

**Re-rank workload-specific levers:** DSpark d=2-3 at assumed .7 acceptance is +41-43% conditional TG (L/M, #27/031, opt-in only); MTP d=1 +18% (L/M, #27/031, after 060), deeper MTP diminishing returns. For 2-3 streams, aggregate not per-user latency rises: DS +46/+73%, GLM +24/+35% (L/S, #30/036, after 060). Never claim 4 columns free; at n=4 dense R4 compute is near or below the ridge. Field kit must determine acceptance, expert overlap, per-op batching and memory reuse. These are separate workload modes, not additive to the five primary M1 engine levers above. #45 margin audit and 043 increase the priority of small-batch GEMV/GEMM margins, not batch-1 weight throughput alone.

## What only field kit 029/038 can settle

1. `numactl -H`, DIMM population/speed, memory channels, turbo and measured IMC read BW by node, hop matrix/QPI payload, autobalancing/THP; replace target memory/remote constants. If balanced source BW substantially >12.5 GB/s, 060 gain shrinks, but still removes remote reads. If below or first-touch concentrates, 060/055 move up.
2. `GGML_NUMA_TRACE=1`, `numa_maps`, per-buffer/layout and node residency, MB/repack/shard sizes and actual graph shapes (incl grouped wo_a; real GGUF profile may have mixed types). Verify all routed experts fit and map exactly per row; no big models on dev. Check node alignment, pinning, HT selection, RAM scratch on U=2048; 056/067.
3. `GGML_CPU_PROFILE=1`/task 038 + `tools/costmodel/calibrate.py`: per-op wall work/straggler/idle and weight bytes by role, QPI reads, barrier counts and histograms, pack stats with reuse on/off. If straggler per barrier dominates 1.25 us or tiny nodes substantially exceed model, elevate 059/063/066. Measure actual source bandwidth for GLM x1 buffers and before/after 060.
4. Long-context FA head grouping (GGML_FA_HC_DEBUG), LLC hit/miss and IMC/QPI counters for KV, selected positions, mask scans, indexer candidate and top-k count (4K/32K/128K, 32/64T). Cold FA ceiling vs reuse changes 041 and 055 ranking; actual per-node first-touch may make 055 essential. 037 quality and mask semantics checked on real prompts.
5. Per-op PP at U512/2048 and prompt lengths, measured active experts/tokens per expert (routing skew), actual CED pruning/rollback/encoder layers, compute rates and memory reuse; compare 046 opt-in vs old with quality gate (no presumed acceptance), 043, 048. HT and thread counts from autotune; compare cold vs prefix reuse, spec acceptance (MTP/DSpark) separately. Do not infer target throughput from tiny PCAlina timings.

## Limitations / follow-ups

- Historical costmodel `--scenarios` and v1/v2 single-token placement tables still use checkpoint KV and ideal placement/one-head index scan: kept for regression; use `--m1-budget` for current per-op forecasts. `--spec` and `--streams` now use the per-op small-batch roofs below. Next calibrate scenario/spec/streams with actual field kit profile rather than pretend they are the current engine baseline. #42 adds `dense_x1` legacy placement, independent of this mode.
- Full tensors/build flags can vary; logical bytes are not LLC/IMC/QPI counters. The TG per-class sum still omits actual activation SRAM/DRAM traffic (except v2 activation exchange), scalar graph time, nonuniform expert routing, page padding, and per-layer overlap. PP is a throughput estimate using #39's CED and binomial expert assumptions and optimistic kernel rates (065). HT model is fixed physical cores, not a calibrated HT slowdown/boost. Actual timings belong in kit report only.
- Repeated KV head blocks have physical DRAM lower and cold bounds; row split changes accumulation order, must pass 041's quality and batch-invariance gates. GLM scans full mask in present graph; sparse gather/row-list mask plus exact ordering should be evaluated with 037/041 as appropriate.
