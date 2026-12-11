# Performance budget v3

Baseline is main at `bf0808f`. The start-of-lane 40-commit log and GitHub agree that #86 (Q4_K GEMV spills), #90 (GLM sparse prefill lists) and #92 (GLM MTP DSA) are open. Their changes receive no credit in the baseline. #82 already lets `--target` use a native field-kit calibration. This report uses the checked-in Sandy Bridge target; no calibration file or development-host timings enter the numbers.

Reproduce with `python tools/costmodel.py --m1-budget` and `python tools/costmodel.py --selftest`. The snapshot uses 32 physical cores at 2.9 GHz, 120 GB/s aggregate DRAM, 12.5 GB/s per interleaved remote source, 4.4 GB/s for the TG activation hop and 1.25 µs per hierarchical barrier. Context K means 1024 tokens. GB and MB are decimal. TG is batch 1, Q8 KV, with the steady-state U512 FA grid from task 092. PP is cold prompt with Q8 KV at U512 and U2048. The kit defaults to U2048 for GLM and U512 for DSV4.1. The main tables assume sufficient memory for dense and KV replicas under `--numa replicate`, one sequence, and the default kernel dispatch. [#82](https://github.com/levi-cm/legacy-avx-llama/pull/82) · [kit defaults](../../kit/lib/serving.sh)

## Main changes and inputs

| Merge / source | Model treatment |
|---|---|
| #73 · `src/models/deepseek41.cpp:178,940–943`, `ggml/src/ggml-cpu/arch/x86/snb-q8_0.cpp:72,86,305–354` | `wo_a` has eight aligned slices of 4096 × 1024. It uses byte-neutral R4 at the same rates as 2-D R4 (128 weights / 25 cycles in TG, 512 MAC / 75.75 cycles in PP). TG packs the slices together. PP packs one slice at a time; the sync proxy adds seven barrier pairs per active layer. PP rates exclude the pack itself. |
| #75 · `ggml/src/ggml-cpu/ops.cpp:9741,9833–9855`, `ggml/src/ggml-cpu/fa-q8_0-hc.h:209–218` | GCC uiCA gives 29.50 (H4) and 49.50 (H8) cycles per key × 32 V values across the heads for a full four-key group. Charge incomplete groups at the old one-key proxy (35.20/64.00). Model groups within each KV chunk. Rescale-driven early flushes, scalar setup and cache misses can erode the gain. KQ, Q pack and the #66 merge model are unchanged. |
| #69 · `ggml/src/ggml-cpu/arch/x86/snb-q8_0.cpp:339–351` | Q8_0 PP 6.759 MAC/c GCC uiCA. A single output-head row still takes GEMV. |
| #58 · `ggml/src/ggml-cpu/repack.cpp:5893–5925,6431,6505` | Q4_K PP 8192 MAC / 717 cycles = 11.425 MAC/c GCC uiCA, no weight expansion. Integrate the binomial expert occupancy: up to 16 columns uses GEMV; above that, charge even columns at the eight-column rate and an odd final column at GEMV. Even partial GEMM tiles use the full-tile rate as a proxy. |
| #54/#74 · `ggml/src/ggml-cpu/repack.cpp:6585–6596`, `ggml/src/ggml-cpu/arch/x86/repack.cpp:6964,6975` | Q6_K is eligible for NUMA replication/sharding. Use GCC full-block 1024/357.75 w/c for GEMV and 4096/824.25 MAC/c for PP GEMM. The q4k GLM profile only uses Q6_K for its single-row head, and the load policy below applies. |
| #55 · `ggml/src/ggml-cpu/ops.cpp:14970,15153` | 4096 MAC / 642.33 cycles (6.38 MAC/c) for the Q8 TG indexer including row conversion and reduction. PP stays at 7.0. |
| #62 · `src/llama-numa-plan.cpp:136–149`, `src/llama-model-loader.cpp:1232–1268`, `ggml/src/ggml-cpu/numa-repl.cpp:1412,1546`, `src/llama-kv-cache.cpp:224–225`, `src/llama-kv-cache-dsv4.cpp:983` | KV replicas charge full per-node cache capacity with local reads. Token embeddings and the output head are single-copy interleaved for both profiles. Engram table is row-sharded; retain the conservative remote row-result exchange proxy. Transient gathered KV, cache placement and copy/write overhead remain approximations. |

Loop provenance and comparator tables are in [kernel margins §5](kernel-margins.md), [#58](https://github.com/levi-cm/legacy-avx-llama/pull/58), [#69](https://github.com/levi-cm/legacy-avx-llama/pull/69), [#73](https://github.com/levi-cm/legacy-avx-llama/pull/73) and [#75](https://github.com/levi-cm/legacy-avx-llama/pull/75). These are static L1-resident GCC loop estimates where available. MSVC is an ISA oracle build; its PP rates are compiler-dependent. No new extraction was needed to apply the published static estimates to these unchanged loops.

TG charges each operator the largest of DRAM, QPI source and compute time, then adds activation and sync. FA charges the busiest physical core and accounts for merge separately. The cold FA sensitivity also charges repeated head-block reads and partial traffic against DRAM. PP sums per-op rooflines with CED pruning, expert occupancy and one output head row per prompt. Local and remote columns are issued-byte estimates. TTFT is prompt time only. RAM is the modelled resident weight/cache subtotal for one sequence, with runtime scratch, compressor state, OS overhead and allocation padding outside the estimate. Verify actual placement and fit with a field-kit plan.

## Token generation

| Model | Context | Local / remote GB/node/token | Sync ms | Token ms | t/s | Byte-only ideal t/s | Cold FA t/s | Resident GB/node |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSV4.1 d26 | 4K | 3.077 / 0.132 | 4.12 | 126.16 | 7.93 | 9.35 | 7.92 | 131.00 |
| DSV4.1 d26 | 32K | 3.082 / 0.132 | 4.12 | 127.01 | 7.87 | 9.34 | 7.87 | 131.05 |
| DSV4.1 d26 | 128K | 3.091 / 0.132 | 4.12 | 128.74 | 7.77 | 9.31 | 7.76 | 131.22 |
| GLM-5.3 q4k | 4K | 5.653 / 0.146 | 6.53 | 233.38 | 4.28 | 5.17 | 4.27 | 112.36 |
| GLM-5.3 q4k | 32K | 5.677 / 0.146 | 6.53 | 240.44 | 4.16 | 5.15 | 4.08 | 113.81 |
| GLM-5.3 q4k | 128K | 5.761 / 0.146 | 6.53 | 264.64 | 3.78 | 5.08 | 3.52 | 118.79 |

### TG per operator, ms/token

#### DSV4.1 d26

| Operator | 4K | 32K | 128K | Local / remote GB/node at 128K | DRAM / QPI / compute ms at 128K | Bound |
|---|---:|---:|---:|---:|---:|---|
| attn | 44.843 | 44.843 | 44.843 | 1.3453 / 0.0000 | 44.843 / 0.000 / 10.659 | DRAM |
| compressor | 0.186 | 0.186 | 0.186 | 0.0056 / 0.0000 | 0.186 / 0.000 / 0.044 | DRAM |
| indexer_w | 0.388 | 0.388 | 0.388 | 0.0116 / 0.0000 | 0.388 / 0.000 / 0.092 | DRAM |
| indexer_scan | 0.184 | 1.021 | 2.722 | 0.0134 / 0.0000 | 0.446 / 0.000 / 2.722 | compute |
| shared | 12.534 | 12.534 | 12.534 | 0.3760 / 0.0000 | 12.534 / 0.000 / 2.979 | DRAM |
| experts | 37.601 | 37.601 | 37.601 | 1.1280 / 0.0000 | 37.601 / 0.000 / 11.916 | DRAM |
| gate | 1.311 | 1.311 | 1.311 | 0.0393 / 0.0000 | 1.311 / 0.000 / 0.106 | DRAM |
| mhc | 1.311 | 1.311 | 1.311 | 0.0393 / 0.0000 | 1.311 / 0.000 / 0.053 | DRAM |
| misc | 0.008 | 0.008 | 0.008 | 0.0002 / 0.0000 | 0.008 / 0.000 / 0.001 | DRAM |
| engram_wkv | 2.785 | 2.785 | 2.785 | 0.0836 / 0.0000 | 2.785 / 0.000 / 0.662 | DRAM |
| head | 10.549 | 10.549 | 10.549 | 0.0440 / 0.1319 | 5.861 / 10.549 / 1.393 | QPI |
| attn_core | 9.192 | 9.192 | 9.192 | 0.0033 / 0.0000 | 0.111 / 0.000 / 9.192 | compute |
| fa_merge | 0.024 | 0.024 | 0.024 | 0.0000 / 0.0000 | 0.000 / 0.000 / 0.024 | compute |
| engram_rows | 0.001 | 0.001 | 0.001 | 0.0000 / 0.0000 | 0.001 / 0.001 / 0.000 | QPI |
| top_k | 0.003 | 0.015 | 0.039 | 0.0012 / 0.0000 | 0.039 / 0.000 / 0.025 | DRAM |
| barriers | 4.120 | 4.120 | 4.120 | — | — | sync |
| activation exchange | 1.122 | 1.122 | 1.122 | — | — | QPI |

#### GLM-5.3 q4k

| Operator | 4K | 32K | 128K | Local / remote GB/node at 128K | DRAM / QPI / compute ms at 128K | Bound |
|---|---:|---:|---:|---:|---:|---|
| attn | 60.335 | 60.335 | 60.335 | 1.8101 / 0.0000 | 60.335 / 0.000 / 17.744 | DRAM |
| dense_ffn | 3.185 | 3.185 | 3.185 | 0.0956 / 0.0000 | 3.185 / 0.000 / 0.937 | DRAM |
| shared | 13.271 | 13.271 | 13.271 | 0.3981 / 0.0000 | 13.271 / 0.000 / 3.903 | DRAM |
| experts | 106.168 | 106.168 | 106.168 | 3.1850 / 0.0000 | 106.168 / 0.000 / 31.223 | DRAM |
| gate | 1.966 | 1.966 | 1.966 | 0.0590 / 0.0000 | 1.966 / 0.000 / 0.159 | DRAM |
| indexer_w | 0.923 | 0.923 | 0.923 | 0.0277 / 0.0000 | 0.923 / 0.000 / 0.271 | DRAM |
| indexer_scan | 0.595 | 4.763 | 19.052 | 0.0936 / 0.0000 | 3.120 / 0.000 / 19.052 | compute |
| misc | 0.020 | 0.020 | 0.020 | 0.0006 / 0.0000 | 0.020 / 0.000 / 0.002 | DRAM |
| head | 11.709 | 11.709 | 11.709 | 0.0488 / 0.1464 | 6.505 / 11.709 / 3.582 | QPI |
| attn_core | 25.986 | 28.203 | 35.805 | 0.0244 / 0.0000 | 0.815 / 0.000 / 35.805 | compute |
| fa_merge | 0.098 | 0.637 | 2.486 | 0.0000 / 0.0000 | 0.000 / 0.000 / 2.486 | compute |
| engram_rows | 0.000 | 0.000 | 0.000 | 0.0000 / 0.0000 | 0.000 / 0.000 / 0.000 | DRAM |
| top_k | 0.009 | 0.069 | 0.275 | 0.0083 / 0.0000 | 0.275 / 0.000 / 0.178 | DRAM |
| mask | 0.011 | 0.085 | 0.341 | 0.0102 / 0.0000 | 0.341 / 0.000 / 0.000 | DRAM |
| barriers | 6.526 | 6.526 | 6.526 | — | — | sync |
| activation exchange | 2.580 | 2.580 | 2.580 | — | — | QPI |

## Cold prompt processing

| Model | Context | Ubatch | Local / remote MB/node/token | ms/token | t/s | TTFT min |
|---|---:|---:|---:|---:|---:|---:|
| DSV4.1 d26 | 4K | 512 | 79.99 / 0.70 | 12.49 | 80.09 | 0.85 |
| DSV4.1 d26 | 4K | 2048 | 21.38 / 0.70 | 12.40 | 80.65 | 0.85 |
| DSV4.1 d26 | 32K | 512 | 79.75 / 0.65 | 12.53 | 79.78 | 6.85 |
| DSV4.1 d26 | 32K | 2048 | 22.54 / 0.65 | 12.45 | 80.32 | 6.80 |
| DSV4.1 d26 | 128K | 512 | 84.84 / 0.65 | 13.33 | 75.01 | 29.12 |
| DSV4.1 d26 | 128K | 2048 | 27.79 / 0.65 | 13.25 | 75.49 | 28.94 |
| GLM-5.3 q4k | 4K | 512 | 223.87 / 2.91 | 53.32 | 18.75 | 3.64 |
| GLM-5.3 q4k | 4K | 2048 | 71.18 / 2.91 | 50.38 | 19.85 | 3.44 |
| GLM-5.3 q4k | 32K | 512 | 241.46 / 2.88 | 58.94 | 16.97 | 32.19 |
| GLM-5.3 q4k | 32K | 2048 | 88.77 / 2.88 | 56.00 | 17.86 | 30.58 |
| GLM-5.3 q4k | 128K | 512 | 284.06 / 2.88 | 66.11 | 15.13 | 144.42 |
| GLM-5.3 q4k | 128K | 2048 | 131.36 / 2.88 | 63.16 | 15.83 | 137.98 |

### PP per operator, ms/prompt token

#### DSV4.1 d26

| Operator | 4K U512 | 4K U2048 | 32K U512 | 32K U2048 | 128K U512 | 128K U2048 | Local / remote MB/node at 128K U512 | Bound at 128K U512 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w_q8_0 | 6.148 | 6.148 | 6.013 | 6.013 | 5.999 | 5.999 | 1.952 / 0.000 | compute |
| w_bf16 | 0.077 | 0.077 | 0.075 | 0.075 | 0.075 | 0.075 | 0.041 / 0.000 | compute |
| w_f32 | 0.038 | 0.038 | 0.037 | 0.037 | 0.037 | 0.037 | 0.040 / 0.000 | compute |
| head | 0.003 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.001 | QPI |
| experts | 4.984 | 4.901 | 4.864 | 4.783 | 4.852 | 4.770 | 74.070 / 0.000 | compute |
| fa | 1.142 | 1.142 | 1.215 | 1.216 | 1.227 | 1.228 | 1.685 / 0.000 | compute |
| mask | 0.001 | 0.002 | 0.008 | 0.009 | 0.033 | 0.033 | 0.987 / 0.000 | memory |
| indexer | 0.032 | 0.032 | 0.258 | 0.258 | 1.033 | 1.033 | 5.571 / 0.000 | compute |
| top_k | 0.001 | 0.001 | 0.004 | 0.004 | 0.016 | 0.017 | 0.493 / 0.000 | memory |
| sync | 0.005 | 0.001 | 0.005 | 0.001 | 0.005 | 0.001 | 0.000 / 0.000 | compute |
| qpi | 0.055 | 0.055 | 0.054 | 0.054 | 0.054 | 0.054 | 0.000 / 0.646 | qpi |

#### GLM-5.3 q4k

| Operator | 4K U512 | 4K U2048 | 32K U512 | 32K U2048 | 128K U512 | 128K U2048 | Local / remote MB/node at 128K U512 | Bound at 128K U512 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w_q4_k | 15.636 | 15.636 | 15.636 | 15.636 | 15.636 | 15.636 | 4.554 / 0.000 | compute |
| w_bf16 | 0.214 | 0.214 | 0.214 | 0.214 | 0.214 | 0.214 | 0.116 / 0.000 | compute |
| head | 0.003 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.001 | QPI |
| experts | 24.380 | 21.439 | 24.380 | 21.439 | 24.380 | 21.439 | 199.066 / 0.000 | compute |
| fa | 12.555 | 12.556 | 16.213 | 16.214 | 16.638 | 16.639 | 24.250 / 0.000 | compute |
| mask | 0.006 | 0.008 | 0.043 | 0.045 | 0.171 | 0.173 | 5.132 / 0.000 | memory |
| indexer | 0.271 | 0.271 | 2.170 | 2.170 | 8.678 | 8.678 | 46.793 / 0.000 | compute |
| top_k | 0.005 | 0.006 | 0.035 | 0.037 | 0.138 | 0.140 | 4.145 / 0.000 | memory |
| sync | 0.012 | 0.003 | 0.012 | 0.003 | 0.012 | 0.003 | 0.000 / 0.000 | compute |
| qpi | 0.240 | 0.240 | 0.240 | 0.240 | 0.240 | 0.240 | 0.000 / 2.875 | qpi |

## Differences from v2

The v2 comparison uses the task 092 addendum for TG and the task 073 cold PP table. Percentages use unrounded JSON values from the starting commit. A positive delta means higher throughput.

| Model | Context | v2 → v3 TG t/s (delta) | v2 → v3 PP U512 t/s (delta) | v2 → v3 PP U2048 t/s (delta) |
|---|---:|---:|---:|---:|
| DSV4.1 d26 | 4K | 8.15 → 7.93 (-2.75%) | 65.23 → 80.09 (+22.77%) | 65.60 → 80.65 (+22.94%) |
| DSV4.1 d26 | 32K | 8.09 → 7.87 (-2.62%) | 65.28 → 79.78 (+22.20%) | 65.64 → 80.32 (+22.36%) |
| DSV4.1 d26 | 128K | 7.96 → 7.77 (-2.37%) | 62.08 → 75.01 (+20.83%) | 62.41 → 75.49 (+20.96%) |
| GLM-5.3 q4k | 4K | 4.23 → 4.28 (+1.41%) | 16.48 → 18.75 (+13.83%) | 16.48 → 19.85 (+20.48%) |
| GLM-5.3 q4k | 32K | 4.09 → 4.16 (+1.65%) | 15.08 → 16.97 (+12.51%) | 15.08 → 17.86 (+18.42%) |
| GLM-5.3 q4k | 128K | 3.69 → 3.78 (+2.39%) | 13.61 → 15.13 (+11.15%) | 13.61 → 15.83 (+16.33%) |

- **DSV4.1 TG.** #62 adds 4.69 ms/token at the head at every context (5.86 ms DRAM to 10.55 ms QPI). #75 saves 1.19 ms in the FA walk and #55 saves 0.03 / 0.17 / 0.45 ms in indexer scan at 4K / 32K / 128K. #73 reduces projected attention-weight compute from 11.04 to 10.66 ms, both under the same 44.84 ms DRAM charge. The placement correction dominates the gains.
- **GLM TG.** #75 saves 3.19 ms in the FA walk at each context; #55 saves 0.10 / 0.78 / 3.12 ms in the indexer scan. #74 changes Q6_K head compute from 2.40 to 3.58 ms, under the same 11.71 ms QPI charge. #62 removes remote KV bytes; compute still binds FA and indexer in the hot estimate. At 128K it adds roughly 3.6 GB/node of resident KV to the old striped allocation. The original task 073 TG table also predates #66; its 128K attention charges of 3.47/34.55 ms for DSV4.1/GLM became 10.38/39.00 ms for the walk plus 0.02/2.49 ms for the merge in task 092, before #75. That grid correction is already in the comparison above.
- **DSV4.1 PP.** #69 and #73 lower the dominant dense Q8_0 line from 8.78 to 6.00 ms at 128K/U512, with similar savings at shorter prompts. The v2 table applied 4.62 MAC/c across the dense Q8_0 line, so `wo_a` accounts for 0.52 ms of the table difference. Comparing the old plain path at 4.83 MAC/c to 6.76 gives 0.45 ms for `wo_a` alone. Extra slice sync costs about 0.001 ms/token at U512. Moving the tiny output-head row to its own line makes its GEMV rate and QPI traffic explicit.
- **GLM PP.** #58 lowers dense Q4_K from 20.03 to 15.64 ms and routed experts from 27.36 to 24.38 ms at U512 or 21.44 ms at U2048. Expert occupancy is about 16 or 64 columns, respectively. Their effective rates are about 10.01 and 11.38 MAC/c. This makes U2048 4.66% faster than U512 at 128K in the model. The shipped kit already selects it. FA/indexer remote reads move to the local side under #62; their compute charges are unchanged.
- **Placement readout.** v2 had one KV copy and treated the DSV4.1 head and embeddings as replicas. v3 corrects both and reports head and QPI traffic separately. Logical weight bytes per TG step, the pure DRAM ideal, and expert quantization remain unchanged.

## Remaining levers

Throughput gain is old time divided by new time minus one, at 128K/32T/U512 unless noted. Cases are independent. Confidence uses high, medium and low (H/M/L). Effort uses small, medium and large (S/M/L).

| Priority and covering task | DSV4.1 gain | GLM gain | Confidence / effort | Sandy Bridge bound and next change |
|---|---:|---:|---|---|
| 1 · TG local output head · new | +3.78% | +2.01% | M / S | Interleaved head reads hit the 12.5 GB/s source link. Opt in the packed head to the existing node-local replicas and split output rows, contingent on the load plan. Changes 10.55 → 5.86 ms for DSV4.1 and 11.71 → 6.51 ms for GLM. Extra resident RAM is 0.53/0.59 GB per node. |
| 2 · TG choose speculative depth · follow-up to 031/042 | +6.36% at acceptance .50, d2 vs shipped d3 | +5.08% at .70, d1 vs shipped d2 | L / M | Verify streams more distinct expert rows as depth rises and runs small invariant GEMVs with load and p0 pressure. MTP also rereads dense KV for each draft pass. Use a context tier and observed accepted tokens per unit cost to pick a depth, and re-evaluate GLM after #92. See table below. |
| 3 · TG share sparse FA setup · new, after 041 | 0% | Up to +2.42% | M / M | Share one ascending mask scan per 512-row chunk across eight head blocks and prepack Q once per head. Replicated K stays local. The model divides mask work by eight and Q-pack work by chunk count; it omits the extra publish/load costs. Keep chunk order and the #75 V flush order. |
| 4 · PP Q8_0 R4 schedule · follow-up to 043/081 | +3.45% at 7.30 MAC/c; +4.83% at 7.53 | 0% | M / M | #69 scores 75.75 cycles per 512 MAC. 32 maddubs + 32 maddwd + 4 scale multiplies occupy p0 for 68 cycles, capping this arithmetic at 7.53 MAC/c. Aim for ≤70.14 cycles using a tighter independent accumulator/load schedule and scale lifetime. The v2 8 MAC/c residual is +7.50% but needs fewer p0 operations, and exact int8 widening cannot be removed by chaining into int16. |
| 5 · PP FA dequant reuse and KQ · new after 039/046 | +0.55% | Up to +1.62% | L / L | Two 32-head units dequantize the same Q8 rows. Share a bounded decoded K/V tile across the head units and shorten KQ from 8.69 to 8.0 cycles per 64 MAC. p0/p1 FP32 and p5 shuffles plus L2 capacity bound this change; keep output/reduction order. v2’s 2× dot scenario now gives +4.47% / +13.33%, but demands 14.72/16 MAC/c where FP32 peaks at 8. |
| PP indexer · new after 048 | +0.80% | +1.36% at 7.8 MAC/c | L / L | 14 MAC/c gives +4.03% / +7.02% as a sensitivity. Current aligned GCC tile already hits 8 MAC/c for the FP32 dot alone. 8 including epilogue tops out at +0.98% / +1.67%. Reduce score epilogue/converted-row traffic through tiling and a shorter vector reduction; 7.8 requires removing nearly all overhead beyond the dot. Defer behind FA and require an inclusive static proof. |
| TG indexer · follow-up to 070 | +0.43% | +1.48% at ceiling | L / M | #55 already hits the FP32 p0/p1 dot ceiling. +1.48% assumes 8 MAC/c including conversion and score reduction. At least about 7.4 MAC/c inclusive is needed for +1%; the weighted ReLU epilogue and p5 widening/shuffles consume much of the remaining budget. Defer without a full-loop proof. |
| PP Q4_K to 11 MAC/c · covered by 068 | 0% | −1.54% if capped at 11 | H / — | #58 reached 11.43. GCC #86 targets load-port/register spills in small GEMV, with 8.92 → 10.34 MAC/c at n=4 in its open PR. The PP tile itself is effectively unchanged in that PR. Re-score verify and U512 expert tails once merged; do not reopen the 11 MAC/c GEMM target. |
| PP Q6_K 6b · new, deferred for these presets | 0% | 0% | H for presets / M | #74 finds 4.97 vs 5.68 MAC/c GCC (5.10 vs 6.05 MSVC) over both row-pair passes. A byte-neutral tile should share high-bit unpack across four rows and reduce p5 shuffles, load pressure and scale epilogues. Plain parity only matters for Q6_K weights that actually take wide PP. GLM's Q6_K output head takes GEMV. |
| PP GLM sparse lists · open 091/#90 | — | +0.02–0.03% | M / covered | Its published default-path budget removes one 3.33-cycle/eight-cell mask scan per query. The 8.4% estimate in that PR assumes the FA prefill opt-out. |
| TG router / RMSNorm-pack · stopped 063/066 | +0.31% / +0.04% | +0.30% / +0.04% | M / — | Sync-only sensitivities. Removing every barrier would save +3.31% / +2.53%, an unreachable ceiling. |

### Speculative depth sensitivity

Separate all-local workload model, with the audited batch-1/4 GEMV rates, 50% expert overlap and independent acceptance per draft token. This model idealizes verifier KV and head locality, and leaves detailed DSA masks and per-query parallelism out of the verifier. At 128K the updated GLM draft adds 36.0/67.6 ms of dense MLA work at d1/d2 (one #75 FA walk/merge proxy per query, sharing a KV read for catch-up columns). The current dense draft path is in `src/models/glm-dsa.cpp:506,572,668`; #92 could replace much of this term with sparse FA plus its own indexer and top-k costs. DSpark keeps the historical draft block estimate; it does not explicitly charge drafter attention/cache overhead. Compare rates **within** this table.

| Method | Depth | 4K t/s at .70 | 128K t/s at .50 | 128K t/s at .70 | 128K t/s at .85 | 128K verify / draft ms at .70 | 128K speedup vs d0 at .70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSpark | 1 | 10.99 | 9.48 | 10.75 | 11.70 | 143.67 / 14.47 | 1.274× |
| DSpark | 2 | 12.24 | 9.50 | 11.89 | 13.97 | 168.56 / 15.59 | 1.409× |
| DSpark | 3 | 12.49 | 8.94 | 12.07 | 15.19 | 193.15 / 16.69 | 1.430× |
| MTP | 1 | 5.39 | 3.92 | 4.39 | 4.73 | 341.41 / 46.07 | 1.072× |
| MTP | 2 | 5.42 | 3.40 | 4.18 | 4.83 | 437.02 / 87.52 | 1.020× |
| MTP | 3 | 5.13 | 2.90 | 3.83 | 4.72 | 534.86 / 125.75 | 0.937× |

At .70 and 128K, DSpark d3 is 1.50% ahead of d2 and d2 is 10.64% ahead of d1. At .50, d3 falls behind d2. For GLM, d1 beats d2 at .70 and 128K; at 4K their .70 difference is below 1% in favor of d2. At .85 and 128K, GLM d2 comes out about 2% ahead of d1. Relative to v2's 128K MTP .70 table, the updated d1/d2/d3 rates fall about 8%/11%/13%, mainly from charging dense draft FA. DSpark rates move less than 1%, as the faster TG indexer also lowers verify compute. Acceptance, routing overlap, and time per accepted token require target field-kit measurements before setting policy; the standard kit caps are currently DSpark d3 and MTP d2. [Serving defaults](../../kit/lib/serving.sh)

The default TG range is **7.77–7.93 t/s** for DSV4.1 and **3.78–4.28 t/s** for GLM. At 128K the kit microbatches give **75.02 t/s** DSV4.1 PP at U512 and **15.83 t/s** GLM PP at U2048. These are conditional Sandy Bridge model estimates.
