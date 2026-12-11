# Performance budget v2 (task 073, 2026-12-11)

Base 2c379c0 includes #42/#49/#31/#35/#47/#50/#52 and #45; **conditional on #51** at 979813d (FA prefill default ON, not yet merged at start). #53 changes load planning, not throughput; 069 pending at base. Supersedes the current-execution estimates in [perf-budget-m1.md](perf-budget-m1.md), not its historical provenance. D26 d26 and GLM q4k, Q8 runtime KV, cold prompt, batch-1 TG, 4 sockets × 8 physical cores at 2.9 GHz, 30 GB/s/socket, 12.5 GB/s per interleaved remote source, 4.4 GB/s activation hop and 1.25 µs hierarchical barrier. All are **conditional target models, not measured target or PCAlina speeds** (D30). Decimal GB/MB, K = 1024.

Reproduction: python tools/costmodel.py --m1-budget (JSON with every op, both threads, lever alternatives and workload projections); python tools/costmodel.py --selftest. No engine changes.

## Changes anchored to implementation

| Merge / code anchor (base unless stated) | New treatment |
|---|---|
| #42 ggml/src/ggml-cpu/repack.cpp:5755-5759,7208,7253; arch/x86/snb-q8_0.cpp:95; #49 repack.cpp:6009-6010,6291-6292 | Packed dense replicas x4 storage, row-split local reads; MXFP4/Q4_K/Q4_0/IQ4 routed experts row-sharded x1. No 4x redundant traffic. Q4/IQ4 default local, not 75% remote. Grouped 3-D DSV wo_a remains plain. |
| #31 repack.cpp:6564-6593,7040-7055; arch/x86/repack.cpp:6964-6983 | Q6_K R4 4.27 w/c TG, 6.3 MAC/c n=3–4/PP proxy (#31 clang uiCA); GLM head only one output row in PP, so 4.27. No NUMA opt-in yet: x1 ordinary repack, 75% remote with interleaved source assumption; 069 is a sensitivity. |
| #35 ops.cpp:9216-9250,9381-9396,9705-9721,10449-10458; src/llama-graph.cpp:3266 | Sparse decode list: selected columns only in dot/softmax walk; mask collection still scans the row once per participating thread. Charge min(threads,heads) full collection passes, not a full masked walk per head; 3 cyc/cell is inherited conservative scalar scan proxy, not measured collection cost. At 64T h=1 same number of mask passes; at 32T h=2 halves them. #35 only activates with one query row and sparse hint; PP still scans masks, and materialized mask bytes remain. 041 sensitivity assumes one shared scan and one row read. |
| #47 src/models/deepseek4.cpp:377-386, src/llama-context.cpp:324-325, ops.cpp:12668-12762 | F32 mHC fused default; −640 estimated TG barriers/DS token (80 chains × 8), PP scales by CED layer fraction/ubatch. No measured compute improvement assigned. |
| #50 ops.cpp:14349-14357,14466-14508,14555-14585,14719-14720 | 7.0 MAC/c PP (8 query rows share converted K block), 5.48 MAC/c decode (#16 row scan unchanged). #48 used the PP constant in TG after #50; corrected in TG and invariant workload math. PP bytes retain logical per-query K reads, conservative for tile sharing, not DRAM counters. |
| #51 979813d:ggml/src/ggml-cpu/ops.cpp:10284-10322 | FA prefill SNB default ON, 7.36/8.0 MAC/c KQ/PV, dequant once per 32-head unit (#34). Old per-row opt-out retained; 046 is no further speed lever. Conditional on eligibility (sufficient query rows, aligned Q8 K/V dimensions, supported mask). |
| #45 ggml/src/ggml-cpu/arch/x86/repack.cpp, arch/x86/snb-q8_0-gemv.h; extracted loop addresses in [kernel-margins.md](kernel-margins.md) §1/4 | Exact n=1/4 loop cycles per distinct weight instead of rounded margins at 2.7 GHz accidentally multiplied by 2.9 GHz ridge. Interpolate n=2/3, repeat four-column tiles for n>4 (optimistic cache); IQ4_XS excludes scale epilogue. PP Q8 4.62, Q4_K 8.92 MAC/c (GCC uiCA), versus #48 4.44/10.65. Q8 conversion still repeats per column. No HT compute bonus. |
| #52 tests/test-engram-mxfp8.cpp, STATUS #52 | Engram typed/mislabeled/F32 gather proof, not extra bandwidth or throughput gain; MXFP8 single-copy table in D26. |

TG: logical bytes / 120 GB/s, remote issued bytes/node / 12.5 GB/s, static compute cycles / (32 × 2.9 GHz); sum per-op max of these three, then barriers and activation exchange. Serial alternative charges DRAM+QPI; all-FA-cold charges each repeated head-block load, optimistic case one physical load. Single-source KV/Engram sensitivity is reported separately, not added to overlapped time. PP: same per-op max with expert binomial occupancy, weight reads once per ubatch, one head row per prompt, DSV CED 21 encoder layers + last 128 decoder rows; explicit mask/indexer work, KQ/PV and QPI. TTFT excludes <1 token generation second. PP 32/64T projections identical by assumption: fixed physical cores, no HT calibration. No scalar/tail/pack/reduction overhead beyond documented proxies, actual scratch, nonuniform top-k, page residency or stragglers. See #48 for full formulas. Pure-byte ideal is an upper bound, not prediction.

## TG summary

| model | ctx | threads | local/remote GB/node | sync ms | token ms | t/s | ideal t/s | attained | serial t/s | all FA cold t/s | RAM GB/node |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dsv41 | 4K | 32 | 3.206 / 0.003 | 4.02 | 115.66 | 8.65 | 9.35 | 92% | 8.65 | 8.43 | 132.5 |
| dsv41 | 4K | 64 | 3.206 / 0.003 | 4.02 | 122.06 | 8.19 | 9.35 | 88% | 8.19 | 8.00 | 132.5 |
| dsv41 | 32K | 32 | 3.207 / 0.006 | 4.02 | 116.64 | 8.57 | 9.34 | 92% | 8.57 | 8.36 | 132.5 |
| dsv41 | 32K | 64 | 3.207 / 0.006 | 4.02 | 123.04 | 8.13 | 9.34 | 87% | 8.13 | 7.94 | 132.5 |
| dsv41 | 128K | 32 | 3.210 / 0.013 | 4.02 | 118.65 | 8.43 | 9.31 | 91% | 8.43 | 8.22 | 132.6 |
| dsv41 | 128K | 64 | 3.210 / 0.013 | 4.02 | 125.05 | 8.00 | 9.31 | 86% | 8.00 | 7.81 | 132.6 |
| glm53 | 4K | 32 | 5.632 / 0.167 | 6.33 | 231.50 | 4.32 | 5.17 | 83% | 4.20 | 3.94 | 113.6 |
| glm53 | 4K | 64 | 5.632 / 0.167 | 6.33 | 273.38 | 3.66 | 5.17 | 71% | 3.57 | 3.32 | 113.6 |
| glm53 | 32K | 32 | 5.641 / 0.182 | 6.33 | 238.80 | 4.19 | 5.15 | 81% | 4.08 | 3.86 | 114.0 |
| glm53 | 32K | 64 | 5.641 / 0.182 | 6.33 | 282.99 | 3.53 | 5.15 | 69% | 3.45 | 3.27 | 114.0 |
| glm53 | 128K | 32 | 5.673 / 0.235 | 6.33 | 263.82 | 3.79 | 5.08 | 75% | 3.70 | 3.62 | 115.2 |
| glm53 | 128K | 64 | 5.673 / 0.235 | 6.33 | 315.94 | 3.17 | 5.08 | 62% | 3.10 | 3.09 | 115.2 |

## TG per-op (charged ms/token)

### dsv41: 3216 barriers, 1.12 ms activation QPI, 4.02 ms KV/Engram single-source QPI sensitivity at 128K/32T.

| op | 4K/32 | 4K/64 | 32K/32 | 32K/64 | 128K/32 | 128K/64 | local / remote GB/node @128K/32 | DRAM / QPI / compute ms @128K/32 | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| attn | 44.843 | 44.843 | 44.843 | 44.843 | 44.843 | 44.843 | 1.3453 / 0.0000 | 44.843 / 0.000 / 11.043 | DRAM |
| compressor | 0.186 | 0.186 | 0.186 | 0.186 | 0.186 | 0.186 | 0.0056 / 0.0000 | 0.186 / 0.000 / 0.044 | DRAM |
| indexer_w | 0.388 | 0.388 | 0.388 | 0.388 | 0.388 | 0.388 | 0.0116 / 0.0000 | 0.388 / 0.000 / 0.092 | DRAM |
| indexer_scan | 0.214 | 0.214 | 1.188 | 1.188 | 3.167 | 3.167 | 0.0033 / 0.0100 | 0.446 / 0.802 / 3.167 | compute |
| shared | 12.534 | 12.534 | 12.534 | 12.534 | 12.534 | 12.534 | 0.3760 / 0.0000 | 12.534 / 0.000 / 2.979 | DRAM |
| experts | 37.601 | 37.601 | 37.601 | 37.601 | 37.601 | 37.601 | 1.1280 / 0.0000 | 37.601 / 0.000 / 11.916 | DRAM |
| gate | 1.311 | 1.311 | 1.311 | 1.311 | 1.311 | 1.311 | 0.0393 / 0.0000 | 1.311 / 0.000 / 0.106 | DRAM |
| mhc | 1.311 | 1.311 | 1.311 | 1.311 | 1.311 | 1.311 | 0.0393 / 0.0000 | 1.311 / 0.000 / 0.053 | DRAM |
| misc | 0.008 | 0.008 | 0.008 | 0.008 | 0.008 | 0.008 | 0.0002 / 0.0000 | 0.008 / 0.000 / 0.001 | DRAM |
| engram_wkv | 2.785 | 2.785 | 2.785 | 2.785 | 2.785 | 2.785 | 0.0836 / 0.0000 | 2.785 / 0.000 / 0.662 | DRAM |
| head | 5.861 | 5.861 | 5.861 | 5.861 | 5.861 | 5.861 | 0.1758 / 0.0000 | 5.861 / 0.000 / 1.393 | DRAM |
| attn_core | 3.471 | 9.869 | 3.471 | 9.869 | 3.471 | 9.869 | 0.0008 / 0.0025 | 0.111 / 0.201 / 3.471 | compute |
| engram_rows | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.0000 / 0.0000 | 0.001 / 0.001 / 0.000 | QPI |
| top_k | 0.003 | 0.003 | 0.015 | 0.015 | 0.039 | 0.039 | 0.0012 / 0.0000 | 0.039 / 0.000 / 0.025 | DRAM |

### glm53: 5065 barriers, 2.58 ms activation QPI, 28.33 ms KV/Engram single-source QPI sensitivity at 128K/32T.

| op | 4K/32 | 4K/64 | 32K/32 | 32K/64 | 128K/32 | 128K/64 | local / remote GB/node @128K/32 | DRAM / QPI / compute ms @128K/32 | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| attn | 60.335 | 60.335 | 60.335 | 60.335 | 60.335 | 60.335 | 1.8101 / 0.0000 | 60.335 / 0.000 / 17.744 | DRAM |
| dense_ffn | 3.185 | 3.185 | 3.185 | 3.185 | 3.185 | 3.185 | 0.0956 / 0.0000 | 3.185 / 0.000 / 0.937 | DRAM |
| shared | 13.271 | 13.271 | 13.271 | 13.271 | 13.271 | 13.271 | 0.3981 / 0.0000 | 13.271 / 0.000 / 3.903 | DRAM |
| experts | 106.168 | 106.168 | 106.168 | 106.168 | 106.168 | 106.168 | 3.1850 / 0.0000 | 106.168 / 0.000 / 31.223 | DRAM |
| gate | 1.966 | 1.966 | 1.966 | 1.966 | 1.966 | 1.966 | 0.0590 / 0.0000 | 1.966 / 0.000 / 0.159 | DRAM |
| indexer_w | 0.923 | 0.923 | 0.923 | 0.923 | 0.923 | 0.923 | 0.0277 / 0.0000 | 0.923 / 0.000 / 0.271 | DRAM |
| indexer_scan | 0.693 | 0.693 | 5.542 | 5.542 | 22.170 | 22.170 | 0.0234 / 0.0702 | 3.120 / 5.615 / 22.170 | compute |
| misc | 0.020 | 0.020 | 0.020 | 0.020 | 0.020 | 0.020 | 0.0006 / 0.0000 | 0.020 / 0.000 / 0.002 | DRAM |
| head | 11.709 | 11.709 | 11.709 | 11.709 | 11.709 | 11.709 | 0.0488 / 0.1464 | 6.505 / 11.709 / 2.401 | QPI |
| attn_core | 24.303 | 66.177 | 26.617 | 70.804 | 34.549 | 86.668 | 0.0061 / 0.0183 | 0.815 / 1.466 / 34.549 | compute |
| engram_rows | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 / 0.0000 | 0.000 / 0.000 / 0.000 | DRAM |
| top_k | 0.009 | 0.009 | 0.069 | 0.069 | 0.275 | 0.275 | 0.0083 / 0.0000 | 0.275 / 0.000 / 0.178 | DRAM |
| mask | 0.011 | 0.011 | 0.085 | 0.085 | 0.341 | 0.341 | 0.0102 / 0.0000 | 0.341 / 0.000 / 0.000 | DRAM |

## PP summary (cold prompt, conditional on #51)

| model | ctx | threads | ubatch | local/remote MB/node | ms/token | t/s | TTFT min |
|---|---:|---|---:|---:|---:|---:|---:|
| dsv41 | 4K | 32/64 | 512 | 78.71 / 1.97 | 15.33 | 65.23 | 1.05 |
| dsv41 | 4K | 32/64 | 2048 | 20.10 / 1.97 | 15.24 | 65.60 | 1.04 |
| dsv41 | 32K | 32/64 | 512 | 77.45 / 2.95 | 15.32 | 65.28 | 8.37 |
| dsv41 | 32K | 32/64 | 2048 | 20.25 / 2.95 | 15.23 | 65.64 | 8.32 |
| dsv41 | 128K | 32/64 | 512 | 79.40 / 6.09 | 16.11 | 62.08 | 35.19 |
| dsv41 | 128K | 32/64 | 2048 | 22.34 / 6.09 | 16.02 | 62.41 | 35.00 |
| glm53 | 4K | 32/64 | 512 | 209.02 / 17.76 | 60.70 | 16.48 | 4.14 |
| glm53 | 4K | 32/64 | 2048 | 56.33 / 17.76 | 60.69 | 16.48 | 4.14 |
| glm53 | 32K | 32/64 | 512 | 214.93 / 29.41 | 66.32 | 15.08 | 36.22 |
| glm53 | 32K | 32/64 | 2048 | 62.23 / 29.41 | 66.31 | 15.08 | 36.22 |
| glm53 | 128K | 32/64 | 512 | 230.77 / 56.16 | 73.48 | 13.61 | 160.52 |
| glm53 | 128K | 32/64 | 2048 | 78.08 / 56.16 | 73.48 | 13.61 | 160.51 |

## PP per-op (ms/prompt token; 32/64T identical)

### dsv41

| op | 4K/U512 | 4K/U2048 | 32K/U512 | 32K/U2048 | 128K/U512 | 128K/U2048 | local/remote MB/node @128K U512 | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w_q8_0 | 8.995 | 8.995 | 8.797 | 8.797 | 8.776 | 8.776 | 1.953 / 0.000 | compute |
| w_bf16 | 0.077 | 0.077 | 0.075 | 0.075 | 0.075 | 0.075 | 0.041 / 0.000 | compute |
| w_f32 | 0.038 | 0.038 | 0.037 | 0.037 | 0.037 | 0.037 | 0.040 / 0.000 | compute |
| experts | 4.984 | 4.901 | 4.864 | 4.783 | 4.852 | 4.770 | 74.070 / 0.000 | compute |
| fa | 1.142 | 1.142 | 1.215 | 1.216 | 1.227 | 1.228 | 0.421 / 1.264 | compute |
| mask | 0.001 | 0.002 | 0.008 | 0.009 | 0.033 | 0.033 | 0.987 / 0.000 | memory |
| indexer | 0.032 | 0.032 | 0.258 | 0.258 | 1.033 | 1.033 | 1.393 / 4.178 | compute |
| top_k | 0.001 | 0.001 | 0.004 | 0.004 | 0.016 | 0.017 | 0.493 / 0.000 | memory |
| sync | 0.004 | 0.001 | 0.004 | 0.001 | 0.004 | 0.001 | 0.000 / 0.000 | compute |
| qpi | 0.055 | 0.055 | 0.054 | 0.054 | 0.054 | 0.054 | 0.000 / 0.646 | qpi |

### glm53

| op | 4K/U512 | 4K/U2048 | 32K/U512 | 32K/U2048 | 128K/U512 | 128K/U2048 | local/remote MB/node @128K U512 | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| w_q4_k | 20.028 | 20.028 | 20.028 | 20.028 | 20.028 | 20.028 | 4.554 / 0.000 | compute |
| w_bf16 | 0.214 | 0.214 | 0.214 | 0.214 | 0.214 | 0.214 | 0.116 / 0.000 | compute |
| w_q6_k | 0.003 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 / 0.001 | QPI |
| experts | 27.362 | 27.362 | 27.362 | 27.362 | 27.362 | 27.362 | 199.066 / 0.000 | compute |
| fa | 12.555 | 12.556 | 16.213 | 16.214 | 16.638 | 16.639 | 6.063 / 18.188 | compute |
| mask | 0.006 | 0.008 | 0.043 | 0.045 | 0.171 | 0.173 | 5.132 / 0.000 | memory |
| indexer | 0.271 | 0.271 | 2.170 | 2.170 | 8.678 | 8.678 | 11.698 / 35.095 | compute |
| top_k | 0.005 | 0.006 | 0.035 | 0.037 | 0.138 | 0.140 | 4.145 / 0.000 | memory |
| sync | 0.012 | 0.003 | 0.012 | 0.003 | 0.012 | 0.003 | 0.000 / 0.000 | compute |
| qpi | 0.240 | 0.240 | 0.240 | 0.240 | 0.240 | 0.240 | 0.000 / 2.875 | qpi |

## Ranked remaining engine levers

Independent what-ifs, 128K/32T/U512, gain = old latency/new latency − 1. Do not add gains. D1 prioritizes TG over PP; ranks within phases. H/M/L confidence in conditional gain, S/M/L effort. <1% flagged; not a reason to skip correctness/placement review.

| TG rank/task | DS gain | GLM gain | confidence / effort | next action |
|---|---:|---:|---|---|
| 1 · 070 indexer TG tiling | 1.35% | 4.39% | L/M | 2× row rate to 10.96 MAC/c sensitivity only; #45 FP32 dot budget makes this stretch, establish plausible rate first. |
| 2 · 041 KV range split | 0.00% **<1%** | 4.04% | M/M | Shared list/row-read ideal; preserve ordering and quality. Cold FA upside below. |
| 3 · 069 Q6_K NUMA | 0.00% **<1%** | 2.01% | M/S | GLM head x4 replicas; byte-neutral; no change to ideal BW. |
| 4 · 055 KV placement | 0.00% **<1%** | 0.00% **<1%** | L/M | May reduce worst source contention; compute overlaps in best-case model. |
| Stopped 063 router | 0.34% **<1%** | 0.30% **<1%** | H/M | 8 barriers/layer optimistic. |
| Stopped 066 RMSNorm→pack | 0.04% **<1%** | 0.04% **<1%** | M/M | 1 barrier/layer. |
| Ceiling (not task): all barriers removed | 3.51% | 2.46% | H/L | Unachievable bound on sync-only work. |

| PP rank/task | DS gain | GLM gain | confidence / effort | next action |
|---|---:|---:|---|---|
| 1 · 043 Q8 GEMM to 8 MAC/c | 29.90% | 0.00% **<1%** | M/M | Stretch near widening ceiling; preserve bytes and invariant small batches; 6b minimum 4.83. |
| 2 · 068 Q4_K GEMM to 11 MAC/c | 0.00% **<1%** | 13.89% | M/M | No per-call unpack; full tile vs R4 and plain path, keep n≤16 invariant. |
| 3 · new FA dot throughput 2× | 3.67% | 11.83% | L/L | Sensitivity only, not realistic 2× arithmetic on existing p0/p1; investigate cache/softmax/partials. |
| 4 · new indexer PP 2× | 3.31% | 6.28% | L/L | 14 MAC/c beyond current FP32 dot budget; sensitivity, not promised kernel. |

- dsv41: 041 gain versus all-FA-cold upper time 2.48%; +0.5 µs/barrier changes throughput -1.34%; 069 RAM 132.57 GB/node.

- glm53: 041 gain versus all-FA-cold upper time 8.92%; +0.5 µs/barrier changes throughput -0.95%; 069 RAM 115.83 GB/node.

051 prefetch remains <1% by its prior analytical ceiling; 049 prefix reuse is a large workload-dependent TTFT lever, not cold-prompt speedup. 060/046/048/059 are realized in this model, not future gains. 056/067/071/074/075 and kit 029/038 are correctness/invariance/measurement tasks, not speed promises. Batch-1 arithmetic-only tuning of a local weight op remains <1% when DRAM bound; #45 n=4 shortfalls make small-batch rate improvements useful without trading bytes for compute.

### Workload levers (all-local roofline, not the M1 execution baseline)

Historical invariant-batch model now uses exact #45 n=1/4 cycles, #31 Q6 rates, and #16 decode indexer rate. Same-sequence verify assumes reuse of KV rows; independent streams charge separate KV and expert union, uniform draws, 50% overlap sensitivity for drafts. It still assumes ideal placement (including Q6 head), older barrier inventory, no explicit sparse mask passes and no calibrated FA cache/HT. Compare **within this model**; do not multiply gains into TG table. Acceptance a=.7 i.i.d. and reused expert fraction .5, 128K, opt-in only.

| model | streams | aggregate t/s | each t/s | aggregate gain |
|---|---:|---:|---:|---:|
| dsv41 | 1 | 8.42 | 8.42 | 0.0% |
| dsv41 | 2 | 12.28 | 6.14 | 46.0% |
| dsv41 | 3 | 14.55 | 4.85 | 72.8% |
| dsv41 | 4 | 16.06 | 4.01 | 90.8% |
| glm53 | 1 | 4.04 | 4.04 | 0.0% |
| glm53 | 2 | 5.01 | 2.51 | 24.0% |
| glm53 | 3 | 5.48 | 1.83 | 35.6% |
| glm53 | 4 | 5.75 | 1.44 | 42.4% |

| method | draft d | verify ms | draft ms | t/s | speedup |
|---|---:|---:|---:|---:|---:|
| DSpark | 1 | 144.3 | 14.5 | 10.71 | 1.27x |
| DSpark | 2 | 169.5 | 15.6 | 11.83 | 1.41x |
| DSpark | 3 | 194.4 | 16.7 | 12.00 | 1.43x |
| MTP | 1 | 347.6 | 10.0 | 4.75 | 1.18x |
| MTP | 2 | 446.2 | 19.9 | 4.70 | 1.16x |
| MTP | 3 | 545.6 | 29.7 | 4.40 | 1.09x |

DSpark depth 2–3 first (L/M, task 031), MTP depth 1 first (L/M, deeper loses gain). 036 independent streams 2–3 (L/S) improve aggregate throughput, reduce per-user rate; D1 single stream remains priority. No free n=4 compute: #45 base-clock unique-weight margin 0.55–1.21×, IQ4_XS provisional. Field kit must measure acceptance, overlap, per-op batching, latency, cache behavior.

## M1 summary numbers (for orchestrator)

**Modelled, conditional, D30 — not measured on server:** With merged packed NUMA row-shards/replicas and Q8 KV, DSV4.1 d26 projects **8.43 t/s** at 128K/32T (91% of 9.31 t/s pure-byte ideal); GLM-5.3 q4k **3.79 t/s** (75% of 5.08 ideal), Q6 head opt-in pending. At 4K/32T: 8.65 / 4.32 t/s. Cold PP 128K/U512 with #51 default FA: **62.08 / 13.61 t/s**, TTFT **35.2 min / 160.5 min**; 32/64 PP same physical budget. Next TG levers 070/041/069 (GLM), PP 043/068; 055 for placement reliability. DSpark d2–3 and MTP d1 promising only at assumed acceptance; multi-stream wins aggregate, not single-user latency. No target measurements, no big models downloaded/run.

## Follow-ups / field kit

- Check target topology, DIMM speed, sustainable DRAM/QPI source bounds, mbind/page distribution, layout trace and scratch/fit. #53 load plan may change placement selection (not modelled speed); inspect plan and numa_maps. Q6 head placement after 069; source concentration matters.
- Capture per-op times, barrier counts/straggler, mask collection cost and full row vs sparse path counters, FA cache residency, grouped-head dispatch, indexer effective bandwidth. #35 list construction remains full-row per worker; measured rate needed.
- Calibrate #45 compiler-specific rates (MSVC unavailable in audit), PP/small-batch tails/packing, actual quantized GGUF mix, real CED pruning and routing. Confirm #51 eligibility/fallback and quality on box; no large dev runs. Refine invariant workload roofline with M1 mask/placement/sync details and occupancy, not additive gains.

## 2026-12-11 addendum · Task 092, thread policy after #66

The tables below replace the 32/64-thread comparison above. Reproduce them with
`python tools/costmodel.py --m1-budget`. The inputs are the D26 DeepSeek profile and
the GLM q4k profile, Q8 KV, one sequence, and the same 32 physical cores at 2.9 GHz,
120 GB/s of DRAM bandwidth and 1.25 µs per hierarchical barrier in both runs. The
other operators and placement assumptions use the task 073 baseline. All speeds
are conditional Sandy Bridge model estimates (D30).

### Decode attention

- Both graphs have 64 query heads sharing one KV head. Eight heads fit the 16 KiB
  accumulator budget at either thread count. Each of the eight head blocks walks
  an absolute 512-row KV chunk when the head blocks alone leave workers idle.
  The model assigns work in the kernel's chunk-major, worker-strided order and
  charges each physical core for both sibling workers. The slowest core sets the
  duration of each phase. See [head and chunk sizing](../../ggml/src/ggml-cpu/common.h)
  and [the KV walk and reduction](../../ggml/src/ggml-cpu/ops.cpp).
- DeepSeek's gathered path concatenates the raw SWA cache and selected compressed
  rows. At U512 the steady-state raw buffer has 768 rows including padding and
  room for an ubatch. The model puts its 128 visible rows at the end of the raw
  buffer to account for a chunk that can contain both raw and gathered rows.
  Two window-only layers have 2 chunks and 16 work items per layer. The other
  38 layers add 512 gathered rows for 3 chunks and 24 items per layer. See
  [the gather graph](../../src/models/deepseek41.cpp) and
  [SWA sizing](../../src/llama-kv-cache-iswa.cpp).
- GLM scans its full-width top-k mask in 8 / 64 / 256 chunks at 4K / 32K /
  128K, with 64 / 512 / 2,048 work items per layer. It scans each chunk once per
  head block and estimates the selected positions as evenly spread. The model
  charges three cycles per scanned cell and one KV read per distinct selected
  row as the hot-cache DRAM bound. See [the DSA graph](../../src/llama-graph.cpp)
  and [the sparse mask walk](../../ggml/src/ggml-cpu/ops.cpp).
- For each chunk, the walk pays for Q packing, the dot products, online
  softmax and V accumulation, then writes a partial per head. The KQ rate
  comes from #45's 256 MACs per 44 cycles, and V accumulation uses 4 MAC/cycle.
  Scalar softmax and packing use the task 039 proxies. The merge reads the
  partials in chunk order, skips chunks with zero softmax mass and charges two
  exponentials and two vector multiply/store issue cycles per eight accumulator
  values for each nonempty chunk. The two internal FA barriers are the setup
  barrier and the barrier before the merge. The cold sensitivity in the JSON
  charges repeated KV reads and partial traffic against DRAM. See
  [kernel margins](kernel-margins.md) and [the LSE merge](../../ggml/src/ggml-cpu/fa-q8_0-hc.h).

### TG and cold PP at 32 and 64 threads

All rates are in tokens/s. U512 and U2048 are the PP microbatch sizes.

| Model | Context | TG 32T | TG 64T | PP U512 32T | PP U512 64T | PP U2048 32T | PP U2048 64T |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSV4.1 | 4K | 8.15 | 8.15 | 65.23 | 65.23 | 65.60 | 65.60 |
| DSV4.1 | 32K | 8.09 | 8.09 | 65.28 | 65.28 | 65.64 | 65.64 |
| DSV4.1 | 128K | 7.96 | 7.96 | 62.08 | 62.08 | 62.41 | 62.41 |
| GLM-5.3 | 4K | 4.23 | 4.23 | 16.48 | 16.48 | 16.48 | 16.48 |
| GLM-5.3 | 32K | 4.09 | 4.09 | 15.08 | 15.08 | 15.08 | 15.08 |
| GLM-5.3 | 128K | 3.69 | 3.69 | 13.61 | 13.61 | 13.61 | 13.61 |

At 128K the TG attention walk and merge take 10.38 ms and 0.02 ms per token
for DeepSeek, and 39.00 ms and 2.49 ms for GLM, before the internal FA barriers.

### Autotune decision

The model gives both thread counts the same physical issue-port budget. In DeepSeek
TG the walk fits within 24 workers. In GLM TG the larger grid gives 64 logical
workers smaller shares of the same cores. For PP, #45 already allocates half of
each core's throughput to each active sibling, so even compute-bound GEMMs have
equal throughput in this model. The projected tie supports the physical-core
default when measurements are unavailable.

The current tuner already tests 8 and 16 threads per node on this topology.
TG chooses a higher count at over 2% additional throughput. PP compares physical
cores with both siblings on the four-column proxy and uses HT at over 5%.
Saved profile choices and explicit CLI overrides apply as before. See
[the candidate sweep and selection](../../tools/snb-tune/tgbench.cpp) and
[profile application](../../src/llama-tune-profile.cpp).

The field test still needs paired TG and cold PP runs on the target to measure
HT effects on barriers, cache residency, uneven GLM selection and pipeline stalls.
At 128K a GLM layer reserves about 34 MB of partials across all sockets, making
their placement and cache residency relevant. The four-column MXFP4 sweep is
a proxy for PP. These estimates also depend on a compact SWA cache at U512,
physical-core-first placement, the gathered decode path and the tiled PP path.
