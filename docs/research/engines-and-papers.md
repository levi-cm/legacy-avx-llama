# Engines & papers outside llama.cpp/ik_llama.cpp — what transfers to 4S Sandy Bridge-EP (AVX1, DDR3, 1 TB)

Scope: engines, papers, forks, PRs. Skipped: ik_llama/llama.cpp code internals, SNB µarch (other agents).
Fit score 1-5 = how well idea transfers to target (CPU-only, AVX1 no int-256, no FMA/F16C, 4 NUMA nodes, QPI ring, bandwidth-bound).
Caveat: many 2026 numbers come from abstracts / READMEs / search summaries, not full-text checks. Treat as directional. "≈" = my estimate.

## 0. Target framing (drives every ranking below)

| Model | Total / active | Native fmt | Size @ useful quant | Fits 4x mirror in 1 TB? |
|---|---|---|---|---|
| DeepSeek V4 Flash | 284B / 13B, 43 L, 256 exp top-6 + 1 shared, hidden 4096 | routed experts **MXFP4 (QAT)**, rest FP8 (MXFP8) | ≈150-160 GB native | **yes** (≈640 GB) |
| DeepSeek V4.1 Flash | ≈552B backbone + 196B Engram (hash n-gram tables), ≈16B active decode, 384 exp top-6 (sources disagree, **verify config.json**) | FP8 + FP4; Engram FP8 202.8 GB or MXFP4 ≈104 GB | ≈510 GB native (≈307 GB w/o Engram) | ✗ 4x; ✓ 2x backbone + 1x Engram (≈720-820 GB) |
| GLM-5.3 (full) | 744B / 40B, 78 MoE L + 3 dense, 256 exp top-8 + 1 shared, hidden 6144, 1 MTP layer | BF16 | Q3_K_M 298 GiB (PPL 2.81), Q4_K_XL 404 GiB (PPL 2.65), Q2_K_XL 229 GiB (PPL 3.61), IQ2_M 239 GB | ✗ (except ≈2-bit / REAP-pruned) |
| GLM-5.3-Flash | 320B / 18B | BF16 | UD-Q4_K_XL ≈200 GB, IQ3_XXS ≈112-120 GB | ✓ at ≤3.5 bpw |

Rough decode arithmetic (≈): TG ceiling = local BW / active bytes per token.
- If target reaches ≈130-160 GB/s NUMA-local aggregate (DDR3, 4 ch/socket; hardware agent to confirm; 1 TB at 2-3 DPC may force DDR3-1333/1066), DSV4 Flash at ≈8-10 GB/tok → ceiling ≈13-20 t/s; GLM-5.3 at ≈18-25 GB/tok → ≈5-9 t/s.
- **Non-expert tensors dominate bytes/token.** DSV4 Flash ≈ routed experts ≈50% of active params but stored at 4.25 bpw vs FP8 rest (≈). duck-duck-llama measured GLM-5.3 Q4_K_XL: dense attention = 14.62 of 33.97 GB/tok; profiler: attention tensors ≈79% of a decode step's time, expert ops didn't show up.
- Cross-socket path on E5-4600: 2 QPI links/socket, 4S ring → diagonal socket = 2 hops. Interleave/distribute is worse here than the 2S EPYC/Xeon results below.
- PP is compute-bound: 2 x active params FLOP/token (DSV4 Flash ≈26 GFLOP, GLM-5.3 ≈80 GFLOP). AVX1 FP32 peak ≈ 32 cores x 2.7 GHz x 16 = 1.38 TFLOP/s → PP ceiling ≈ tens of t/s (DSV4) / ≈10-15 t/s (GLM) unless int8 SSE path beats FP32 AVX. ∴ biggest PP lever = **not doing PP** (prefix/KV reuse).
- Fixed overhead trap: duck-duck-llama (4S Xeon Gold 6242) found a **≈92 ms/token residual independent of model size** on a 4-device tensor-split llama.cpp path. Cutting experts 10→4 gained only 8%. So sync/dispatch/attention cost, not expert GEMV, set TG there.

## 1. Engines (borrow designs; none run on AVX1 as-is)

| Engine | What | Measured gain + HW | Quality cost | Fit | Source |
|---|---|---|---|---|---|
| KTransformers (kt-kernel) | CPU/GPU hybrid MoE; experts on CPU w/ AMX/AVX-512 kernels; **NUMA-aware TP: every expert matrix sliced row/col across sockets**, local slice compute + small reduce | NUMA-TP up to **1.63x decode**, 1.22x prefill (2S Xeon, 220 GB/s local vs 125 GB/s cross); NUMA-oblivious 2S only 16% faster than 1S (6.9→5.8 ms/layer). Old `USE_NUMA=1` = full weight copy per socket: 8.73 (1S) → 11.26 t/s (2S) DeepSeek-R1. AMX 21 TFLOPS BF16 | none | 4 (design), 0 (code: AMX/AVX-512/AVX2) | https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf , https://www.lmsys.org/blog/2025-10-22-KTransformers/ , https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md |
| KT Expert Deferral | defer low-score experts' compute to overlap the next layer | +1.45x decode (hybrid GPU), CPU util <75%→≈100% | <0.5% benchmark Δ | 2 (CPU-only: could overlap deferred experts w/ next attention to fill barrier idle) | https://github.com/sgl-project/sglang/pull/12586 |
| fastllm (ztxz16) | C++ engine, per-device MoE placement `--moe_device "{'cuda':1,'numa':19}"`, multi-NUMA acceleration | 20+ t/s DeepSeek-R1 INT4 on 2S + 4090; DSV4 Flash ≈17 t/s hybrid | — | 2 (ISA support unclear, GPU-centric) | https://github.com/ztxz16/fastllm/blob/master/README_EN.md , https://github.com/ztxz16/fastllm/issues/704 |
| xFasterTransformer (Intel) | 1 MPI rank per socket, TP via oneCCL; broadcast token IDs not embeddings; top-k reduce before logits reduce | multi-socket scaling (AVX-512/AMX only) | none | 3 (design: rank-per-socket, reduce top-k not full logits) | https://github.com/intel/xFasterTransformer , https://arxiv.org/pdf/2407.07304 |
| SGLang CPU backend (Intel) | TP rank = NUMA node/SNC; **shared-memory all-reduce** (skips torch.distributed); fused MoE kernels | 6-14x TTFT, 2-4x TPOT vs llama.cpp; **85%+ BW efficiency** (Xeon 6, AMX) | none | 3 (design only; needs AMX) | https://www.lmsys.org/blog/2025-07-14-intel-xeon-optimization/ |
| vLLM CPU backend | TP size = #NUMA nodes, `VLLM_CPU_OMP_THREADS_BIND` per rank, shm comm | — (AVX2+ / AVX-512 builds) | none | 2 | https://docs.vllm.ai/en/stable/getting_started/installation/cpu/ |
| OpenVINO | int4 weight compression, MoE 3D matmul | **2026.0+ requires AVX2 minimum** | — | 0 | https://docs.openvino.ai/2025/about-openvino/release-notes-openvino.html |
| llamafile tinyBLAS | register-blocked outer-product GEMM kernels (84 kernels), runtime dispatch | PP +30-500% F16/Q8_0; **plain AVX is supported only for F32/F16**; Q4_0/Q8_0 need AVX2 | none | 4 for PP idea: dequant expert tile → FP32, AVX1 mul+add GEMM over many tokens | https://justine.lol/matmul/ , https://github.com/ggml-org/llama.cpp/pull/6414 |
| NUMA-Torch | compiler NUMA-TP for prefill; per-socket shards, local thread pools | prefill up to **2.27x on 4S Haswell-EX**, 2.63x 2S Haswell | none | 4 (proves 4S NUMA-TP for PP on old Xeons) | https://arxiv.org/abs/2611.07105 |
| duck-duck-llama | llama.cpp + per-socket "CPU-NUMA" devices, tensor split 4-way, collectives, MTP, on **4S Xeon Gold 6242** | 1T MiMo: 1.03→7.94 t/s w/ 4-way TP; GLM-5.3 Q4_K_XL 4.69→6.35 t/s w/ MTP n=2 (1.35x); GLM-5.3-Flash Q4+MTP2 ≈20 t/s; **NUMA path only 33% BW extraction vs ik's 78% (interleaved)**; ≈92 ms fixed/token | correctness traps: 4-way split silently produced garbage on one arch | **5** (closest analog to target; read its benchmarks/) | https://github.com/InfoSystemic/duck-duck-llama |
| DeepSpeed-inference CPU | IPEX-based, AVX-512/AMX | — | — | 0 | (n/a) |
| PowerInfer / -2 | hot/cold neuron split, neuron-cluster sparse compute, predictor | 7-11x vs llama.cpp (ReLU-sparse dense); 22-29x w/ TurboSparse-Mixtral (needs ReLUfied model) | needs ReLU-fied retrain | 1 (DSV4/GLM are SwiGLU, no ReLU sparsity) | https://arxiv.org/html/2406.06282v2 , https://arxiv.org/pdf/2406.05955 |
| Fiddler / MoE-Lightning / MoE-Infinity / HOBBIT | GPU-offload systems: compute missed experts on CPU / pipeline / activation-trace prefetch / mixed-precision cache | Fiddler: CPU compute beats PCIe copy; HOBBIT up to 9.93x vs offload SOTA | HOBBIT small | 1 as systems (no GPU); **HOBBIT's gate-weight→precision idea = 4** (see §5) | https://github.com/efeslab/fiddler , https://arxiv.org/pdf/2411.01433 |

## 2. Multi-socket / NUMA

| Idea | What | Measured gain + HW | Quality | Fit | Source |
|---|---|---|---|---|---|
| Full weight mirror per node | replicate weights per NUMA node; threads read local replica (`getcpu()` remap at GEMM entry); hierarchical NUMA barrier | 2S EPYC 7532: node-local 26.39 vs remote 12.46 t/s (2.12x = BW ratio); DSV4-Flash Q8 pinned: distribute 11.5 → mirror 18.2 t/s, PP 125→129; GLM-5.3-Flash +46-76%. **Converged first-touch distribute ≈ same steady TG (16.9 vs 16.4)**. Coverage: 95% mirrored +70.6%, 67% +17.4%, 0% −4.9% | none | **5 for DSV4 Flash** (fits 4x); 2 for GLM-5.3 (RAM) | https://github.com/ggml-org/llama.cpp/pull/27986 |
| ik mirror fork | same idea in ik_llama | 2S Xeon 8260 Qwen3.5-122B: 1S 7.75, distribute 6.64, row-split TP 7.05, **mirror 12.60 t/s**; PP 1.45-1.64x; **KV mirroring worse than weights-only** | none | 4 | https://github.com/ikawrakow/ik_llama.cpp/discussions/2030 , https://github.com/dkoukola/dk_llama.cpp |
| Consecutive-per-node thread→row assignment | assign row ranges so each node's threads always touch the same rows → first-touch makes MoE effectively TP w/o copies | (comment by jukofyork, no numbers) | none | 4 (zero-RAM-cost locality, needs stable partition + `--no-mmap` first-touch by worker threads) | https://github.com/ggml-org/llama.cpp/pull/27986 |
| Per-expert TP slicing (KT style) | slice each expert across sockets; reduce per MoE layer | 1.63x 2S | none | **5** (only way to keep GLM-5.3 local w/o replication) | KT paper above |
| Megatron column split > row-owned split | column-split avoids per-op reductions; fewer, balanced waits | **1.5-2.1x vs ik_llama** on 2S/4-node Xeon (ternary); barrier waits = 20-48% of token time, mostly slow-thread imbalance | none | **5** | https://arxiv.org/abs/2610.28620 |
| Non-temporal stores in cross-socket all-reduce | reduce writes result into all 4 node copies; NT store kills RFO on 3 remote lines; sfence before barrier | 4S Gold 6242: spec cycle −5..−9%, decode +5-10%, PP +10-13% (Qwen MoE); GLM-5.3-Flash +2%; bit-exact | none | 4 (SNB has `movntps`/`vmovntps`) | https://github.com/InfoSystemic/duck-duck-llama/blob/main/benchmarks/numa-reduce-nontemporal-stores.md |
| Dissemination barrier | swap central barrier for dissemination | +1.1-1.6% decode (4S) | none | 3 (bigger on SNB: slower QPI coherence) | duck-duck-llama docs/case-studies/numa-and-bandwidth.md |
| Rank-per-socket processes + shm collectives | xFT/SGLang/vLLM pattern; isolates allocators + OS scheduling per node | see engines | none | 3 | above |
| Interleave all | `numactl --interleave=all` | ik got 78% of 138.9 GB/s interleaved vs 360 local on 4S Cascade Lake | none | 1 (QPI ring caps it) | duck-duck-llama kernel-efficiency-ceiling.md |

## 3. Low-bit compute without int SIMD multipliers

| Idea | What | Measured gain + HW | Quality | Fit | Source |
|---|---|---|---|---|---|
| T-MAC | bit-serial decomposition A·W = Σ 2^i A·W_i; per 4-act group build 16-entry table (adds only); `pshufb` lookups; int8 table quant; mirror-consolidation (store half table) | up to 4x tput vs llama.cpp; single-thread mpGEMV 11.2/5.8/4.7/3.1x at 1/2/3/4 bit; x86 tested only on i5-1035G7 AVX2 | lossless (table int8 ≈ negligible); optional `avg_epu8` fast aggregation: PPL +0.4 | **4** at ≤3 bit: core op is 128-bit pshufb (SSSE3) — AVX2 only duplicates table into 2 lanes. At 4 bit ≈ par w/ multiply | https://arxiv.org/abs/2407.00088 |
| bitnet.cpp TL1/TL2 / I2_S | ternary LUT kernels (2 or 3 weights → 4/5-bit index) vs MAD kernel | x86 2.37-6.17x vs F16; **on x86 the MAD kernel I2_S is primary** | lossless (ternary model only) | 1 (needs ternary model) | https://arxiv.org/abs/2410.16144 |
| Vec-LUT | one table shared across N parallel tokens (1→N lookup), LUT-centric layout | prefill 4.2x, parallel decode 3.0x vs llama.cpp (Graviton3, 1-2 bit) | — | 3 (for PP/spec-verify at ≤2 bit) | https://arxiv.org/abs/2512.06443 , https://github.com/OpenBitSys/vlut.cpp |
| LUT-GEMM / BiQGEMM | BCQ (sum of scaled binary planes) + LUT of partial sums | GPU-focused | BCQ quality < modern quants | 2 | https://arxiv.org/abs/2206.09557 |
| DeepGEMM (LUT) | precomputed weight×act products in LUT, 2-bit | 1.74x vs 8-bit QNNPACK on x86 | — | 3 (evidence LUT beats multiply at 2 bit on plain SIMD) | https://arxiv.org/abs/2304.09049 |
| FairyFuse | ternary masked add/sub (AVX-512) | 29.6x kernel, 1.24x vs Q4_K_M e2e | needs ternary model | 1 | https://arxiv.org/abs/2604.20913 |
| AQLM | additive VQ, 2^16x8 codebooks | slow: **1 MiB codebook thrashes cache** | best 2-bit quality class | 1 | https://arxiv.org/html/2406.11235v3 |
| QuIP#/QTIP (trellis) | incoherence + E8 lattice / bitshift trellis w/ computed Gaussian codes (2 KiB) | GPU parity w/ QuIP#; ik's KT trellis on CPU was slow, PP fixed 57→135 t/s (IQ2_KT); AVX-512 TG +88-108% w/ 512 KB LUTs | best-in-class ≈2-3 bpw | 2 for TG on AVX1 (decode = integer hash+FP per weight → compute-bound w/o AVX2/FMA); 3 if precomputed into LUT | https://github.com/ikawrakow/ik_llama.cpp/pull/482 , https://github.com/ikawrakow/ik_llama.cpp/pull/2724 |
| Bit-plane / any-precision | store weights as separate bit-planes; fetch only top-k planes for lower precision | Any-Precision LLM matches SOTA GEMV; MoBiQuant token-adaptive 2/4/6 bit | lower planes = lower quality on demand | **4** (pairs w/ T-MAC bit-serial; enables gate-weight precision + self-spec, §5) | https://arxiv.org/html/2602.20191v3 , https://raw.githubusercontent.com/mlresearch/v235/main/assets/park24e/park24e.pdf |
| MXFP4 via pshufb | e2m1 values x2 = {0,1,2,3,4,6,8,12} (+sign) are **exact int8** → 16-entry pshufb → int8 dot w/ q8 activations; e8m0 scale = power of 2 | (kernel = IQ4_NL-like) | **0 error** vs native DSV4 checkpoint (re-quant to Q4_K ≈5% weights rounded, IQ2_XXS >30%) | **5** for DSV4 | https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF , https://unsloth.ai/docs/models/deepseek-v4 |

## 4. Decoding-time tricks

| Idea | What | Measured gain + HW | Quality | Fit | Source |
|---|---|---|---|---|---|
| Native MTP spec (DSV4 / GLM-5.3 MTP layer) | model's MTP head drafts 1-2 tokens; verify batched | DSV3: 2nd-token accept 85-90% → 1.8x (GPU). **CPU 4S: GLM-5.3 full 4.69→6.35 t/s (1.35x) at n_max=2; deeper drafts lost** (n=8: 4.34) | lossless | **5** (keep shallow: n=1-2) | https://arxiv.org/pdf/2412.19437 , duck-duck-llama benchmarks/glm53-full-composite-spec-failure.md |
| MoE verify-cost model | verify cost ∝ union of experts across draft tokens: N(1−(1−k/N)^n) under uniform routing; temporal reuse ≈2x-7x chance helps | spec on MoE can be 1.5x **slower** at bad K; best K = staircase fn of acceptance | — | 5 (use to pick K per acceptance online) | https://arxiv.org/abs/2610.34440 , https://arxiv.org/html/2605.00342v1 , https://arxiv.org/abs/2610.38981 |
| MoE-Spec expert budget | cap #unique experts per layer during verify; drop long tail | +10-30% over EAGLE-3 | tunable, small | 4 | https://arxiv.org/abs/2602.16052 |
| Opportunistic Expert Activation | in a batch, reroute tokens' low-score experts onto experts already loaded by others | MoE-layer decode −39% (Qwen3-30B), −15% (Qwen3-235B) @ bs16 | no sig. loss | 4 (apply inside spec-verify batch + multi-agent batch) | https://arxiv.org/abs/2511.02237 |
| N-gram / prompt-lookup / SuffixDecoding | model-free drafts from context or a suffix tree of past outputs | SuffixDecoding up to 3.9x (SWE-Bench/Text-to-SQL), 5.3x multi-agent; vLLM: 1.33-1.39x chat/code vs n-gram 1.11-1.17x | lossless | **5** for agent-swarm traffic (draft costs ≈0 CPU) | https://arxiv.org/abs/2411.04975 , https://www.snowflake.com/en/engineering-blog/suffixdecoding-arctic-inference-vllm/ |
| Self-spec w/ quantized self (QSpec / QuantSpec / BitNest / BS-Spec) | draft = same weights at lower precision (fewer bit-planes / W4A4); verify full | QSpec 1.64x, accept 93-95%; QuantSpec ≈2.5x long ctx; BS-Spec 1.9x (BFP MSB planes) | lossless | 4 (needs bit-plane layout; draft reads ≈½ bytes) | https://arxiv.org/abs/2410.11305 , https://arxiv.org/html/2502.10424v1 , https://arxiv.org/abs/2610.22877 |
| Combining spec types | `ngram-mod,draft-mtp` composite broke every request on 4S server | — | — | warning | duck-duck-llama |
| Static top-k reduction | DSV4 6→5/4, GLM 8→6 | "Don't skip the baseline": static k-reduction ≈ dynamic methods; text k 8→6 <5% drop; 10-50% tput before cliff (DSV3). duck-duck: experts 10→4 only +8% on its sync-bound engine | small-moderate | 3 (gain ∝ routed share of bytes ≈ 35-50%) | https://arxiv.org/abs/2610.28369 , https://arxiv.org/abs/2505.03531 |
| Layer-adaptive k (LExI), BEAM masks, ACE | per-layer / learned / calibration-free skipping | LExI keeps accuracy at lower avg k | small | 3 | https://arxiv.org/abs/2509.02753 , https://arxiv.org/abs/2605.14438 , https://arxiv.org/abs/2609.05228 |
| Activation sparsity (TEAL) | magnitude-prune hidden states; skip matching weight columns | 1.53-1.8x decode at 40-50% sparsity (GPU, dense Llama) | ≈0 at 25%, small at 40% | 3 (needs column-blocked layout; use on attention-out/shared/down where bytes dominate) | https://arxiv.org/abs/2408.14690 |
| Expert routing predictability | next-layer router applied to current hidden ("router lens") recovers ≈83% of next layer's experts; DeepSeek has weakest cross-layer correlation, uses ≈all experts within 64 tokens | prediction saves 12-14% only on slow links; ≈2% w/ batching | — | 2 (use only for SW prefetch of next layer's first rows / hide barrier stalls) | https://arxiv.org/html/2612.13265 , https://arxiv.org/abs/2606.15453 |
| Batching sequences | continuous batching; non-expert bytes amortized | 4S Gold 6242: GLM-5.3 full 6.50 (c=1) → 10.05 agg (c=4); Qwen Flash-Next 5.61→17.5 (c=8) | none | **5** for agent swarm (aggregate tput) | duck-duck-llama benchmarks/concurrent-throughput.md |
| Expert prefetch/caching for L3 | keep hot experts cache-resident | DSV4 expert ≈13 MB @4.25 bpw vs 20 MB L3/socket → no meaningful hit rate | — | 1 | (derived) |

## 5. Quantization w/ cheap decode

| Idea | What | Measured | Quality | Fit | Source |
|---|---|---|---|---|---|
| Keep DSV4 native MXFP4 experts | QAT FP4 experts, zero re-quant error; decode = pshufb LUT → int8 | — | lossless | **5** | https://unsloth.ai/docs/models/deepseek-v4 , https://huggingface.co/intel-ai/DeepSeek-V4-Flash-0731-MXFP4-Mixed-CT-AutoRound |
| Re-quant FP8 non-expert tensors | FP8 e4m3 (no HW on SNB) → Q8_0 (int8 + scale; near-lossless) or Q6/Q5 w/ imatrix | — | Q8 ≈0; Q5/Q6 small | **5** (non-expert = largest bytes/token share) | (derived) |
| Per-tensor mixed allocation (UD / ubergarm recipes) | high bits for attention/shared, low for routed experts | GLM-5.3: Q3_K_M 298 GiB PPL 2.81 vs Q4_K_XL 404 GiB PPL 2.65; ubergarm GLM-5 smol-IQ2_KS 206 GiB | — | 4, but **re-optimize for bytes/token, not file size** (UD keeps attention high = slowest TG) | https://huggingface.co/SixVolts/GLM-5.3-ewaste-edition-GGUF , https://huggingface.co/ubergarm/GLM-5-GGUF , https://unsloth.ai/docs/models/glm-5.3 |
| HOBBIT-style precision by gate score | high-gate experts in high precision, mid-gate low precision, lowest skipped | 9.93x (offload); accuracy preserved | small | **4** on CPU (cuts routed bytes, see unconventional #3) | https://arxiv.org/pdf/2411.01433 |
| REAP expert pruning | one-shot prune 25-50% experts by router-weighted activation | GLM-4.5-Air 25%: within 1 pt; 50%: 94.1% of baseline; 7 models to 1T | moderate at 50% | 3 (cuts RAM only, not bytes/tok → enables replication for GLM-5.3) | https://www.cerebras.ai/blog/reap , https://arxiv.org/abs/2510.13999 |
| NVFP4 | E2M1 + FP8 (E4M3) scale per 16 | — | ≈ MXFP4 | 3 (FP8 scale → needs LUT/convert; MXFP4's power-of-2 scale is cheaper) | https://huggingface.co/auroter/DeepSeek-V4-Flash-0731-NVFP4 |
| Engram tables (V4.1) | 768M hashed rows, sparse lookup few rows/token | MXFP4 cuts 202.8→104 GB | small | 4: keep **one** copy, interleaved; capacity not BW problem | https://docs.vllm.ai/en/latest/features/engram/ , https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4 |

Which formats need multiply vs LUT (on SSE/AVX1):
- LUT-friendly (pshufb 16-entry → int8, then pmaddubsw/pmaddwd or adds): MXFP4, IQ4_NL/IQ4_XS-like non-uniform 4-bit, any ≤4-bit codebook of 16 values, T-MAC bit-planes (1-4 bit).
- Plain multiply after shift/mask: Q4_0/Q8_0/Q5/Q6 k-quants (int unpack + pmaddubsw).
- Bad on AVX1: trellis (per-weight hash + float), large VQ codebooks (AQLM), FP8/BF16/F16 without F16C (needs integer shift tricks or 256-entry gather LUTs).

## 6. Ranked top 15 for the target

TG/PP impact = expected multiplier vs a straightforward NUMA-oblivious AVX1 llama.cpp-style port (≈, compounding not guaranteed).

| # | Idea | TG impact | PP impact | Why for this box |
|---|---|---|---|---|
| 1 | NUMA locality first: 4x weight mirror for DSV4 Flash (fits 1 TB); per-expert TP slicing (KT/Megatron column split) for GLM-5.3 / V4.1; mirror only small non-expert tensors | **2-3x** (QPI ring makes remote ≥2x worse than 2S cases) | 1.5-2.3x | 4S Haswell-EX NUMA-TP 2.27x; 2S mirror 1.5-2.1x; 4S TP 7.7x on 1T model |
| 2 | Cut cross-socket syncs to ≈2 per layer (fused per-layer kernels, per-node spin barriers, hierarchical/dissemination barrier, NT-store reduce) | 1.3-2x (attacks the ≈92 ms/token residual) | 1.1x | barrier waits 20-48% of token time; NT reduce +5-10% |
| 3 | Bytes/token-optimized bit allocation: re-quant non-expert FP8 → Q8_0/Q6 w/ imatrix; keep DSV4 MXFP4 experts native | 1.2-1.5x | 1.1x | attention/shared dominate bytes; MXFP4 = 0 error |
| 4 | Shallow native MTP spec (n=1-2), adaptive K from acceptance + expert-union cost model | 1.25-1.4x | — | measured 1.35x on 4S CPU GLM-5.3 |
| 5 | Model-free drafting (SuffixDecoding tree shared across swarm agents + prompt lookup), stacked on MTP as separate per-request choice | 1.2-3x on agentic/code; ≈1x prose | — | draft costs ≈0; agent traffic repetitive |
| 6 | Prefix/KV cache persistence (RAM, 1 TB) across agent sessions; DSV4 compressed KV is tiny | — | **avoid 50-95% of PP** on shared prompts | PP is compute-capped on AVX1 |
| 7 | Continuous batching of many agent streams + Opportunistic Expert Activation | per-stream ≈1x, **aggregate 2-3x** | — | 4S measured 1.5-3x aggregate |
| 8 | MXFP4/IQ4_NL-style pshufb→int8 kernels (SSSE3 128-bit) tuned to SNB ports; HT for latency hiding | 1.2-2x vs naive (TG near compute/BW balance on AVX1) | 1.2x | ik showed 78% vs 33% BW extraction gap = kernels |
| 9 | PP: dequant expert tile once → FP32 (or int8) tile, AVX1 mul+add register-blocked GEMM over all tokens routed to that expert (tinyBLAS style), NUMA-TP for prefill | — | 1.5-3x | tinyBLAS supports plain AVX for F32; NUMA-Torch 4S 2.27x |
| 10 | T-MAC bit-serial LUT kernels for ≤3-bit experts (GLM-5.3 at 2.5-3 bpw), table built once per layer input and shared by all top-k experts' gate/up + shared expert | 1.3-2x for low-bit tensors | 1.2x (Vec-LUT-style shared tables for batches) | LUT beats multiply at ≤3 bit; core is 128-bit pshufb |
| 11 | Static top-k reduction (DSV4 6→5, GLM 8→6/7) or LExI per-layer k, quality-gated | 1.1-1.2x | 1.1-1.25x | routed share of bytes ≈35-50% |
| 12 | Gate-score-dependent expert precision (HOBBIT on CPU) via bit-plane storage | 1.1-1.25x | 1.1x | lowest-gate experts read 2 of 4 planes |
| 13 | MoE-Spec expert budget in verify batches | +10-30% on top of #4/#5 | — | keeps union small |
| 14 | REAP-prune GLM-5.3 25% to allow 2x replication (or larger quant in same RAM) | 1.1-1.3x (via locality / quality headroom) | 1.1x | capacity is the binding constraint for GLM |
| 15 | TEAL-style activation sparsity on attention-out / shared / down projections (column-blocked layout) | 1.1-1.3x | ≈1x | non-expert tensors read every token |

## 7. Unconventional ideas worth prototyping (nobody ships these yet, as far as found)

1. **Two-budget quant solver.** Allocate per-tensor bits to minimize KLD subject to (a) bytes read per token (TG) and (b) per-node RAM (decides 4x/2x/1x replication). Shipping recipes optimize file size only. Oracle: KLD vs reference logits → fits the DeepSeek agent capacity for search.
2. **Replication tiers by read frequency.** Mirror on all 4 nodes: attention, shared expert, dense layers, embeddings rows used often, and the top-X% hottest routed experts. TP-slice the rest. Engram tables stay single-copy. Coverage data from PR 27986 (95% mirrored → +70%, 67% → +17%) says the hot set must be large, so measure per model.
3. **Bit-plane expert storage → three wins from one layout.** (a) gate-score precision: top-gate experts read 4 planes, low-gate read 2; (b) BS-Spec/QSpec-style self-draft reading only MSB planes (≈½ bytes, 93-95% acceptance class); (c) T-MAC bit-serial kernels consume planes directly. Nobody combines these on CPU MoE.
4. **Socket-pipelined multi-agent serving.** For swarm batch ≥4: pipeline parallel across sockets (socket s owns layers s/4). No replication, no per-layer reduce, each socket streams only its 1/4 of weights. Bad for 1 stream, good aggregate. Can switch dynamically between TP (latency mode) and PP (throughput mode) since 1 TB holds both layouts for DSV4 Flash.
5. **Expert-union-aware drafting.** Pick draft branch / K by expected new expert bytes (EcoSpec-like) using the cheap "router lens" (next layer's router on current hidden ≈83% recall) to estimate verify cost before verifying.
6. **Cross-agent suffix tree.** One SuffixDecoding tree shared by all swarm agents (same repo, same tools, same JSON schemas) → high acceptance with 0 model cost. Pairs with #4 batching.
7. **Reduce-free attention head placement.** Assign attention heads per socket and keep each socket's KV for its heads local (no KV mirror; ik thread found KV mirror worse). Only the attn-out projection needs a reduce, which merges into the MoE input reduce → 1 sync point per layer instead of 2.
8. **Defer low-gate experts across the layer barrier (CPU-only Expert Deferral).** Compute rank-k..K experts of layer L concurrently with attention of L+1 on idle threads; KT reports <0.5% accuracy Δ. This fills barrier idle on a 32-core box.
9. **LUT for FP8→int8 re-encoding at load + int8 activations everywhere.** Avoid FP16/BF16 entirely (no F16C). Store activations as q8 with per-32 scales. All tensor cores run pmaddubsw/pmaddwd or pshufb paths. Check one SSE int pipeline vs the 256-bit FP mul+add pipe with uiCA.
10. **Correctness oracle per kernel/split.** duck-duck-llama's tensor split ran faster and silently emitted garbage. Every kernel variant search needs a KLD/top-1 gate, not tok/s only. Cheap DeepSeek agents can run it automatically.

## 8. Negative results / avoid

- `--numa distribute` on 2S was **slower than 1 socket** (6.64 vs 7.75 t/s). Interleave is capped by the interconnect. On a 4S QPI ring it's worse.
- Replicating KV per node is worse than mirroring weights only.
- Deep or tree drafts on MoE cost more than they return: GLM-5.3 at n=8 was slower than no speculation. Tree verification blows up the expert union.
- AQLM: the 1 MiB codebook doesn't fit in cache. Trellis/QTIP decode is compute-heavy without AVX2/FMA.
- PowerInfer-style neuron sparsity needs ReLU models. DSV4/GLM use SwiGLU.
- L3 expert caching doesn't work: one expert ≈13 MB vs 20 MB L3.
- Expert prediction/prefetch gains are ≈2% once batched.
- Fusing the expert matmuls alone didn't fix decode overhead on the 4S engine: cutting experts 60% gave +8%. Profile per-op first.
- Every engine here except design ideas needs AVX2+ (OpenVINO 2026, KT, SGLang AMX, xFT, vLLM CPU, tinyBLAS quant paths). Nothing runs on the target off the shelf.
- Measure on a quiet host. Contention moved 4S results by up to 81%, and ±15% is normal per-run spread.
