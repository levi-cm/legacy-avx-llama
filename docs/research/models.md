# Target models: DeepSeek-V4.1-Flash-1017 and GLM-5.3, architecture and CPU-inference facts

Research date: 2026-12-10.

Tags:
- **[verified]**: read directly from config.json, safetensors headers, a model card, a tech report or a PR.
- **[inferred]**: my own arithmetic from verified shapes, or a third-party claim I could not confirm.

Notation:
- M = 10^6 params, B = 10^9 params.
- MB and GB are decimal.
- "bpw" = bits per weight, including quantization scales.

Main sources:
- **DS-cfg**: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json
- **DS-rep**: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
- **DS-hdr**: safetensors headers of the 1017 repo, read with HTTP range requests (48 shards, 510.3 GB). https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main
- **GLM-cfg**: https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json
- **GLM-hdr**: safetensors headers of zai-org/GLM-5.3 (141 shards, 755.7 GB). https://huggingface.co/zai-org/GLM-5.3/tree/main
- **GLM-tf**: https://huggingface.co/docs/transformers/main/en/model_doc/glm_moe_dsa

---

## 1. DeepSeek-V4.1-Flash-1017

### 1.1 Identity

- **What "1017" means:** it is the release date, 2026-10-17. 1017 is a post-training refresh of V4.1-Flash. Its config.json is byte-identical to V4.1-Flash's. [verified, DS-cfg vs https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json]
- **Architecture name:** `DeepseekV41ForCausalLM`, model_type `deepseek_v41`. [verified, DS-cfg]
- **Multimodal:** it includes a 32-layer, 1024-d ViT. [verified, DS-cfg]
- **Parameter counts:** 552B backbone + 196B Engram memory. Active params per token: 8B in prefill, 16B in decode. Trained on 45T tokens. [verified, DS-rep]
- **License:** MIT. [verified, DS model card]

### 1.2 Architecture

| item | value | tag / source |
|---|---|---|
| layers | 40 (20 "encoder" + 20 "decoder", CED = Causal Encoder-Decoder). All 40 are MoE, none dense. | [verified] DS-cfg, DS-rep |
| hidden / vocab | 5120 / 129,280 | [verified] DS-cfg |
| MoE | 384 routed + 1 shared expert, top-6, moe_inter 2304 | [verified] DS-cfg |
| router | `sqrtsoftplus` scoring, `noaux_tc`, norm_topk, routed_scaling 1.5, swiglu_limit 10. Gate is BF16 [384,5120] with **two** F32 biases (`bias`, `bias_vl`, one for text and one for vision tokens). | [verified] DS-cfg, DS-hdr |
| residual | mHC (hyper-connections): hc_mult 4, 20 Sinkhorn iterations. Per layer `hc_attn_fn` and `hc_ffn_fn` are F32 [24,20480] each, 3.9 MB/layer. | [verified] DS-cfg, DS-hdr |
| attention | "CSA2": a single 512-d latent KV head (K=V, 64-d RoPE part). Q is low-rank: q_lora 1280 → 64 heads × 512. Output is low-rank and grouped: o_lora 1024 × 8 groups. | [verified] DS-cfg, DS-hdr |
| attention modes | SWA window 128 on every layer, plus compressed global KV. compress_ratio is 0 on layers 0–1, 2 on layers 2–19 and 1 on layers 20–39. | [verified] DS-cfg |
| KV sharing | Only 4 layers produce global KV (`kv_source_layers` [2,8,14,20]); the rest reuse it. Encoder: 3 groups of (1 Full + 5 Reuse). Decoder: 5 groups of 4, i.e. (Full + 3 Reuse), then 4 × (Reindex + 3 Reuse). | [verified] DS-cfg, DS-rep |
| decoder KV source | Decoder global KV is projected from the encoder output, so prefill runs only the encoder over the whole prompt; the decoder replays the last 128 tokens ("SWA Bounded Replay"). Prefill cost ≈ O(NL/2). | [verified] DS-rep |
| sparse indexer | Hierarchical indexer: 32 heads × 128-d, top-k 512. Index sources [2,8,14,20,24,28,32,36]. Candidate pool from layer 20: 2048 blocks × 8 = 16,384 positions. | [verified] DS-cfg |
| context | RoPE theta 1e4 with YaRN ×16 from an original 65,536 → 1,048,576 max. Compressed RoPE theta 1.6e5. | [verified] DS-cfg |
| Engram | n-gram hash memory on layers [1,14]. 2 tables of 384.0M rows × 256 B (FP8): 196.6 GB, plus 6.1 GB of scales. n-gram orders 2–4, 8 heads × 256-d. Row addresses are deterministic from the token ids, so rows can be prefetched. | [verified] DS-cfg, DS-hdr, DS-rep |
| MTP / spec decoding | "DSpark": 3 stages (num_nextn 3), each with its own small MoE (128 experts, top-3). block_size 5 drafts in one pass, a Markov head (rank 256) and a confidence head that sets how many tokens are verified. Unsloth reports 1.3–1.5× decode speed-up. | [verified] DS-cfg, DS-rep; speed-up claim from https://unsloth.ai/docs/models/deepseek-v4.1-flash |
| native dtype | Attention, shared expert and Engram: FP8 E4M3 with 32×32 blocks and ue8m0 scales. Routed experts: **MXFP4** (packed I8 + E8M0 scale per 32). Embedding, head, gate and compressor: BF16. | [verified] DS-cfg `quantization_config`, DS-hdr |
| QAT | Main KV is FP4 (QAT in post-training). The indexer uses MXFP4 QAT. FP4 routed experts are shipped natively, but the report does not state expert QAT explicitly. | [verified] KV/indexer, DS-rep; experts [inferred] |

### 1.3 Weight shapes (safetensors headers) [verified, DS-hdr]

| tensor (per layer unless noted) | shape | dtype | params |
|---|---|---|---|
| wq_a | [1280,5120] | FP8 | 6.55M |
| wq_b | [32768,1280] | FP8 | 41.9M |
| wkv | [512,5120] | FP8 | 2.62M |
| wo_a (8 groups, block-diagonal) | [8192,4096] | FP8 | 33.6M |
| wo_b | [5120,8192] | FP8 | 41.9M |
| **attention total** | | | **126.6M** |
| shared expert w1/w3/w2 | 3 × [2304,5120] | FP8 | 35.4M |
| routed expert w1, w3 | [2304,2560] I8 each (4-bit packed) | MXFP4 | 11.8M each |
| routed expert w2 | [5120,1152] I8 (4-bit packed) | MXFP4 | 11.8M |
| indexer wq_b (8 layers) | [4096,1280] | FP8 | 5.2M |
| indexer wk (4 layers) | [128,512] | BF16 | 0.07M |
| compressor wkv + wgate (4 layers) | 2 × [512,5120] | BF16 | 5.2M |
| engram.wkv (layers 1 and 14) | [25600,6144] | FP8 | 157M |
| embed / head (once each) | [129280,5120] | BF16 | 662M each, 1.32 GB each |

### 1.4 Decode bytes per token (weights read per generated token) [inferred from 1.3]

Per-token counts:
- Active: 40 × (attention 126.6M + shared 35.4M + 6 routed × 35.4M) + Engram wkv 0.31B + head 0.66B ≈ **16.0B**. This matches the report's 16B. [inferred; matches DS-rep]
- Plus ~7.8 MB/layer of non-matmul reads: the gate (BF16) and mHC (F32). That is ~0.31 GB/token at any quant, unless requantized.

| component | params / token | native | uniform Q8_0 (8.5 bpw) | uniform Q4_K (4.5 bpw) | 2.5 bpw (IQ2-class) |
|---|---|---|---|---|---|
| attention, per layer | 126.6M | 127 MB (FP8) | 134.5 MB | 71.2 MB | 39.6 MB |
| shared expert, per layer | 35.4M | 35.5 MB (FP8) | 37.6 MB | 19.9 MB | 11.1 MB |
| routed experts (6 of 384), per layer | 212.3M | 112.8 MB (MXFP4, 4.25 bpw) | 225.6 MB | 119.4 MB | 66.4 MB |
| gate + mHC, per layer | — | 7.8 MB | 7.8 MB | 7.8 MB | 7.8 MB |
| **per layer** | 374M | 283 MB | 405 MB | 218 MB | 125 MB |
| × 40 layers | 15.0B | 11.3 GB | 16.2 GB | 8.7 GB | 5.0 GB |
| head (embed lookup ≈ 0) | 662M | 1.32 GB (BF16) | 0.70 GB | 0.54 GB (Q6_K) | 0.37 GB |
| Engram wkv (2 layers) | 314M | 0.31 GB | 0.33 GB | 0.18 GB | 0.10 GB |
| Engram table rows | 48 rows × 256 B | ~12 KB, **random access** | same | same | same |
| **total / token** | 16.0B | **≈ 13.0 GB** | **≈ 17.3 GB** | **≈ 9.5 GB** | **≈ 5.5 GB** |

Realistic mixed quants:

| attention + shared | routed experts | total / token |
|---|---|---|
| Q8 | native MXFP4 | ≈ 12.6 GB |
| Q8 | 2.5 bpw | ≈ 10.7 GB |
| Q4 | 2.5 bpw | ≈ 7.2 GB |

Note: attention + shared expert make up ~45% of the bytes even at Q8. This is unusual for an MoE, and it means quantizing attention matters for this model. [inferred]

The 48 Engram rows per token also appear in https://aliteq.com/how-to-run-deepseek-v4-flash-locally-hardware [inferred, third-party].

### 1.5 KV cache per token

| part | native (report) | F16 cache (generic engine) | tag |
|---|---|---|---|
| main global KV: 2.5 latents/token (3 ratio-2 sources + 1 ratio-1 source) × 512 | 720 B (FP4 E2M1, plus an E4M3 scale per 16 channels) | 2,560 B | [inferred]; total checked against DS-rep |
| index K: 2.5 × 128 | 170 B (MXFP4) | 640 B | [inferred] |
| **global total** | **890 B/token** (≈ ¼ of V4-Flash) | ≈ 3.2 KB/token | [verified] DS-rep |
| SWA ring: 40 layers × 128 × 512 | ≈ 2.6 MB **per sequence, constant** (FP8) | 5.2 MB | [inferred] |
| at 1M context | ≈ 0.9 GB | ≈ 3.3 GB | [inferred] |

Decode attention cost:
- Decode FLOPs rise only ~¼ from 4K to 1M context. [verified, DS-rep]
- At 128K context, the layer-2 Full indexer scans L/2 positions: ≈ 4.4 MB of index-K and ≈ 0.5 GFLOP per token. Later indexers stay inside the 16K-position candidate pool. Sparse attention reads only tens of KB per layer. [inferred]

### 1.6 Engine support

| engine | status | source |
|---|---|---|
| llama.cpp mainline | PR #31086 "model: DSV4.1 flash" merged 2026-10-25. It converts the Engram table to BF16 (≈393 GB). The sparse path is behind the `LLAMA_DSV41_SPARSE` env var; the lightning-indexer cache is still allocated with 0 layers. Follow-up #31185 adds `--ple` to load an external Engram table (build b12233+). **b12233+ silently misreads MXFP8 Engram tables as F8_E4M3** and produces bad output. [verified] | https://github.com/ggml-org/llama.cpp/pull/31086 , https://github.com/ggml-org/llama.cpp/pull/31185 , https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF |
| llama.cpp, earlier PRs | #30817 (Unsloth/danielhanchen, closed unmerged, still used by community GGUFs). #28696 (convert only). unslothai/llama.cpp #285 and #298. [verified] | https://github.com/ggml-org/llama.cpp/pull/30817 |
| ik_llama.cpp | **No support.** PR #2449 was a draft, self-described "AI slop", closed 2026-09-15. It had CSA2, a Q8_0 Engram gathered via mmap, and an expert cache. [verified] | https://github.com/ikawrakow/ik_llama.cpp/pull/2449 |
| Unsloth GGUF sizes, backbone only | UD-IQ1_S 233.0 · IQ1_M 250.4 · IQ2_XXS 300.5 · Q2_K_XL 334.8 · IQ3_XXS 394.7 · IQ3_S 423.6 · Q3_K_XL 485.1 · Q4_K_XL 500.7 · Q8_K_XL 508.4 GB, plus a ~1 GB mmproj. [verified] | https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF |
| Unsloth Engram table | MXFP8 202.8 GB (lossless) · Q6_K 161.3 · Q5_K 135.2 · IQ4_NL 110.6 GB. Recommended flags: `--load-mode mmap --lazy-mode on -ot per_layer_token_embd.weight=CPU`. [verified] | same + https://unsloth.ai/docs/models/deepseek-v4.1-flash |
| Unsloth Engram MXFP8 on disk (task 005, verified from the header only) | 1 tensor, `per_layer_token_embd.weight`, GGUF v3, dims 256 x 768,022,850, **declared type 43 = F8_E4M3**, no companion scale tensor, no metadata key about the format; data section = 768,022,850 x 264 bytes = 8 x (1 E8M0 byte + 32 E4M3) per row, i.e. 33 bytes per 32 values. Reading it as F8_E4M3 uses a 256-byte row stride over 264-byte rows. On base 39e0748 the F8_E4M3 label also trips the FP8 scale requirement (`... requires a weight scale`), so the lossless table cannot be loaded at all. | https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/blob/main/engram/DeepSeek-V4.1-Flash-1017-engram-MXFP8.gguf_file (HTTP range requests 0-4095 and 192-1352255) |
| DSpark drafter GGUF | 7.98 GB in Q8_0 (MXFP4 experts passed through), arch `dflash`. Flags: `--spec-type draft-dspark --spec-draft-n-max 3` (maximum 5). [verified] | same |
| NVIDIA NVFP4 | Only the experts are quantized; attention, shared expert, head and MTP stay as-is. [verified] | https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 |

### 1.7 Benchmarks (no CPU-only DS-V4.1 number has hardware fully specified)

| setup | quant | PP t/s | TG t/s | source / tag |
|---|---|---|---|---|
| **CPU only**: "192-core server, 64 threads". CPU model and RAM not stated; machine shared with a GPU training job ("a floor"). llama.cpp PR #30817. | Mix-256G (≈235.8 GB ≈ 3.4 bpw) + 110.6 GB Engram on NVMe | ~52 | ~10 | https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF [verified as claimed; hardware unknown] |
| R9700 + RTX 5060 + 128 GB RAM, llama.cpp #31086 | — | 31.3 (8318-token prompt) | 6.55 | PR #31086 [verified] |
| RTX 3090 + 3 × 128 GB DDR4-2933 LRDIMM, ik PR #2449 | Q4_K_M, 414 GiB | 29 warm (74 peak) | 8.1 warm (10.15 peak) | PR #2449 [verified]. The author calls decode "CPU-GEMV-bound (~12 GB/s effective host BW)". |
| 1× / 2× H200, PR #30817 | Mix-128G / Mix-256G | ~110 | ~84 / ~70 | orcarouter card [verified as claimed] |

### 1.8 Routing statistics

- No expert-frequency or locality data has been published: not in the report, the model card or the llama.cpp/ik threads. [verified absence, as of 2026-12-10]
- Known only from the config: separate aux-loss-free biases for text and vision (`bias` and `bias_vl`), so routing differs by modality. [verified, DS-cfg/DS-rep]
- Expert-reuse and hot-expert behaviour would have to be measured. [inferred]

---

## 2. GLM-5.3

### 2.1 Identity

- **Release:** zai-org/GLM-5.3, weights released 2026-08-14, about 2 weeks after the API-only launch. Same base model as GLM-5.2; post-training only. [verified, https://huggingface.co/zai-org/GLM-5.3 , https://inferencex.semianalysis.com/model/glm-5-3]
- **Lineage:**
  - GLM-5: 744B total / 40B active, DSA, 200K context. Paper: https://arxiv.org/abs/2602.15763
  - GLM-5.2: released 2026-06-16. Adds IndexShare (2.9× fewer FLOPs at 1M context, https://arxiv.org/abs/2603.12201) and +20% MTP acceptance.
  - [verified]
- **Size:** HF lists 753.3B params (751.2B F8_E4M3 + 2.10B BF16). [verified, model card]
- **Sibling:** GLM-5.3-Flash (320B-A18B, hybrid linear attention + mHC, arch `glm5next`, llama.cpp PR #27754 pending) is not covered here. [verified]

### 2.2 Architecture

| item | value | tag / source |
|---|---|---|
| arch | `GlmMoeDsaForCausalLM` (`glm_moe_dsa`) | [verified] GLM-cfg, GLM-tf |
| layers | 78 = 3 dense (FFN inter 12288) + 75 MoE. Plus 1 MTP layer (#78). | [verified] GLM-cfg |
| hidden / vocab | 6144 / 154,880 | [verified] GLM-cfg |
| MoE | 256 routed + 1 shared expert, top-8, moe_inter 2048 | [verified] GLM-cfg |
| router | sigmoid, `noaux_tc`, n_group 1 / topk_group 1 (no group limit), routed_scaling 2.5, norm_topk. Gate is BF16 [256,6144] with an F32 correction bias. | [verified] GLM-cfg, GLM-hdr |
| attention | MLA, 64 heads. q_lora 2048, kv_lora 512. qk = 192 nope + 64 rope (head dim 256). v_head 256. | [verified] GLM-cfg |
| sparse attention | DSA lightning indexer: 32 heads × 128-d, top-k 2048. **IndexShare**: `index_topk_freq` 4, skip_offset 3. 21 layers run the indexer ([0,1,2,6,10,…,74]); 57 layers reuse its top-k. MTP also reuses it. | [verified] GLM-cfg |
| context | RoPE interleaved, theta 8e6, no YaRN; max 1,048,576 | [verified] GLM-cfg |
| MTP | 1 layer (`num_nextn_predict_layers` 1), eh_proj [6144,12288]. ik_llama reports 98.3% acceptance with `n_max=4`. | [verified] GLM-cfg; acceptance from https://huggingface.co/sokann/GLM-5.2-GGUF-2.244bpw (GLM-5.2) |
| native dtype | FP8 E4M3 with 128×128 block scales, dynamic activation quantization. Embed, head, gate and indexer weights_proj are BF16. | [verified] GLM-cfg, GLM-hdr |
| QAT | Nothing published for weights; FP8 is the training-native format. | [inferred] |

### 2.3 Weight shapes [verified, GLM-hdr]

| tensor (per layer) | shape | dtype | params |
|---|---|---|---|
| q_a | [2048,6144] | FP8 | 12.6M |
| q_b | [16384,2048] | FP8 | 33.6M |
| kv_a_proj_with_mqa | [576,6144] | FP8 | 3.5M |
| kv_b | [28672,512] | FP8 | 14.7M |
| o_proj | [6144,16384] | FP8 | 100.7M |
| **attention total** | | | **165.0M** |
| indexer wq_b / wk / weights_proj (21 layers + MTP) | [4096,2048] / [128,6144] / [32,6144] | FP8 / FP8 / BF16 | 9.4M |
| dense FFN (3 layers) | 3 × [12288,6144] | FP8 | 226.5M |
| expert (shared or routed) | 3 × [2048,6144] | FP8 | 37.75M |
| embed / lm_head (once each) | [154880,6144] | BF16 | 952M each, 1.9 GB each |

### 2.4 Decode bytes per token [inferred from 2.3]

Active params per token ≈ 12.87B attention + 0.2B indexer + 0.68B dense FFN + 2.83B shared + 22.65B routed + 0.95B head ≈ **40.3B**. This matches the official "~40B active". [inferred; matches GLM-5 paper]

| component | params / token | native FP8 (≈8.03 bpw) | Q8_0 (8.5) | Q4_K (4.5) | 2.5 bpw |
|---|---|---|---|---|---|
| attention, per layer | 165.0M | 165.6 MB | 175.3 MB | 92.8 MB | 51.6 MB |
| shared expert, per MoE layer | 37.75M | 37.9 MB | 40.1 MB | 21.2 MB | 11.8 MB |
| routed experts (8 of 256), per MoE layer | 302.0M | 303 MB | 320.9 MB | 169.9 MB | 94.4 MB |
| gate (BF16), per MoE layer | 1.57M | 3.1 MB | 3.1 MB | 3.1 MB | 3.1 MB |
| **per MoE layer** | 506M | 510 MB | 539 MB | 287 MB | 161 MB |
| × 75 MoE layers | 38.0B | 38.2 GB | 40.5 GB | 21.5 GB | 12.1 GB |
| 3 dense layers (attention + FFN) | 1.17B | 1.18 GB | 1.25 GB | 0.66 GB | 0.37 GB |
| indexers (21 layers) | 0.2B | 0.2 GB | 0.21 GB | 0.11 GB | 0.06 GB |
| lm_head | 952M | 1.90 GB (BF16) | 1.01 GB | 0.78 GB (Q6_K) | 0.78 GB |
| **total / token** | 40.3B | **≈ 41.5 GB** | **≈ 42.9 GB** | **≈ 23.1 GB** | **≈ 13.3 GB** |

Realistic mixes:

| attention / dense / shared | routed experts | total / token |
|---|---|---|
| Q8 | 2.5 bpw | ≈ 25.7 GB |
| Q4 | 2.5 bpw | ≈ 17.2 GB |

The sokann quant (routed IQ2_KT, rest Q6_0) lands at ≈ 19–20 GB/token. [inferred]

### 2.5 KV cache per token

| part | size | tag |
|---|---|---|
| MLA latent: 576 elements × 78 layers | 89.9 KB BF16 / 44.9 KB FP8 per token | [inferred] |
| indexer K: 128 × 21 layers | 5.4 KB BF16 / 2.7 KB FP8 per token | [inferred] |
| at 128K context | ≈ 12.1 GB (BF16) | [inferred] |
| at 1M context | ≈ 94 GB (BF16) | [inferred] |

Decode cost at 128K context [inferred]:
- With DSA, attention reads 2048 selected tokens × 78 layers × 576 × 2 B ≈ **184 MB/token** (~22 GFLOP).
- The indexer scans 128K × 21 layers × 128-d K: **≈ 350 MB/token** at FP8 (~22.5 GFLOP).
- **Without the indexer** (dense fallback), the full KV is read every token: ≈ 11.8 GB/token at 128K. That is about half the Q4 weight traffic.

### 2.6 Engine support

| engine | status | source |
|---|---|---|
| llama.cpp mainline | Arch `glm-dsa`. PR #19460 added it with the indexer unused (dense attention). PR #25407 "GLM 5.2 Indexer support" merged 2026-07-24: CPU works through an unfused fallback, new key `glm-dsa.attention.indexer.types`, PPL 2.4710 → 2.4728, −14–25% PP on 8× 5090. Follow-ups: #24231 (fused op), #25917 (sparse attention), #26474 (wasted shared-layer cache). [verified] | https://github.com/ggml-org/llama.cpp/pull/19460 , https://github.com/ggml-org/llama.cpp/pull/25407 |
| ik_llama.cpp | `-dsa -fidx` (PRs #2045, #2098, #2109), MTP via `--spec-type mtp:n_max=4,p_min=0.5`, `-sm graph`. **Its CPU kernels need AVX2**, so it does not build on the target (see CONTEXT.md). [verified] | https://huggingface.co/sokann/GLM-5.2-GGUF-2.244bpw |
| Unsloth GGUF sizes | UD-IQ1_S 216.7 · IQ1_M 228.5 · IQ2_M 238.6 · Q2_K_XL 253.9 · IQ3_XXS 281.7 · Q3_K_XL 343.0 · IQ4_XS 365.3 · Q4_K_XL 467.3 · Q5_K_XL 562.5 · Q6_K_XL 684.4 · Q8_0 801.4 · BF16 1508 GB. [verified] | https://huggingface.co/unsloth/GLM-5.3-GGUF |

### 2.7 Benchmarks (CPU-only or CPU-heavy)

| model / setup | quant | PP t/s | TG t/s | source / tag |
|---|---|---|---|---|
| GLM-5.2, Dell R740 with 2× Xeon 6248R, pinned to **1 NUMA node** (24 cores, 384 GB), ik_llama.cpp, CPU only | UD-Q2_K_XL | n/a | 4–5.5 with MTP; ~3 at large agent context | https://www.reddit.com/r/LocalLLaMA/comments/1u9jbd4/ via https://gpusmith.com/articles/en/glm-5-2-hardware-requirements [verified as claimed] |
| GLM-5.2, ik_llama.cpp, CPU + CUDA hybrid (hardware not stated) | 2.244 bpw (196.8 GiB) | 230.7 / 221.7 | 11.8 / 18.0 with MTP | https://huggingface.co/sokann/GLM-5.2-GGUF-2.244bpw [verified] |
| GLM-5, EPYC 7552 (48C), 8-ch DDR4-2666, 24 threads, llama.cpp | Q3_K_XL (309 GB) | n/a | ~5.2 | https://openclawdc.com/blog/epyc-server-cpu-inference-moe/ [inferred, self-reported] |
| Reference: DeepSeek-R1 671B Q5_K_S. EPYC 7K62 1S / 8-ch DDR4 vs **2S / 16-ch** | 461.8 GB | n/a | **4.2 (1S) vs 2.9 (2S)**: NUMA penalty | same + https://github.com/ggml-org/llama.cpp/discussions/11765 [inferred] |
| Reference: ik vs mainline on Xeon E5-2683 v4 (Broadwell, AVX2) | — | n/a | 5.05 vs 2.70 | http://aifoss.dev/blog/ik-llamacpp-review-cpu-inference-2026/ (cites ik discussion #164) [inferred] |

### 2.8 Routing statistics

- No published expert-load or locality statistics for GLM-5.x. [verified absence]
- From the config: n_group 1 means no node-limited routing, so all 256 experts are reachable per token. A cross-NUMA expert-sharding scheme cannot rely on group locality. [verified cfg; consequence inferred]

---

## 3. Side by side

| | DS-V4.1-Flash-1017 | GLM-5.3 |
|---|---|---|
| total / active params (decode) | 552B + 196B Engram / 16B | 753B / 40B |
| layers, MoE layout | 40, all MoE: 384 routed (top-6) + 1 shared | 78: 3 dense + 75 MoE, 256 routed (top-8) + 1 shared |
| attention | CSA2 (MQA latent 512, SWA 128, compressed + reused global KV, hierarchical sparse index) | MLA + DSA (top-2048), IndexShare ×4 |
| spec decoding | DSpark: 3 stages, 5 drafts | MTP, 1 layer |
| native weights | FP8 32×32 blocks + MXFP4 experts | FP8 128×128 blocks |
| weight bytes / token at Q4-class (≈4.5 bpw) | ≈ 9.5 GB | ≈ 23.1 GB |
| weight bytes / token, Q4 non-expert + 2.5 bpw routed | ≈ 7.2 GB | ≈ 17.2 GB |
| KV per token | 890 B native (≈ 3.2 KB in F16) + 2.6 MB SWA ring | 90 KB BF16 |
| llama.cpp | merged (#31086), young, sparse path behind an env var | mature (`glm-dsa` + indexer) |
| ik_llama.cpp | none | full (DSA, MTP), but AVX2-only |

All figures from §1–2.

## 4. Implications for a CPU engine on the target (4× E5-4650, AVX only, 1 TB DDR3, 4 NUMA nodes)

1. **Bandwidth ceiling for TG** [inferred]. Assuming ~120 GB/s usable out of 204.8 theoretical, and only with NUMA-local reads:
   - DS-V4.1 at Q4 non-expert / 2.5 bpw experts (~7.2 GB/token): ≈ 16 t/s. Q8 non-expert (~10.7 GB): ≈ 11 t/s.
   - GLM-5.3 at the same mix (~17.2 GB): ≈ 7 t/s. Q4 (~23 GB): ≈ 5 t/s.
   - Cross-socket traffic roughly halves these: compare the R1 1S vs 2S result in §2.7.
2. **DS-V4.1 is the better fit** at 16B active vs 40B. Its KV is tiny (890 B/token), and CED halves prefill. GLM costs ~2.4× the bytes per token.
3. **Compute, not bandwidth, may bind on this CPU** [inferred].
   - With no AVX2, int8 dot products are 128-bit SSE only, and with no F16C, FP16 conversion is scalar.
   - Without FMA, peak is ~1.4 TFLOP/s FP32 across 32 cores.
   - Kernels must use quant formats with cheap 128-bit int dequant (Q8_0, Q4_0, IQ4_NL-like). FP8 and MXFP4 decode need lookup-table dequant.
   - The ik PR #2449 author already saw decode go "GEMV-bound" at ~12 GB/s effective.
4. **Quantize DS attention aggressively** [inferred]. Attention is 5.06B params (wq_b, wo_a, wo_b) and makes up ~45% of the bytes at Q8, unusual for an MoE. Q4/Q5 attention buys more than squeezing the experts further.
5. **The Engram table fits in RAM** (1 TB). Keep it FP8/MXFP8 (203 GB), not mainline's BF16 (393 GB). Each token reads 48 random 256 B rows, and the addresses are known from token ids ahead of time, so rows can be prefetched and replicated per NUMA node if space allows. Beware the b12233+ MXFP8 misread bug. [verified bug; rest inferred]
6. **Spec decoding is the big multiplier** for batch-1 TG on a bandwidth-bound box. DS: DSpark drafter, 7.98 GB, 1.3–1.5× claimed. GLM: MTP, 98% acceptance at n_max 4, ~1.5× measured by sokann. The verify step must batch the drafted tokens so expert weights are read once. [verified claims; applicability inferred]
7. **NUMA** [inferred]:
   - Shard routed experts across the 4 nodes (384 or 256 experts → 96 or 64 per node). Run each node's experts with local threads, and replicate the small dense parts (DS attention + shared ≈ 3–6 GB at Q4–Q8) per node.
   - Neither router uses group-limited routing (GLM n_group 1; DS noaux_tc), so cross-node all-gather happens every layer.
   - No routing statistics exist for hot-expert placement; build an instrumented run to collect them (§1.8, §2.8).
8. **GLM long context needs the DSA indexer, or attention dominates** [inferred]. The dense fallback reads ≈ 11.8 GB/token of KV at 128K. With the indexer it is ~0.35 GB index-K + 0.18 GB KV, and indexer GEMVs are ~22 GFLOP/token at 128K, which is heavy for an AVX-only box.
9. **Small fixed overheads add up on DS** [inferred]:
   - mHC (F32 [24,20480] × 2 per layer, 20 Sinkhorn iterations per token per layer) plus the BF16 gates add ~0.31 GB/token. Store them as F16/BF16 or Q8, and fuse the Sinkhorn iterations.
   - Quantize both models' BF16 lm_head to Q6/Q8: saves 0.6–1.1 GB/token.
10. **Support risk** [verified status]:
    - DS-V4.1 in mainline llama.cpp is weeks old; the sparse path sits behind an env var and the indexer cache is still unused.
    - The only CPU-only DS-V4.1 number (~10 t/s TG, 64 threads on a "192-core server", Mix-256G) has unknown hardware.
    - GLM in mainline is mature, but ik_llama (the fast DSA/MTP path) needs AVX2 and does not build on the target.
    - So any engine for the target must re-implement the DSA indexer and MTP/DSpark itself, or port them to AVX1.
