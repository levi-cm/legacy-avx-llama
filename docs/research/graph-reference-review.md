# DSV4.1 and GLM-5.3 graphs vs the reference model code (task 077)

Review date 2026-12-11, tree at `b33f564` (+ this task's fix). Everything before this task compared our paths
with each other (fused vs unfused, SNB vs scalar, NUMA on vs off). This review compares the graphs with the
**published reference modeling code**, block by block. It also adds `scripts/graph-ref-check.sh`, a test that
recomputes graph nodes from the reference formulas.

## Sources (code only, no weights; D30)

| tag | source | what was read |
|---|---|---|
| DS-model | https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py | `RMSNorm` L281, `Engram` L328, `precompute_freqs_cis` L369, `apply_rotary_emb` L392, `get_window_topk_idxs` L410, `Compressor` L429, `Indexer` L488, `select_candidate_blocks` L584, `Attention` L614 (fwd L766), `Gate` L794, `Expert` L832, `MoE` L856, `Block` L909 (hc_mixes L950, hc_pre L959, hc_post L964, fwd L970), `Transformer.forward` L1245 |
| DS-kernel | same repo, `inference/kernel.py` | `sparse_attn` L311/L392 (sinks), `hc_split_sinkhorn` L407/L465 |
| DS-engram | same repo, `inference/engram.py` | token map L17, multipliers L64, `EngramLayout` L87, `NgramHashState` L129 |
| DS-cfg | same repo, `config.json`, `inference/config.json` | all hyper-parameters |
| GLM-tf | https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py (main@6984922ed9) | `RMSNorm` L49-62, RoPE L68-111/L215-251, `Indexer` L254-348 (k_norm L281), top-k L157-212, `Attention` L388-536 (scale L437), router L555-593, MoE L636-657 |
| GLM-cfg | https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json, `configuration_glm_moe_dsa.py` | IndexShare rule, all hyper-parameters |
| DS32 | https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py | the DSA indexer GLM derives from |
| vLLM | vllm `model_executor/models/deepseek_v2.py`, `deepseek_mtp.py` (main@99f51c6364) | GLM MTP layer (HF has no MTP) |

The V4.1-Flash and V4.1-Flash-1017 `inference/*.py` files are byte-identical.

## Method (what "tested" means below)

`scripts/graph-ref-check.sh` runs these steps (details in its header):
1. Patch a tiny same-arch GGUF so it uses the real config's metadata: top-3 routing, ×1.5 (DS) / ×2.5 (GLM)
   routed scale, 20 Sinkhorn iterations. Some variants also scale tensors to reach the regimes where a detail
   matters: sharp mHC base, SwiGLU clamp active (~2 000 values clamped per layer), compressed RoPE base
   160000, indexer keys with variance ≪ 1e-6.
2. Run `llama-eval-callback` once per variant with `LLAMA_DEBUG_DUMP_DIR` (1 thread, under SDE `-snb` in the
   gate).
3. Recompute the nodes in float64 from the reference formulas (`scripts/tiny-models/graph-ref-check.py`,
   stdlib only) and compare.

On F32 models the agreement is 3e-7 for everything outside attention, and ≤ 3e-4 for attention, which is the
F16 rounding of the K/V that CPU flash attention reads. Profiles with quantized weights and a q8_0 KV cache
(D26 MXFP4 + Q8_0, GLM Q8_0) agree to ≤ 1.3e-2, which is q8 activation/KV noise. On those profiles every
selection (router top-k, indexer top-k, Engram rows) is still exact.

Decode-sized ubatches (`-ub 8`, `-ub 4`) of the same prompt are compared with a single-ubatch run of the same
model, both with an F32 KV cache. This ties the decode paths to the checked graph: the DSV4.1 sparse gather
path (≤ 32 queries), compressor state restore, Engram history from the cache, and the MXFP4 / Q8_0
GEMV/repack kernels against the prefill GEMM path. Measured: DSV4.1 1.8e-5 (F32 weights) and 0 (D26
weights); GLM 4.7e-6.

GLM with Q8_0 weights is the exception. It is bit-identical for every ubatch ≤ 16 tokens, but `-ub 17` /
`-ub 512` differ from `-ub 4` by 1e-2 at the logits. This is the `GGML_CPU_BATCH_INVARIANT_N = 16` kernel
switch (#27). The first difference is 3e-4 in layer 1's attention output; q8 activation rounding and routing
on the random weights amplify it. Both sides are reference-equivalent: the single-ubatch prefill (51 tokens)
and a single 13-token ubatch (per-column kernels) each pass the reference check at quantization noise
(variants `*-n13`). So this is two roundings of the same formula, not a graph difference.

With the default q8_0 KV cache, decode and prefill each land about 2-3e-2 from the F32-KV result on the tiny
random DSV4.1 model: prefill 2.3e-2, decode (`-ub 4`) 3.3e-2. Decode is 1.5× noisier because the q8_0 FA
decode kernel (#28, as upstream) also rounds Q to q8_0, while the prefill path (#34) keeps Q in fp32. This is
the KV-Q8 loss D8 allows, not a graph difference; it is not compared here.

Each block family also has a **planted fault**: a wrong reference variant that must make the check fail. All
planted faults are caught, except the two listed under "Limits".

## DeepSeek-V4.1 Flash — per block

"tested" = recomputed by graph-ref-check from the reference formula; "covered" = an existing test of this
repo proves equality to a path that is tested.

| block | reference (DS-model unless noted) | ours | verdict | coverage |
|---|---|---|---|---|
| embedding → 4 streams | `embed(ids)`, no scaling; repeat ×4; layer-0 pre_mix = one-hot [1,0,0,0] (L1256-1263, L1162) | `deepseek41.cpp:1042`; layer 0 takes copy 0 (`:1167`) | equal (one-hot sum == copy 0 exactly) | tested |
| mHC mixes | `r = rsqrt(mean(x²) over 4·d + norm_eps)`, `m = (x·fn)·r`; `pre = σ(m·s0+b)+eps`, `post = 2σ(m·s1+b)`, `comb[j,k]=m[8+4j+k]·s2+b`; softmax over k, +eps, col-norm, then (iters-1)×(row, col) (L950, DS-kernel L407-462) | `deepseek4.cpp:356-436`; fused `DSV4_HC_MIX` `ops.cpp:13000-13135` (F32 `hc_fn`), `DSV4_HC_COMB` `ops.cpp:12786-12981`; unfused Sinkhorn `deepseek4.cpp:308-343` | equal; `x`-normalization before the dot instead of after = reassociation; eps added before vs after the 4-term sum = reassociation | tested (fused HC_MIX in F32 models, unfused + fused HC_COMB in the Q8_0 profile) |
| **single-pass mHC** (V4.1 change) | the attention input collapses with the **previous** sublayer's pre (`pre_mix` = last FFN pre, layer 0 one-hot); the FFN input with `attn_pre`; last FFN pre collapses before the head (L970-996, L1271) | `deepseek41.cpp:1163-1187, 1238` | equal | tested (+ planted `no_hc_lag` caught) |
| hc_post | `new[k] = post[k]·f + Σ_j comb[j,k]·R[j]` (L964) | fused `DSV4_HC_POST`; unfused `deepseek4.cpp:438-473` (`comb` ne0 = dst, ne1 = src) | equal | tested |
| q path | `qr = q_norm(wq_a x)`, `q = wq_b qr`, **no per-head q norm** (V4 had one), RoPE on last 64 dims (L766-772) | `deepseek41.cpp:615-620` (V4: `deepseek4.cpp:924` keeps its per-head norm) | equal | tested |
| window KV | `kv = kv_norm(wkv x)`, RoPE last 64 dims, K = V, 1 head (L776) | `deepseek41.cpp:622-624` | equal (reference simulates FP8 storage; we keep F32/q8_0, see "numerics") | tested |
| RoPE | interleaved pairs (complex view), last `rope_head_dim` dims; ratio 0 layers: θ=1e4, no YaRN; compressed layers: θ=160000 + YaRN ×16 (orig 65536, β 32/1); **no mscale** (L369-406) | `ROPE_TYPE_NORM` (`llama-model.cpp:4079`), `ggml_rope_set_offset(n_nope)`, per-layer params `deepseek41.cpp:600-613`; YaRN magnitude cancelled by `dsv4_rope_attn_factor` (`models.h:1332`) | equal; ggml's ramp `1 - clamp((i-low)/(high-low))·ext` with corr dims `floor/ceil(n·ln(n_ctx_orig/(2πβ))/(2 ln θ))` = reference formula | tested for θ and interleave (planted `attn_neox_rope`, `comp_rope_base` caught); YaRN not tested (tiny GGUF has no YaRN) |
| softmax scale, sinks | `head_dim^-0.5`; sink logit only in the denominator (DS-kernel L352-385) | `kq_scale = 1/sqrt(n_embd_head)` (`:597`), FA sinks | equal | tested (planted `attn_no_sink` caught) |
| SWA window | query t sees `max(0,t-127)..t`: 128 incl. itself (L410-426) | `LLAMA_SWA_TYPE_STANDARD`: masked iff `p1-p0 >= n_swa` (`llama-hparams.h:578`) | equal | read only (tiny window 2048 > prompt) |
| compressor | ratio 2: groups of 2 from pos 0, per-channel softmax of `wgate x` over the group, Σ kv·p, `norm`; ratio 1: `norm(wkv x)`; no `ape`, no overlap (L429-485) | `deepseek41.cpp:636-672` (ratio 1: score 0 → p = 1) | equal | tested (planted `comp_no_softmax` caught) |
| compressed rows | RoPE at `j·ratio` (group's first token), visible iff `j < (t+1)//ratio`; window and selected rows concatenated, no dedup (L776-783) | `llama-kv-cache-dsv4.cpp:521-549`; `deepseek41.cpp:666-669, 888, 918` | equal | tested |
| KV / top-k sharing | compressed KV from kv_source layers [2,8,14,20], top-k from the latest index source ≤ layer | `deepseek41.cpp:31-66` (loader), `:684-687, 701` | equal | tested on the tiny layout [kv 1,3 / idx 1,3]; real layout read only |
| indexer score | `k = k_norm(wk(latent))` (un-roped latent), RoPE `k[-64:]` at `j·ratio`; `q = wq_b(qr)`, RoPE last 64; `w = proj(x)·(128^-0.5·32^-0.5)`; `Σ_h relu(q·k)·w` (L488-556) | `deepseek41.cpp:665-666, 713-717`, fused `LIGHTNING_INDEXER` (#16/#50) | equal | tested (planted `idx_no_relu`, `idx_neox_rope`, `idx_no_weight_scale` caught) |
| indexer top-k | `min(512, end_pos//ratio)`, sorted; invalid → −1 (L553-556) | `ggml_top_k(min(n_comp, 512))` `:792`; invalid rows masked by the comp mask; sorted for determinism in the gather path `:839-847` | equal | tested |
| candidate blocks (layer 20 → 24..36) | block max over 8, newest visible block forced to +inf, top 2048 blocks; consumers `-inf` outside (L584-611) | `:757-790`; newest block pinned with +1e30 (`:397-411`, finite so fully masked blocks stay −inf) | equal | **not tested** (tiny model has no candidate source) |
| output | inverse RoPE on `o[-64:]`, groups = consecutive heads, `einsum(o, wo_a[g])`, `wo_b` (L784-791) | `deepseek41.cpp:934-946` | equal | tested |
| router | `s = sqrt(softplus(x·W))` in F32, `topk(s + bias)` (bias_vl for image tokens), `w = s[idx]/(Σ+1e-20)` when topk>1, `×1.5` (L811-829) | `deepseek41.cpp:1192-1212`, `llama-graph.cpp:2466-2575` (`1e-20` at `:2558`); router weight F32 in our GGUFs (`conversion/base.py:1241`) | equal | tested (planted `no_bias_select`, `no_route_scale` caught) |
| hash routing | **none in V4.1** (V4 used `tid2eid` on 3 layers) | deepseek41 graph has no hash path | equal | read |
| experts | `up = clamp(up,±10)`, `gate = min(gate,10)`, `silu(gate)·up`, weight, `w2`; shared expert same clamp, unweighted (L843-853, L891-906) | `ggml_swiglu_clamp` (`vec.cpp:558-564`) via `llama-graph.cpp:2664` (routed), `:2244` (shared); fused MXFP4 gate/up uses the same function (`repack.cpp:5753`) | equal | tested with ~2 000 clamped values/layer (planted `no_clamp` caught); fused #17 path: covered by its 0-ulp test vs unfused |
| Engram hash | token map, cumulative block at sequence start / dead tokens (pad id), `rolling = t0·m0; rolling ^= t_n·m_n`, `col = rolling % prime + offset`, 2-4-grams × 8 heads (DS-engram L129-200) | `deepseek41.cpp:244-282` | equal | tested: exact table rows (planted off-by-one history caught) |
| Engram gate | per stream c: `dot = Σ rms(h_c)·rms(key_c)·w_c / sqrt(d)`, `σ(copysign(sqrt(max(|dot|,1e-6)), dot))`, `h_c += gate·value`, at the start of layers 1 and 14 before `hc_mixes` (L328-365) | `deepseek41.cpp:542-577, 1143-1147` (`q_weight·k_weight` folded into `engram_gate` by the converter) | equal | tested |
| final | `hc_pre(h, last ffn_pre)`, `norm`, head; no hc_head, no logit scale (L1271-1272) | `deepseek41.cpp:1230-1247` | equal | tested |
| DSpark features | `mean over streams` at the input of layers 37-39 (after Engram) | `deepseek41.cpp:1149-1161` | equal | read |
| DSpark drafter | 3 stages, window attention, MoE 128/top-3, Markov + confidence heads (L1023-1159) | `dflash.cpp` (separate DFLASH GGUF) | **not reviewed in depth**: drafts are verified by the target, so a slip there costs acceptance, not output | — |
| eps | every RMSNorm and the hc / Engram rsqrt: `norm_eps = 1e-20`; Sinkhorn / pre: `hc_eps = 1e-6` | `f_norm_rms_eps` from GGUF, `dsv4_hc_eps` from GGUF | equal if the converter writes `rms_norm_eps` 1e-20 (not checked on a real GGUF) | read |

## GLM-5.3 — per block

| block | reference (GLM-tf unless noted) | ours (`glm-dsa.cpp`) | verdict | coverage |
|---|---|---|---|---|
| embedding, layer norms, final norm, head | no scaling; pre-norm RMSNorm eps 1e-5; untied head (L49-62, L668-701, L746) | `:235, 251, 413, 464-481` | equal | tested |
| q path | `q_resid = q_a_layernorm(q_a_proj x)`; `q = q_b_proj`, per head `[nope 192 | rope 64]` (L416-470); latent norms `q_a_layernorm` / `kv_a_layernorm` eps **1e-6** (class default, L49, L416, L424) | `:256-260, 328-341`; latent norms `glm_dsa_latent_norm` with `f_norm_rms_eps_latent` | equal since task 080 (was 1e-5 = `rms_norm_eps`, as vLLM; see difference #4) | tested (`glm-latvar`, planted `latent_eps_1e5` caught) |
| kv path | `ckv = kv_a(x)` = `[latent 512 | k_rope 64]`, norm on the latent only, `kv_b` → `[k_nope 192 | v 256]` per head | absorbed MQA form: `q_nope·wk_b` against the cached latent, `wv_b` after attention `:343-402` | equal (absorption is exact reassociation; DS32 uses the same form) | tested (expanded reference vs our absorbed graph) |
| RoPE | interleaved (`rope_interleave: true`), θ 8e6, no scaling, MLA rope part last | `ROPE_TYPE_NORM` (`llama-model.cpp:4103`), `:359-362` | equal | tested (planted `attn_neox_rope` caught) |
| scale | `qk_head_dim^-0.5` = 256^-0.5, no mscale (`rope_type default`) (L437) | `:224-229` (mscale 1 without YaRN) | equal | tested (tiny: 96^-0.5) |
| attention sinks | none | none | equal | — |
| indexer | `wq_b(q_resid)` 32×128, rope part **first**, **interleaved** (GLM differs from DS32's NeoX); `k = LayerNorm(wk x)` eps **1e-6** with bias; `w = proj(x)·32^-0.5`, score `Σ_h w·relu(q·k·128^-0.5)` (L254-348) | `:265-320`; rope NORM `:185`; LayerNorm `:278`; Hadamard on q and k `:287-290` (orthonormal, cancels) | **was a bug, fixed**: the LayerNorm eps was 0 (`f_norm_eps` never set, hparams zero-initialized) → now 1e-6 (`:34`) | tested (eps: fails 8.1 / 8.4 without the fix, see below; planted `idx_ln_eps0`, `idx_neox_rope`, `idx_no_relu` caught) |
| top-k / mask | causal, `k = min(2048, n_keys)`, `-inf` selections dropped; only selected keys attended (L157-212, masking_utils L1572-1594) | `:317-318`; `build_top_k_mask` `llama-graph.cpp:3681-3713` (+ causal mask), fused TOP_K_MASK | equal | tested (planted `attn_no_topk` caught) |
| IndexShare | full iff `max(i - 3 + 1, 0) % 4 == 0` → full 0,1,2,6,…,74; shared layers reuse the latest full top-k (config `__post_init__`) | `:6-27` default, `:63-69` GGUF key, `:321-327` | equal | tested on the tiny pattern [1,0,1,0] (one indexer op per full layer, shared layers use that top-k) |
| router | `s = σ(x·W)` F32; `topk(s + bias)`; `w = s/(Σ+1e-20)·2.5`; n_group 1 = no group limit (L555-593) | `llama-graph.cpp:2460, 2479, 2563, 2573` | equal; sum guard `clamp(Σ, 6.1e-5)` instead of `+1e-20`: differs only if all 8 picked sigmoids are < 7.6e-6 (unreachable in practice) → harmless | tested |
| experts | `down(silu(gate)·up)`, no clamp; shared expert unscaled; layers 0-2 dense 12288 | `:416-452` | equal | tested |
| MTP (layer 78, vLLM) | `eh_proj([enorm(e), hnorm(h)])` (embed first), h = post-norm hidden, full DSA layer with its own indexer (step 0) and shared top-k afterwards; `e[pos==0] = 0` | `:493-712`: concat order and post-norm hidden equal; **dense** attention (no indexer), no pos-0 masking | differs, draft-only: the target verifies every draft, so output is unchanged; costs acceptance and reads the whole MTP KV per draft token at long context | read; follow-up |

## What this fork changed in these graphs (task item 2)

| change | equivalence to the reference | evidence |
|---|---|---|
| #13 / #20 `DSV4_HC_PRE/POST`, `DSV4_HC_COMB` (AVX1, Sinkhorn) | fused op outputs = reference formula | graph-ref-check (F32 and Q8_0 profiles, under SDE) |
| #47 `DSV4_HC_MIX` | packed pre/post/comb = reference `hc_mixes` | graph-ref-check (fused in F32; the Q8_0 `hc_fn` profile takes the unfused path, also checked) |
| #17 fused MoE gate/up + SwiGLU(-clamp) | not visible in dumps: with an eval callback on every node the scheduler computes node by node, so multi-node CPU fusions don't run | existing 0-ulp test fused vs unfused (`test-mxfp4-moe-glu`, gate) + unfused vs reference here |
| #16 / #50 fused lightning indexer | score = reference formula, masked rows −inf | graph-ref-check (score recomputed from `qr`, weights and keys) |
| #35 sparse FA column walk (GLM decode) | attention over the top-k only | `-ub 8` / `-ub 4` runs match the single-ubatch run (GLM 4.7e-6, F32 KV) |
| #34 / #51 FA prefill path (≥ 17 rows) | attention = reference attention | prefill attention checked directly (2-3e-4 = F16 K/V rounding), F32 KV and q8_0 KV (≤ 1.3e-2) |
| #28 q8_0 FA decode | attention = reference attention up to q8_0 rounding of K, V **and Q** | q8_0 KV decode is 3.3e-2 from the F32-KV result vs 2.3e-2 for prefill (tiny DSV4.1): numerics (D8), see Method; kernel equality vs its scalar reference: test-backend-ops FA cases (gate) |
| batch invariance (#27, `GGML_CPU_BATCH_INVARIANT_N`) | not a reference question | `test-spec-batch-invariance` (gate) |
| KV layouts, q8_0 KV default (D8), Hadamard rotation of quantized K | rotation is orthonormal on q and k (window, compressed rows, indexer) and undone on the output (K = V) | the default-KV profiles pass at quantization noise; read |
| `--cache-reuse` refusal (#46, #38) | both target caches return `get_can_shift() == false` (`llama-kv-cache-dsv4.cpp:1573`, `llama-kv-cache-dsa.cpp:168`) | `test-mla-kshift`, `prefix-cache-check.py` |

## Differences found

| # | where | kind | verdict |
|---|---|---|---|
| 1 | GLM indexer `k_norm` LayerNorm eps 0 instead of 1e-6 (`glm-dsa.cpp`, `f_norm_eps` never set) | **bug** | fixed (`glm-dsa.cpp:34`); test fails without the fix (rel err 8.1 / 8.4) and passes with it (6e-8) |
| 2 | GLM MTP layer: dense attention, no indexer; no `e[pos==0]=0` | draft-only | harmless for output; follow-up (acceptance and long-context cost) |
| 3 | GLM router `clamp(Σ, 6.1e-5)` vs `Σ + 1e-20` | unreachable | harmless |
| 4 | GLM q/kv latent RMSNorm eps 1e-5 (vLLM) vs 1e-6 (HF) | ambiguous in the references | **resolved (task 080)**: 1e-6, the publisher's value (rule below) |
| 5 | DSV4.1 / GLM numerics: the references simulate FP8/FP4 storage (window KV FP8, compressed KV FP4, indexer q/k FP4/FP8, FP8 activations into every linear); we keep F32 activations and q8_0/F16 KV | numerics, not semantics | deliberate (lossless default, D8); the KLD truth checks stay the tool for numerics |
| 6 | Sinkhorn `eps + Σ` vs `Σ + eps`; RMS-normalize before vs after the `hc_fn` dot; routing weight applied after `w2` instead of before | reassociation | harmless |

### Difference #4 resolved (task 080): GLM latent-norm eps

Rule (planning thread, 2026-12-11): an eps comes from the publisher's official HF `config.json` (the converter writes it
into the GGUF); if `config.json` has no field for it, from the publisher's own modeling code.

- GLM-5.3 `config.json` has one eps field, `rms_norm_eps: 1e-05`, and no latent-norm field.
- The publisher's modeling code (transformers `modeling_glm_moe_dsa.py`, generated from `modular_glm_moe_dsa.py`;
  read at main@67394fbd54; the file header names the HuggingFace Team, authorship by the publisher not verified here) passes `config.rms_norm_eps` only to `input_layernorm` / `post_attention_layernorm` (L668-669) and
  the final `norm` (L746). `q_a_layernorm = GlmMoeDsaRMSNorm(self.q_lora_rank)` (L416) and
  `kv_a_layernorm = GlmMoeDsaRMSNorm(config.kv_lora_rank)` (L424) take the class default `eps: float = 1e-6` (L49).
- vLLM (`model_executor/models/deepseek_v2.py`, main@487d786fdc, the class GLM-DSA runs through) builds both with
  `RMSNorm(..., eps=config.rms_norm_eps)` = 1e-5 (`DeepseekV2Attention` L504, L528; `DeepseekV2MLAAttention` L1021, L1037; `GlmMoeDsaForCausalLM` L1946 subclasses `DeepseekV2ForCausalLM`). That is what we did before.

So the latent norms use **1e-6**: `f_norm_rms_eps_latent` (GGUF key `glm-dsa.attention.latent_norm_rms_epsilon`, the key
Raon-1 mini already uses; default 1e-6 for `glm-dsa` when absent) at the four call sites, trunk and MTP
(`glm-dsa.cpp` `glm_dsa_latent_norm`). The converter writes the key only if a `config.json` carries a dedicated field
(`mla_latent_norm_eps` / `latent_norm_eps`); GLM-5.3 has none, so real GGUFs keep using the 1e-6 default. Other archs
are unchanged (deepseek2 / Raon-1 mini / DSV4.1 code paths untouched).

Effect on GLM-5.3: tiny. The latent variance of real activations is far above 1e-5, so the norm output changes by
≈ (1e-5 − 1e-6) / (2·mean x²). The check covers it with variant `glm-latvar` (latent projections scaled by 1e-3, latent
mean x² ≈ 1e-6, where 1e-6 vs 1e-5 changes the norm output by ~2×): every q / kv latent norm node is recomputed with the
expected eps, and the planted fault `latent_eps_1e5` (the vLLM value) must fail. The GLM variants now also carry the
real `rms_norm_eps` 1e-5 (the tiny GGUFs have 1e-6, which made layer and latent eps indistinguishable).
Measured (task 080 PR): with the fix every latent norm node agrees to ≤ 6e-8; the pre-fix code (eps 1e-5) fails
`glm-latvar` with rel err 0.57 on every latent norm and attention node, and on the plain `glm` variant (latent mean
x² ≈ 1) it shows as 4.7e-6, i.e. below any tolerance at real activation scales, as expected.

No difference found in: the mHC lag, Sinkhorn order and eps, the absence of per-head q norm and hash routing in
V4.1, the router (bias only for selection, 1e-20, ×scale), the SwiGLU clamp (gate max only, up both sides),
the Engram hash and gate, the compressor, the compressed-row positions and visibility, indexer scaling, top-k
size, sinks, inverse RoPE, the grouped output projection, GLM IndexShare, the MLA absorption, the scales, or
the interleaved RoPE in GLM's indexer.

## Limits (what this does not prove)

- **YaRN** is not exercised: the tiny GGUFs have no rope scaling. The ggml formula matches the reference
  formula on paper (table row RoPE).
- **Candidate-block selection** (DSV4.1 layer 20 → 24..36) is not exercised: the tiny model has no candidate
  source.
- **Sinkhorn iteration count / row-vs-column order**: after 20 iterations Sinkhorn has nearly converged, so
  an off-by-one iteration count or swapped order changes comb by ~1e-5 even with the sharpened base. Too small
  to separate from rounding. A missing iteration loop (`sinkhorn_once`) is caught.
- **Real-model metadata** (eps 1e-20, layer lists, Engram primes/offsets/multipliers, token map) comes from
  the converter. Only the tiny GGUFs were read here; a real GGUF's metadata was not checked against
  `config.json`.
- **Multi-node CPU fusions** (#17) don't run under the per-node eval callback (see above).
- **Vision**: `bias_vl` and Engram on image spans were read only. DSV4.1 has no mixed token/embedding ubatches
  (`llm_arch_supports_mixed_batch` = false), so per-ubatch bias selection equals per-token selection.
- **DSpark drafter** graph (`dflash.cpp`): not reviewed in depth.

## Follow-ups

1. GLM MTP: give the MTP layer the indexer (own top-k at step 0, reuse afterwards, as vLLM
   `index_share_for_mtp_iteration`). Today it reads the full MTP KV per draft token at long context. Measure
   acceptance with the kit.
2. A real-GGUF metadata check in the field kit: compare the DSV4.1 / GLM GGUF keys with `config.json` (eps 1e-20,
   kv/index source lists, candidate keys, Engram primes = next primes above 16e6, multipliers from
   `default_rng(10007·L)`, offsets = per-table cumsum + table base).
3. Add a YaRN variant and a candidate-source variant to the tiny DSV4.1 generator (`gen_tiny.py`), so
   graph-ref-check covers them.
4. DSpark drafter review against `DSparkBlock` / `forward_spec` (L1023-1285).
