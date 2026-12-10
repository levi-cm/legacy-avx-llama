# tools/costmodel.py - the project's target-speed model

Pure python (3.12+, **stdlib only** for everything except the optional GGUF path). It converts
model shapes + a quant profile into **bytes/token, FLOPs/token, roofline TG/PP numbers and RAM
footprint** for the target box (4 x Xeon E5-4650, 4 NUMA nodes, DDR3-1333).

This is the project's **only source of target performance numbers** (D30): no timing on dev
hardware is a target number. Target constants live in `tools/costmodel/target.json`, sourced from
`docs/research/target-hardware.md`.

```
python tools/costmodel.py --model dsv41 --profile native --ctx 131072
python tools/costmodel.py --model glm53 --profile q4k --ctx 8192 --json
python tools/costmodel.py --model dsv41 --types attn=q8_0,experts=mxfp4
python tools/costmodel.py --gguf tmp/model-header.gguf --ctx 32768
python tools/costmodel.py --selftest          # asserts against docs/research/models.md
```

## What it reports

1. **Per-component table** per generated token: logical params, GFLOPs, bytes. Components:
   attention weights, KV compressor, indexer weights, indexer scan, shared expert, routed experts
   (top-k), router/gate, mHC, norms, Engram `wkv`, Engram random rows, head, plus the attention
   core (KV reads). A "per MoE layer" summary line follows the table.
2. **KV cache**: storage per token, SWA ring, cache size at `--ctx`, positions per layer and KV
   bytes read per token for **both** the dense fallback and the sparse/top-k path.
3. **TG roofline** for 4 placements: `ideal`, `replicate`, `shard`, `naive` (see formulas below).
4. **PP estimate** at batch 512: MACs/token vs int8-realistic and FP32-peak ceilings.
5. **RAM footprint**: all weights at the profile + Engram table + KV at ctx, single copy and x4
   replication, against 1 TB x 95 % (D20).

`--json` emits the same data for machine use (schema: `model`, `profile`, `ctx`, `kv_path`,
`components[]`, `totals`, `kv`, `tg[]`, `pp`, `ram`, `target`, `notes`).

## Model inputs

| input | how | notes |
|---|---|---|
| `--model dsv41` | `tools/costmodel/configs/deepseek-v4.1-flash-1017.json` | the HF `config.json`, committed verbatim |
| `--model glm53` | `tools/costmodel/configs/glm-5.3.json` | the HF `config.json`, committed verbatim |
| `--model qwen05` | `tools/costmodel/configs/qwen2.5-0.5b-instruct.json` | tiny reference model for the GGUF cross-check |
| `--config <file>` | any HF `config.json` | deepseek_v41 / glm_moe_dsa get bespoke models, everything else the generic GQA+MoE model |
| `--gguf <file>` | GGUF metadata + tensor infos via `gguf-py` | needs `numpy` + `pyyaml`; MLA/CSA archs are rejected with a pointer to the config path |

Fetch a config (no token data):

```bash
curl -sSL -o tools/costmodel/configs/deepseek-v4.1-flash-1017.json \
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json
```

Fetch a **header-only** GGUF (metadata + tensor-info table only, ~6 MB; never tensor data):

```bash
python tools/costmodel.py --fetch-gguf-header \
  bartowski/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
# -> tmp/<file>.gguf.header.gguf (5.9 MB of 398 MB), then:
python tools/costmodel.py --gguf tmp/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf.header.gguf --ctx 8192
```

The fetcher grows the HTTP range until the tensor-info table parses and stops there (8 MB was
enough for a 0.5B K-quant; the cap is 64 MB per file, D30).

`gguf-py` refuses a file whose tensor data is not inside it, so on load the tool pads a temporary
copy in `tmp/` to the size the header implies (`*.padded.gguf`, no bytes are ever read from it;
cap 8 GB, which covers every dev model allowed by D29).

## Quant profiles (`--profile`, or `--types cls=type,...`)

Bits/weight always come from `gguf-py/gguf/constants.py::GGML_QUANT_SIZES`, parsed with `ast`
(no hardcoded table). Synthetic types for checkpoint formats that ggml has no type for:

| synthetic | bpw | what it is |
|---|---:|---|
| `fp8_blk32` | 8.0078 | FP8 E4M3 + one E8M0 scale per 32x32 block (DSV4.1 attention/shared/Engram wkv) |
| `fp8_blk128` | 8.0020 | FP8 E4M3 + one F32 scale per 128x128 block (GLM-5.3) |
| `mxfp8` | 8.25 | FP8 E4M3 + one E8M0 scale per 32 values (DSV4.1 Engram table) |
| `fp4_blk16` | 4.5 | FP4 E2M1 + one E4M3 scale per 16 values (DSV4.1 KV cache) |
| `bpw2_5` | 2.5 | nominal "2.5 bpw" of `models.md` (no such ggml type; nearest IQ2_XS 2.3125 / IQ2_S 2.5625) |

Presets (`native`, `d26`, `q8`, `q4k`, `iq2`, `bf16`, `actual`):

| class | native (DSV4.1) | native (GLM-5.3) | `d26` | `q8` | `q4k` | `iq2` |
|---|---|---|---|---|---|---|
| `attn`, `shared`, `dense_ffn` | fp8_blk32 | fp8_blk128 | q8_0 | q8_0 | q4_k | iq2_s |
| `experts` | mxfp4 | fp8_blk128 | **mxfp4** | q8_0 | q4_k | iq2_s |
| `indexer` | fp8_blk32 | fp8_blk128 | q8_0 | q8_0 | q4_k | iq2_s |
| `engram` (wkv) | fp8_blk32 | - | q8_0 | q8_0 | q4_k | iq2_s |
| `engram_table` | mxfp8 | - | mxfp8 | mxfp8 | mxfp8 | iq4_nl |
| `head` | bf16 | bf16 | q8_0 | q8_0 | **q6_k** | q4_k |
| `gate`, `misc` | bf16 | bf16 | native | bf16 | native | bf16 |
| `mhc` | f32 | - | native | f32 | native | f32 |
| `kv` / `kv_index` | fp4_blk16 / mxfp4 | fp8 / fp8 | native | native | native | native |
| `kv_swa` | fp8 | - | native | native | native | native |

`gate`/`mhc` deliberately stay at the checkpoint dtype in every lossy preset: they are only
0.31 GB/token on DSV4.1 and quantizing them is a separate quality decision (D8). `--types
gate=q8_0` shows what it would save (0.23 GB/token).

## How each number is computed

Notation: `Bt` = weight bytes + KV bytes + random reads per token, `N` = 4 nodes.

**Per-token cost.** Every weight touched once per token (batch-1 GEMV, 1 MAC per weight) -
the definition used throughout `docs/research/models.md`. Routed experts are counted at top-k.
Attention core: `layers x positions_per_layer x heads x (kv_latent + v_dims)` MACs, in the
absorbed-MLA / latent-KV form (DSV4.1: `64 x (512+512)`; GLM-5.3: `64 x (576+512)`). For DSV4.1
`positions = 128 (SWA) + min(512, 2.5*ctx)` on the sparse path, `128 + 2.5*ctx` on the dense
fallback; GLM-5.3 `positions = min(2048, ctx)` / `ctx`.

**TG placements** (sources in `target.json`):

| placement | bytes per node | time | sync |
|---|---|---|---|
| `ideal` | `Bt/4` | `Bt / 120 GB/s` | none |
| `replicate` | `Bt/4` (full copy per node, everything row-split, all reads local) | `(Bt/4) / 30 GB/s` + QPI + barrier | 2 / layer |
| `shard` | `(dense+KV)/4 + E[max experts on a node] x expert bytes` | `per-node / 30 GB/s` + QPI + barrier | 3 / layer |
| `naive` | `Bt/4` issued, `1/4` local, `3/4` remote | `max(local/120 GB/s, per-source remote/12.5 GB/s)` | 2 / layer |

* `E[max]` is the exact expectation of the largest bin when `top-k` experts are drawn uniformly
  into 4 nodes (DSV4.1 `k=6` -> 2.60, GLM-5.3 `k=8` -> 3.28). `shard` therefore models
  expert-id partitioning, `replicate` the same work with a full local copy of every expert.
* QPI bytes: `{2,3}` x layers x 2 x `hidden` x 4 B (activation broadcast + partial reduce), plus
  for `shard` one all-reduce of `hidden` fp32 per layer over `N` nodes; costed at 4.4 GB/s.
* Barrier: `syncs x layers x 1.25 us` (hierarchical 4-socket barrier).
* TG = `min(1/time, int8 GMAC/s / MACs per token)`; every case here is memory-bound.

**PP** appends 512 tokens to a context of `--ctx`, so positions/query = `positions(ctx) + 256`:
`ceiling = 744 GMAC/s (int8 realistic) / MACs per token`, or `742 GMAC/s` on the FP32 path.
Weights are amortized over the batch, KV is not.

**KV** storage per token is the *cached* form: DSV4.1 keeps only 4 source layers' worth
(`2.5` latents x 512 dims + `2.5 x 128` index K), GLM-5.3 one 576-d latent per layer (78) plus
21 x 128 index K. Bytes read per token = `layers x positions x latent dims x bits/8`.

## Assumptions (and who says so)

1. **1 MAC per weight byte-group per token**, i.e. a GEMV with perfect 100 % utilisation of the
   int8/FP32 pipe; this is the roofline assumption of `docs/research/target-hardware.md` §4.
2. **Target bandwidth**: 30 GB/s per socket / 120 GB/s total realistic read (target-hardware.md
   "Numbers the plan should use"; measured STREAM triad 83-95 GB/s). Theoretical is 170.7 GB/s.
   *This single number scales every TG estimate.*
3. **Remote**: 4.4 GB/s per 8-thread stream, 12.5 GB/s per source node when all 32 cores hammer one
   node (target-hardware.md §0/§1, S5). `naive` uses the 12.5 GB/s figure as the per-source
   serving limit, which is why it lands ~1.8x below `ideal` ("cross-socket roughly halves",
   models.md §4.1).
4. **Compute**: int8 realistic 186 GMAC/s/socket, FP32 peak 185.5 MAC/s/socket (= 371 GFLOPS),
   744 vs 742 GMAC/s total (target-hardware.md §4).
5. **Cluster/barrier**: hierarchical 4-socket barrier 1.25 us; activation exchange only
   (target-hardware.md §1). Barriers are <0.4 % of a token here but scale linearly with
   speculative-decoding batch size.
6. **KV bytes read** assume no cross-layer L3 reuse: a DSV4.1 token has up to 8 consecutive layers
   reading the *same* 4-source latents, and 512 latents x 512 B = 262 kB fits in the 20 MB L3, so
   the true read traffic is lower - treat the KV row as an upper bound.
7. **DSV4.1 Engram**: 48 random rows x 256 B per token (models.md §1.4, from DS-rep); at `mxfp8`
   (264 B/row) that is 98.3 kB/token, i.e. bandwidth-negligible but latency-visible.
8. **DSV4.1 indexer scan**: every index-source layer (8) scans its own pool
   (`ctx / compress_ratio`, capped at the 16384-position candidate pool for layers >= 20):
   18.9 MB/token at 128K. `models.md` §1.5 quotes 4.4 MB for the layer-2 source alone; both are
   negligible against 13 GB of weights.
9. **GLM-5.3 indexer**: all 21 "full" layers scan the whole prefix (models.md §2.5) -> 352 MB/token
   at 128K FP8.
10. **RAM**: D20 (1 TB x 95 %), Engram table at `engram_table` type, KV at `--ctx`.
11. **Not modelled**: MTP/DSpark speculative decoding (a 1.3-1.5x TG multiplier on top, models.md
    §4.6), prefill specialities of DSV4.1's CED encoder (`prefill ~ O(NL/2)`, models.md §1.2 -
    so DSV4.1 PP here is conservative), disk->RAM streaming and mmap paging (D30), kernel
    efficiency (that is what uiCA/llvm-mca budgets are for).

## Validation

`--selftest` asserts 53 numbers against `docs/research/models.md` §1.4/§1.5/§2.4/§2.5 with the
tolerances printed per row (3 % unless stated). It also checks structure (RAM fit, TG ordering,
KV sharing) and, when a GGUF header is present in `tmp/`, that the GGUF path and the config path
agree for the same model (Qwen2.5-0.5B: params and KV identical to 0.1 %).

```
python tools/costmodel.py --selftest
```

The current agreement with the docs' hand numbers is <= 3 % on every row (most <= 1 %).

Two things worth knowing when comparing:

* `models.md`'s "total /token" columns are **weight bytes only** (their tables have no KV row);
  the tool reports both (`totals.weight_bytes` and `totals.bytes_per_token`), and the table's
  total is the full per-token read that TG divides by.
* `models.md` §1.2/§1.3 describe the DSV4.1 gate as having "two F32 biases"; the safetensors
  headers show `ffn.gate.bias` / `bias_vl` are `[384]` vectors, not `[384,5120]`, so the doc's
  7.8 MB/layer figure is right and the shape description is a typo.

## Adding a model

* Standard GQA / MoE arch: put the HF `config.json` in `tools/costmodel/configs/`, add an alias in
  `MODEL_ALIASES` - the generic model reads `hidden_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`,
  `n_routed_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `tie_word_embeddings`.
* New architecture family: add a `*_from_config()` that returns a `Model` (one `Comp` per cost
  component, one `KvSpec` subclass for the positional/KV scheme). `Comp.params` is the *logical*
  weight count read per token, `store_params` the count that must exist in RAM.
