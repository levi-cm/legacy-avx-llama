# scripts/tiny-models — tiny same-arch GGUFs + KLD harness (task 003)

Everything a numerics PR needs to be checkable on a dev box in minutes: structurally faithful
random-weight GGUFs for the architectures we optimize, one real small model, and a harness that
compares a test build's logits against a reference build's.

| file | what |
|---|---|
| `gen_tiny.py` | generator: writes the tiny GGUFs, then optionally quantizes and probes them |
| `kld-text.txt` | fixed 30 KB public-domain prose corpus (~9 k tokens), used by `scripts/kld.sh` |
| `real-models.json` | URL + sha256 of the one real model (SmolLM2-135M-Instruct, Q8_0 + F16) |
| `scripts/kld.sh` | the harness: ref build writes the reference log-probs, test build re-evaluates the same tokens |

The GGUF files are **not** in git. They live in the shared model dir
`C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny\` together with `MANIFEST.json`
(arch, file, sha256, params, seed, generator commit, quant, peakedness). That directory is the one
place outside a lane's worktree a lane may write to (D29/D30).

## The models

`gen_tiny.py --out <shared dir> --probe-bin .dev/build-snb/bin --quantize-bin .dev/build-snb/bin`
produces, per architecture, one F32 GGUF plus the quantized variants
`q8_0`, `q4_0`, `iq4_nl`, `q4_k` and `mxfp4-moe` (D26 shape: MXFP4 routed experts, Q8_0 for the rest,
`--tensor-type "\.ffn_(gate|down|up)_exps\.weight=mxfp4"`). 30 files, ~350 MB total, < 2 min.

Tiny dimensions (chosen so the loaders accept them *and* K-quants still work):

| | value |
|---|---|
| hidden / layers / heads / head_dim | 256 / 4 / 4 / 64 |
| ffn, expert ffn, experts, top-k, shared | 512, 256, 8, 1, 1 |
| vocab (byte-level BPE) / context | 4096 / 512 |
| MLA: rope / nope / kv_lora / head_mla | 32 / 64 / 32 / 96 |
| params | 4.5 M (llama) … 10.4 M (deepseek41) → 18–42 MB F32 |

What each arch actually exercises in the runtime:

| arch (`general.architecture`) | exercised code paths |
|---|---|
| `llama` | dense baseline: RMSNorm, RoPE, GQA (2 kv heads), SwiGLU |
| `qwen3moe` | per-head QK norm + MoE router (`llama_model_qwen3moe`; this runtime has no shared expert and no expert bias for it, so neither is written) |
| `deepseek2` | MLA (`wq_a/wq_b/wkv_a_mqa/wk_b/wv_b`), dense lead layer + MoE with shared expert, softmax gating |
| `deepseek41` | CSA (`compress_ratios` 2) and HCA (ratio 1) compressed attention with the DSA-style indexer (`indexer.attn_k/q_b/proj`, Hadamard k-rotation), mHC hyper-connections (`hc_mult` 4, Sinkhorn 2 iters), sqrtsoftplus MoE with routing bias, Engram/PLE n-gram tables (`ple.*`, `per_layer_token_embd`, `engram_kv/gate`) on layer 2 |
| `glm-dsa` | MLA + lightning indexer with `attention.indexer.types = [1,0,1,0]` (full layer, shared layer reusing the previous top-k), dense lead + MoE with shared expert, sigmoid gating |

Runtime constraints that shaped the config (all hit as hard errors while building this):

* `deepseek41`/`deepseek4`: `hyper_connection.count` must be **exactly 4** (`GGML_ASSERT(hc == 4)`).
* `deepseek41`: `attention.kv_source_layers` and `attention.indexer.source_layers` cannot be empty
  in GGUF (empty arrays are not writable), and every compressed layer needs a source layer with the
  *same* compress ratio at or before it → a tiny model must contain at least one ratio≠0 layer. The
  tiny model uses `compress_ratios = [0,1,0,2]` with sources `[1,3]` (ratio 1 = HCA, 2 = CSA).
* MLA models: the KV cache row is `kv_lora_rank + rope` (`attention.key_length`), while
  `attention.key_length_mla` is the per-head size after `wv_b` decompression — mixing those up gives
  a `ggml_set_rows` shape assert.
* `glm-dsa`/`deepseek41`: the KV cache builds a Hadamard rotation matrix for the lightning indexer
  only when `n_embd_head_k == attention.indexer.key_length`, and its size starts at 64 — so the tiny
  MLA key length and the indexer head size are both 64 here.
* `deepseek41` Engram keys: `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes` are
  **uint64** arrays and `engram.token_map` is int32; the generic int32 array path truncates/type-errors.

### Weight init and peakedness

Per-tensor deterministic RNG (`SeedSequence([seed, crc32(tensor_name)])`), so regeneration with the
same `--seed` is bit-identical (the sha256 in `MANIFEST.json` repeats).

* matrices `N(0, 1/√fan_in)`, output/head `N(0, 4/√n_embd)`, embeddings `N(0, 0.5)`
* RMSNorm weights `1 + 0.02·N(0,1)`, hyper-connection scales `1 + 0.05·N(0,1)`
* router `N(0, 2/√n_embd)` (so different experts are used), biases/sinks `N(0, 0.05)`

Uniform logits make KLD meaningless, so the head gain is tuned to keep the distribution peaked.
Mean max-prob over 126 predicted positions (`--probe-bin`, decoded from a `--save-all-logits` file):

| arch | mean max prob |
|---|---|
| llama | 0.352 |
| qwen3moe | 0.330 |
| deepseek2 | 0.333 |
| deepseek41 | 0.365 |
| glm-dsa | 0.374 |

### Tokenizer

The first 4094 tokens of `models/ggml-vocab-llama-bpe.gguf` (Llama-3 byte-level BPE, so ids 0–255
are the byte symbols and *any* text round-trips) plus a BOS/EOS control token = 4096 ids. Merges are
filtered to those whose two halves and result survived the truncation. Verified: decoding the token
ids of the first 128-token chunk reproduces the corpus byte for byte.

## `scripts/kld.sh`

```bash
scripts/kld.sh --ref-bin DIR --test-bin DIR --model FILE [--text FILE] [--ctx 128] [--chunks 4] \
               [--oracle none|sde] [--mode numerics|bitexact|cross-isa|custom] \
               [--max-mean-kld X] [--min-top1 Y] [--threads 1|2] [--keep] [--quiet]
```

* ref run: `llama-perplexity -m M -f TEXT -c CTX --chunks N -t T --threads-batch ≤2 --save-all-logits BASE`
* test run: the same plus `--kl-divergence --save-all-logits BASE` (re-evaluates the same tokens);
  `--oracle sde` runs this one under `sde.exe -snb --`
* prints mean/max/99.9 % KLD, top‑1 agreement, ref/test PPL; writes
  `tmp/kld/<timestamp>/result.json` (+ `base.bin`, `ref.log`, `test.log`); exit 1 over threshold.
* perplexity reports the KLD statistics only for ≥ 100 predicted positions, i.e.
  `chunks·(ctx − 1 − ctx/2) ≥ 100` → at `--ctx 128` use at least `--chunks 4` (252 positions).

Thresholds:

| `--mode` | mean KLD | top‑1 | intended use |
|---|---|---|---|
| `bitexact` | == 0 | == 100 % | changes that must not touch numerics at all |
| `numerics` (default) | ≤ 1e-4 | ≥ 99 % | PR build vs baseline SNB build (same vector path) |
| `cross-isa` | ≤ 1e-2 | ≥ 90 % | A/B of two different ISA paths, quantized models |
| `custom` | `--max-mean-kld` | `--min-top1` | anything else |

Reference builds:

```bash
# scalar/SSE2 reference of this tree (GGML_AVX=OFF, GGML_SSE42=OFF)
SNB_BUILD_PROFILE=ref bash scripts/snb-build.sh .dev/build-ref llama-perplexity llama-quantize llama-cli
# a build of main, for A/B of a PR: build main in its own worktree and point --ref-bin at it
scripts/kld.sh --ref-bin <main-worktree>/.dev/build-snb/bin --test-bin .dev/build-snb/bin ...
```

## Measured noise floor — SNB build vs scalar reference build

`ref` = `.dev/build-ref/bin` (scalar/SSE2), `test` = `.dev/build-snb/bin` (AVX1 + SSE4.2), same GGUF,
`--ctx 128 --chunks 4 -t 1`, corpus `kld-text.txt`. `ref vs ref` and `snb vs snb` on the same file give
**mean KLD 0, top‑1 100 %** (checked for llama and deepseek41 Q8_0).

| arch | quant | mean KLD | max KLD | 99.9 % KLD | top-1 same | KLD run (ref+test) |
|---|---|---|---|---|---|---|
| `llama` | f32 | 0 | 3.8e-05 | 3.7e-05 | 100.0 % | 7s |
| `llama` | q8_0 | 0.001424 | 0.004565 | 0.004539 | 97.6 % | 5s |
| `llama` | q4_0 | 0.001591 | 0.00777 | 0.007368 | 96.8 % | 6s |
| `llama` | iq4_nl | 0.001555 | 0.00659 | 0.00656 | 95.2 % | 12s |
| `llama` | q4_k | 0.002954 | 0.01089 | 0.0107 | 96.0 % | 6s |
| `llama` | mxfp4-moe | 0.001424 | 0.004565 | 0.004539 | 97.6 % | 3s |
| `qwen3moe` | f32 | -1.0e-06 | 3.5e-05 | 3.4e-05 | 100.0 % | 2s |
| `qwen3moe` | q8_0 | 0.08667 | 8.386 | 7.702 | 93.7 % | 3s |
| `qwen3moe` | q4_0 | 0.05687 | 4.994 | 4.878 | 96.0 % | 3s |
| `qwen3moe` | iq4_nl | 0.01379 | 1.504 | 1.504 | 96.0 % | 2s |
| `qwen3moe` | q4_k | 0.1396 | 4.959 | 4.951 | 90.9 % | 1s |
| `qwen3moe` | mxfp4-moe | 0.04355 | 3.245 | 3.078 | 94.8 % | 1s |
| `deepseek2` | f32 | -1.0e-06 | 3.1e-05 | 3.0e-05 | 100.0 % | 4s |
| `deepseek2` | q8_0 | 0.05064 | 3.55 | 3.526 | 96.4 % | 1s |
| `deepseek2` | q4_0 | 0.024 | 3.834 | 3.179 | 92.9 % | 2s |
| `deepseek2` | iq4_nl | 0.01322 | 1.959 | 1.634 | 96.8 % | 3s |
| `deepseek2` | q4_k | 0.085 | 3.777 | 3.677 | 94.8 % | 7s |
| `deepseek2` | mxfp4-moe | 0.01092 | 1.509 | 1.303 | 97.2 % | 7s |
| `deepseek41` | f32 | 0 | 3.4e-05 | 3.3e-05 | 100.0 % | 6s |
| `deepseek41` | q8_0 | 0.004773 | 0.66 | 0.4979 | 95.2 % | 6s |
| `deepseek41` | q4_0 | 0.2204 | 11.02 | 10.55 | 89.3 % | 12s |
| `deepseek41` | iq4_nl | 0.008254 | 1.357 | 1.053 | 96.0 % | 6s |
| `deepseek41` | q4_k | 0.0319 | 1.987 | 1.949 | 93.7 % | 6s |
| `deepseek41` | mxfp4-moe | 0.06006 | 5.154 | 5.123 | 96.0 % | 9s |
| `glm-dsa` | f32 | -1.0e-06 | 2.9e-05 | 2.8e-05 | 100.0 % | 3s |
| `glm-dsa` | q8_0 | 0.001448 | 0.2132 | 0.1607 | 98.4 % | 3s |
| `glm-dsa` | q4_0 | 0.1331 | 4.52 | 4.149 | 89.3 % | 6s |
| `glm-dsa` | iq4_nl | 0.04913 | 3.292 | 3.075 | 94.0 % | 15s |
| `glm-dsa` | q4_k | 0.05515 | 3.038 | 2.762 | 92.1 % | 13s |
| `glm-dsa` | mxfp4-moe | 0.03016 | 3.563 | 3.191 | 97.2 % | 12s |
| SmolLM2-135M F16 | snb vs ref | 1.0e-06 | 5.0e-05 | 4.7e-05 | 100.0 % | 144s |
| SmolLM2-135M Q8_0 | snb vs ref | 0.003312 | 0.0153 | 0.01417 | 94.8 % | 47s |
| SmolLM2-135M Q8_0 | ref vs ref | 0 | 3.4e-05 | 3.3e-05 | 100.0 % | 94s |

Self-checks (the same binary on both sides, so any non-zero value here is pure base-file quantisation):

| model | who | mean KLD | max KLD | top-1 same |
|---|---|---|---|---|
| `tiny-llama-f32-q8_0` | `.dev/build-ref` vs itself | 0 | 4.8e-05 | 100.0 % |
| `tiny-deepseek41-f32-q8_0` | `.dev/build-snb` vs itself | 0 | 4.4e-05 | 100.0 % |

Reading of the table:

* **F32 (and F16) weights: the two builds agree to the noise floor of the stored reference log-probs**
  (`|mean KLD| ≤ 1e‑6`, top‑1 100 %). The AVX1 float path is numerically equivalent to the scalar
  path for these graphs — including MLA, MoE routing, the DSA/CSA indexers, hyper-connections and
  Engram.
* **Quantized weights: the two builds legitimately differ.** In ggml, a matmul with quantized weights
  quantizes the *activations* too (`from_float = quantize_row_q8_0`) and the dot product runs in
  integers; `quantize_row_q8_0` and the per-ISA integer reduction order are different code in the AVX
  build and in the scalar build, so single int8 values flip by ±1 (≈0.4 % of a block) and the
  reduction differs in the last bits. On random-weight models — where an untrained model has no
  margin between the top logits — that is amplified to mean KLD 1e‑3…2e‑1 and 89–98 % top‑1.
  On the trained 135 M model the same difference is mean KLD 3.3e‑3 / 94.8 % top‑1 (Q8_0) and
  ~0 for F16.
* Consequence for the merge gate: use **PR build vs baseline SNB build** (both AVX) with
  `--mode numerics`, on F32 *and* quantized models — that is the comparison that isolates the PR.
  `--mode cross-isa` exists for the SNB‑vs‑scalar A/B and will still be too tight for `q4_0` on
  random weights; use the F32 or the real model for that direction.

## KV-cache default and the truth reference (task 050, main 9e64185)

The table above was measured at c399d10 with an **f16** KV cache. Since #5 the common default is a
**q8_0** K/V cache (`common/common.h`, D8), so `llama-perplexity`, and with it `kld.sh`, now runs with
q8_0 K/V plus flash-attn. Together with #32's Q8_0 R4 repack (a different, scalar-like reduction order
for the dense Q8_0 matmuls), that moved deepseek41 q8_0 SNB-vs-ref from 0.0048 to 0.075. With
`LLAMA_ARG_CACHE_TYPE_K/V=f16` and `LLAMA_ARG_REPACK=0`, main reproduces the old row exactly
(0.004773 / 0.660 / 95.24 %).

This is not an error. Each quantization step (q8_0 activations, q8_0 K/V, Q quantized inside FA) turns
a 1-ulp difference into whole int8 steps, and each discrete choice (MoE top-k, DSA/CSA indexer top-k)
turns those into a different routing. In task 050's per-node dumps, the first divergent node is layer-0
`FLASH_ATTN_EXT` at 1.4e-7 relative RMS. One q8_0 matmul later the difference is 2.5e-4, and by layer 3,
22 % of the indexer top-k entries differ. An SNB-vs-ref KLD on a quantized random-weight model therefore
measures the distance between two noise draws. The question that matters is whether the SNB build is
farther from the *exact* model than the reference build. `scripts/kld-truth.sh` answers it: truth = the
same weight values dequantized to F32, F32 K/V, no repack, ref build.

M1 table: ctx 128, `-t 2`, `GGML_FA_PREFILL_SNB=0`, branch builds (`.dev/build-ref` vs `.dev/build-snb`).
SNB-vs-ref columns: `kld.sh`, 4 chunks. Truth columns: `kld-truth.sh`, 16 chunks. Ratio = test/ref, PASS ≤ 1.25.
q4_k has no truth column (`--embd-type` cannot keep its q4_K `token_embd` and q5_0 Engram table at once).

| arch | quant | SNB vs ref, q8_0 KV: mean KLD | max | top-1 | SNB vs ref, f16 KV: mean KLD | top-1 | ref → truth | SNB → truth | ratio |
|---|---|---|---|---|---|---|---|---|---|
| `llama` | q8_0 | 0.000902 | 0.004195 | 99.2 % | 0.000346 | 99.2 % | 0.002521 | 0.002494 | 0.989 |
| `llama` | mxfp4-moe | 0.000902 | 0.004195 | 99.2 % | 0.000346 | 99.2 % | 0.002521 | 0.002494 | 0.989 |
| `llama` | q4_k | 0.002208 | 0.01153 | 96.0 % | 0.002827 | 96.8 % | – | – | – |
| `qwen3moe` | q8_0 | 0.020775 | 2.941 | 94.4 % | 0.044721 | 94.0 % | 0.2818 | 0.2727 | 0.968 |
| `qwen3moe` | mxfp4-moe | 0.014164 | 2.664 | 96.8 % | 0.010981 | 98.0 % | 0.3465 | 0.3444 | 0.994 |
| `qwen3moe` | q4_k | 0.072778 | 4.493 | 95.2 % | 0.071715 | 94.0 % | – | – | – |
| `deepseek2` | q8_0 | 0.014511 | 1.185 | 97.6 % | 0.039335 | 96.0 % | 0.08604 | 0.07965 | 0.926 |
| `deepseek2` | mxfp4-moe | 0.012445 | 1.81 | 98.4 % | 0.036229 | 97.6 % | 0.1107 | 0.1089 | 0.984 |
| `deepseek2` | q4_k | 0.034306 | 5.285 | 96.0 % | 0.141063 | 92.5 % | – | – | – |
| `deepseek41` | q8_0 | 0.075098 | 4.186 | 92.1 % | 0.014305 | 97.6 % | 0.2248 | 0.2293 | 1.020 |
| `deepseek41` | mxfp4-moe | 0.082115 | 7.447 | 96.8 % | 0.04346 | 96.0 % | 0.2703 | 0.2742 | 1.014 |
| `deepseek41` | q4_k | 0.135333 | 4.932 | 87.7 % | 0.064229 | 92.9 % | – | – | – |
| `glm-dsa` | q8_0 | 0.005381 | 0.7981 | 99.2 % | 0.007602 | 97.2 % | 1.3 | 1.304 | 1.003 |
| `glm-dsa` | mxfp4-moe | 0.014405 | 3.404 | 99.2 % | 0.015129 | 98.0 % | 1.249 | 1.245 | 0.997 |
| `glm-dsa` | q4_k | 0.071186 | 2.982 | 93.7 % | 0.09759 | 91.3 % | – | – | – |

Reading: on every model the SNB build is within −7 %…+2 % of the reference build's distance to the
truth, with the sign alternating, so there is no systematic bias. The large truth KLDs are the cost of q8_0 weights + q8_0 KV
on these near-tie random models (glm-dsa: q8_0 KV alone costs 0.74 vs F32 KV, f16 KV 0.0086; llama
3e-4). Per-node tools: `LLAMA_DEBUG_DUMP_DIR=<dir> llama-eval-callback ...` +
`scripts/tiny-models/cmp-dump.py <dumpA> <dumpB>`.

## Oracle

```bash
SDE=C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/sde-external-10.13.1-2026-07-28-win/sde.exe
$SDE -snb -- .dev/build-snb/bin/llama-cli.exe -m <tiny model> -t 1 --threads-batch 2 -n 16 \
    -p "The Time Traveller" --no-warmup -st < /dev/null
```

(`-no-cnv` of the task spec does not exist in this tree: the option is registered for the
`completion` example only, so `llama-cli` rejects it. `-st` + stdin from `/dev/null` gives the same
"one shot, 16 tokens, exit" behaviour.)

`scripts/kld.sh ... --oracle sde` runs the KLD test pass under SDE, i.e. it proves the numerics of
the whole graph on an emulated Sandy Bridge.

## Limits

* The corpus is English prose (~9 k tokens of a 4096-token vocab). No code, no CJK, no chat turns.
  Longer texts are cheap to swap in with `--text`.
* Random-weight models are numerically unstable by nature; they are for *loading* and *shape/path*
  coverage plus a bit-exactness check, not for judging real-model quality. Use the real model for that.
* Tiny shapes mean 1–5 % of the FLOPs of the real model; a numerics bug that only shows at large
  head dims or many experts can hide here. This harness is a fast first gate, not a replacement for
  the KLD check on the real GGUF.
* No performance conclusions of any kind: PCAlina is dev hardware (AGENTS.md), all timings in this
  directory are wall-clock only.

## DeepSeek41 MXFP8 Engram end-to-end (task 072)

The default task-003 F32 DeepSeek41 backbone has a 32-by-508 Engram table.
Generate deterministic **external PLE-only shards** (the same layout as the
separate table in D26); the backbone is identical for every case:

```bash
BASE=C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/models/tiny/tiny-deepseek41-f32.gguf
python scripts/tiny-models/gen_engram_tiny.py --base "$BASE" --out tmp/engram
bash scripts/snb-build.sh .dev/build-snb test-engram-mxfp8
GGML_NUMA_FAKE_NODES=2 GGML_NUMA_TRACE=1 bash scripts/oracle-run.sh --sde --timeout 120 -- \
    .dev/build-snb/bin/test-engram-mxfp8.exe "$BASE" tmp/engram
```

The stdlib generator writes its own MANIFEST.json (backbone and shard hashes).
Type 44 and type 43 files have identical MXFP8 payloads; the F32 shard contains
the independently decoded exact values. Three deliberately invalid shards cover
truncation, excess payload and a non-block-aligned width. The test forces lazy
reading (AUTO would not select tiny tables), checks the prefetch and repair logs,
observes the actual GET_ROWS source buffer/type, and compares the gathered F32
rows and every raw F32 logit through prompt and token-by-token decoding with
NUMA off and two fake nodes. The fake-node run checks single-copy placement,
not physical page locality. The full gate generates these small shards in its
own log directory whenever the default F32 backbone is available.
