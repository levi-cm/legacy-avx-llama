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
