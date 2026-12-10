# 003 — Tiny same-arch models + KLD harness

Wave A · branch `task/003-tiny-models-kld` · PLAN §4 correctness, merge-gate item 4 (D22).

## Goal
Every numerics PR must be checkable on PCAlina in minutes: (a) tiny random-weight GGUFs with the
**exact architectures** we optimize, (b) one real small model, (c) a harness that compares a test build's
logits against a reference build's and prints KLD / top-1 agreement with pass/fail thresholds.

## Part A: generator `scripts/tiny-models/gen_tiny.py`
- Uses this repo's `gguf-py` (`sys.path` insert) to write GGUFs that **load and run** in this tree's
  `llama-cli`/`llama-perplexity`. Archs (names from `src/llama-arch.cpp`):
  `deepseek41` (DSV4.1 Flash: CSA attention, mHC, hash/MoE router with bias, Engram/PLE, indexer —
  check `src/models/deepseek41.cpp` and `src/llama-model.cpp` for every required tensor and hparam),
  `glm-dsa` (GLM-5.3: MLA + DSA indexer + MoE, `glm-dsa.attention.indexer.types`),
  `deepseek2` (MLA baseline), `qwen3moe` (plain MoE), `llama` (dense baseline).
- Shapes tiny but structurally faithful: e.g. hidden 256, 2–4 layers, 8–16 experts with the real top-k
  ratio, real head-dim relations (MLA latent/rope split), vocab ≈ 1–4K. Every model < 50 MB at F32.
- Tokenizer: reuse a small real tokenizer's metadata (e.g. from a public < 500M GGUF header, or the
  gpt2/llama vocab files already in `models/ggml-vocab-*.gguf`) so text round-trips.
- Weights: seeded random, scaled so logits are **peaked** (top-1 prob often > 0.3), not uniform. Uniform
  logits make KLD meaningless. Document the init (e.g. scaled normal + small embedding norm) and show
  the mean max-prob you get.
- Write F32 originals, then produce quantized variants with this tree's `llama-quantize`:
  `Q8_0`, `Q4_0`, `MXFP4` routed experts with Q8_0 rest (D26 shape; use `--tensor-type` overrides),
  `IQ4_NL`, `Q4_K`. If a type can't be produced for an arch, note it.
- Output dir: `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny\` (shared, gitignored) +
  a `MANIFEST.json` (arch, file, sha256, params, seed, generator commit). The generator is in git; the
  files are not.

## Part B: one real model
Download **one** real GGUF well under 1B (D29: 100–500M, e.g. a SmolLM2-135M/360M or Qwen-0.5B-class
instruct model in Q8_0 and F16/BF16 from huggingface.co) into `.dev/models/real/`, record URL + sha256
in `scripts/tiny-models/real-models.json`. Nothing bigger.

## Part C: harness `scripts/kld.sh`
`kld.sh --ref-bin DIR --test-bin DIR --model FILE [--text FILE] [--ctx 128] [--chunks N] [--oracle sde|none]`
- Uses `llama-perplexity --kl-divergence-base` (ref) and `--kl-divergence` (test). Both runs `-t 1`
  (or `-t 2`), `--threads-batch 2`. Test run optionally under SDE `-snb` (`--oracle sde`).
- Text: a fixed small corpus committed under `scripts/tiny-models/kld-text.txt` (public-domain prose,
  ~20–50 KB).
- Prints: mean KLD, max KLD, 99.9 % KLD, top-1 agreement %, ref/test PPL; writes
  `tmp/kld/<timestamp>/result.json`. Exit 1 if over thresholds.
- Thresholds (defaults, document them): **bit-exact changes**: KLD == 0 and top-1 100 %.
  **numerics changes**: mean KLD ≤ 1e-4 vs ref of the same quant type, top-1 ≥ 99 %. Make them flags.
- Reference build = the same tree without SIMD (scalar/SSE2 reference path), already supported:
  `SNB_BUILD_PROFILE=ref bash scripts/snb-build.sh .dev/build-ref llama-perplexity llama-quantize llama-cli`
  (sets `-DGGML_AVX=OFF -DGGML_SSE42=OFF`). Verify with the scan that it really has no AVX. Document how
  to point `--ref-bin` at main's build instead (A/B of a PR).

## Oracle / proof in the PR
- All 5 tiny archs load and generate 16 tokens with `llama-cli -t 1 -no-cnv -n 16` under SDE `-snb`
  (list exit codes + the text). If `deepseek41`/`glm-dsa` can't be built tiny without code changes,
  stop at that arch, explain exactly which hparam/tensor blocks it, and continue with the rest.
- `kld.sh` self-check: ref vs ref → KLD 0 / top-1 100 %; SNB build vs scalar ref on `Q8_0` and `MXFP4`
  tiny dsv41 + the real model → numbers in the PR. Expect small non-zero KLD (different float summation
  order); report it as the baseline noise floor, it sets the threshold for later PRs.
- Wall time per KLD run on PCAlina at `-t 1` (target < 2 min per model).

## Done when
Generator + harness committed, MANIFEST lists the produced models, the PR shows the baseline noise
floor table (arch × quant: mean KLD, top-1 %), and `docs/tasks/README.md` "Shared resources" is
accurate.
