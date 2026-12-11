# 031 — Lossless speculative decoding on SNB: DSpark (DSV4.1), MTP (GLM-5.3), n-gram — correct, cheap to verify, modelled

M4 (pulled forward) · branch `task/031-spec-decoding-snb` · PLAN §2.6, D8 (lossless), D1 (batch-1 TG) · difficulty: very
high (Opus lane).

## Why
TG on the target is memory-bound: the SNB GEMV kernels (#8 MXFP4 for 1–4 columns; Q8_0 #020 and Q4_K #025 in progress)
read each weight once for up to 4 columns, so **verifying 2–4 drafted tokens costs almost the same weight bytes as
generating one** (attention/KV and the drafter are extra). With acceptance ≥ 50 % that is a 1.5–2.5× TG lever, lossless.
Mainline already ships the pieces: `common/common.h` `COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK` (DSV4.1 drafter, arch
`dflash`, `src/models/dflash*.cpp`), `DRAFT_MTP` (GLM `num_nextn_predict_layers = 1`), n-gram self-speculation
(`NGRAM_*`). Unsloth's DSV4.1 recipe: `--spec-type draft-dspark --spec-draft-n-max 3` (max 5).

## Work
1. **Correctness on CPU (SNB build)**: make DSpark (tiny `dflash`-arch drafter + tiny `deepseek41` target), MTP (tiny
   `glm-dsa` with its nextn layer) and `ngram-simple`/`ngram-map-k` run in `llama-cli`/`llama-server` on CPU. Tiny models:
   `.dev/models/tiny/` (task 003's generator `scripts/tiny-models/gen_tiny.py` if merged — extend it for a `dflash` drafter
   and a glm nextn layer if needed, or write a minimal generator; random weights, < 50 MB). **Lossless proof:** greedy
   (`--temp 0`) output with speculation is token-identical to without, over ≥ 256 generated tokens, for each method.
2. **Cheap verification**: make sure the verification batch (n = 1 + n_draft ≤ 5) hits the SNB small-n paths — MXFP4 GEMV
   (n ≤ 4: check what happens at n = 5 with `--spec-draft-n-max 4`), MoE fused gate/up (#17), FA decode (lane 026), and
   that nothing in the graph falls back to a path whose cost scales with n (e.g. per-column re-decode, PP GEMM tiles).
   Report per op: cost(n)/cost(1) for n = 1..5 from code + uiCA/cost model.
3. **Model the gain** with `tools/costmodel.py` (extend it: `--spec n_draft,acceptance` → bytes/token, t/s, incl. drafter
   bytes and KV traffic): DSV4.1 d26 with DSpark n_max 2/3/4 at acceptance 0.5/0.7/0.85, GLM q4k with MTP n=1/2, on the
   recommended NUMA config (experts ×2, hier barrier). Pick and document defaults (adaptive n per D?/PLAN §2.6 "shallow,
   adaptive") — but **do not** change server defaults in this PR beyond what's needed to make spec work; propose them.
4. Fix only what blocks correctness or forces a slow path; list deeper work (adaptive n, tree verification, drafter on its
   own NUMA node) as follow-ups.

## Oracle / proof
- Token-identical greedy outputs (spec on vs off) for DSpark, MTP, n-gram on tiny models under SDE `-snb` (`-t 1`/`-t 2`),
  via `bash scripts/oracle-run.sh --sde -- ...`.
- `bash scripts/gate.sh` PASS on your branch.
- Cost-model table (t/s vs n_draft × acceptance) and per-op cost(n)/cost(1) table in the PR.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads. Never a real big model
  (D29/D30) — tiny random-weight models only; acceptance rates for real models come from published numbers (cite) and
  are inputs to the model, not measurements.

## Done when
All three methods lossless on CPU, verification batch on the small-n paths (or documented gaps with follow-ups), modelled
gain table, proposed defaults.
