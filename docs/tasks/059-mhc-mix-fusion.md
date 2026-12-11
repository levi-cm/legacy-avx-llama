# 059 — DSV4.1 mHC: fuse the `hc_mixes` chain (RMSNorm → hc_fn GEMV → pre/post/comb) into one CPU op

M2 · branch `task/059-mhc-mix-fusion` · Codex lane (050 landed as #43: the DSV4.1 drift was q8_0 KV + #32's reduction order,
not a bug) · builds on #13/#20 (HC_PRE/POST/COMB fused ops, AVX1 tiny ops), #3 (op inventory, `LLAMA_OP_DUMP`).

## Why
`docs/research/op-inventory.md` §8.1 #1: mHC is DSV4.1's largest node/barrier block (≈ 27 % of its ≈ 3.4k nodes per token). Every node
is one barrier (hierarchical ≈ 1.25 µs on the target, plus load imbalance), and the F32 `[hc·n_embd]` stream state makes F32 round
trips between nodes. `build_hc_mixes` (`src/models/deepseek4.cpp:356`) still emits, per mHC block (2 per layer): RMS_NORM over
`hc·n_embd` = 20480, an F32 GEMV with `hc_fn` (24 × 20480), then for `pre` and `post` an affine (`dsv4_hc_affine`), SIGMOID and
SCALE(_BIAS) each, then the fused HC_COMB. Only HC_PRE / HC_COMB / HC_POST are fused today (`cparams.fused_dsv4_hc_*`).

## Work
1. Measure first: `LLAMA_OP_DUMP` on tiny `deepseek41` (`.dev/models/tiny/`), nodes and barriers per mHC block and per token, before.
2. Add one CPU op (e.g. `GGML_OP_DSV4_HC_MIX`, same pattern and probe/`add_fused_node` wiring as `ggml_dsv4_hc_comb`) that takes
   `x`, `hc_fn`, `hc_scale`, `hc_base` and produces `pre`, `post`, `comb` (Sinkhorn included) for the block: norm, GEMV (split K or
   rows across threads as the shape demands: 24 rows don't feed 32 threads), affine, sigmoid, scales, all in one node. If it is
   clean, also fold HC_PRE into it (it consumes `pre` and `x`). Keep `cparams.fused_dsv4_hc_mix` (+ the env/probe switch like the
   existing ones) so the unfused graph stays available and `use_ref` runs the unfused reference.
3. Exactness: sigmoid via the IEEE-exact path from #13/#20; the RMS scale and GEMV order should match the unfused path where
   possible. State what differs (summation order only) and why.
4. AVX1 only (`/arch:AVX` compiles AVX2 intrinsics silently: protocol item 6). The `hc_fn` weights stay F32 (lossless rule).

## Oracle / proof
- `test-backend-ops -b CPU -o DSV4_HC_MIX` (new test cases, incl. n_tokens 1, 2, 7, 64) under SDE via `bash scripts/oracle-run.sh --sde`,
  single worker; add to `scripts/tbo.sh` SUBSET.
- `bash scripts/kld.sh` on tiny `deepseek41`: fused vs unfused, same build, same flags → **bitexact** mode if the order matches,
  else `scripts/kld-truth.sh` (#43): fused and unfused must be equally far from the F32 truth run. Use the f32 tiny model
  `tiny-deepseek41-f32.gguf` (loads again after the orchestrator's loader fix) and the q8_0 one.
- Nodes/barriers per token before vs after (op dump) and the costmodel delta for DSV4.1 d26 at 32 threads, hier barrier (D30: no
  timing from PCAlina as a target claim). PP: same node count drop at ubatch 512.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock, ≤ 2 at `-j4`); runs via `scripts/oracle-run.sh`, 1–2 threads (D29).

## Done when
One node per mHC mixes chain (or the measured best split), bit-exact or at the KLD floor vs unfused, barrier count drop and costmodel
delta in `docs/research/mhc-fusion.md`, gate green.
