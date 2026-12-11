# 039 — Long-prompt prefill on SNB: where the time goes at 8K–256K, then the top lever

M3 · branch `task/039-long-prefill` · D2 (128K–256K must stay fast), D1, D8 · difficulty: very high, judgment-heavy (Opus lane).

## Why
Cost model (#2/#10): DSV4.1 d26 PP ceiling ≈ 40 tok/s (int8 realistic, 744 GMAC/s on 4 sockets), GLM q4k ≈ 14 tok/s. A 128K
prompt would take ~55 min (DSV4.1) or ~2.6 h (GLM) at those ceilings — before attention, indexer and compressor costs that
grow with context. Nobody has a breakdown of long-prompt prefill on this box, so lanes optimise pieces (MXFP4 GEMM #21 +5 %,
fused MoE #17, indexer #16) without knowing what dominates at 128K.

## Work
1. **Model** (`docs/research/prefill-snb.md`, extend `tools/costmodel.py` with a `--prefill N` mode; lanes 031/036/037 extend it
   too — rebase and keep all): per ubatch and per prompt length {8K, 32K, 128K, 256K}, for DSV4.1 d26 and GLM q4k:
   weight GEMM MACs by type (MXFP4 experts, Q8_0 attention/shared, Q4_K/Q6_K for GLM) at the kernels' real MAC/cycle
   (uiCA numbers from #8/#21/#25/020 docs; mark assumptions), expert gathering at ubatch 512 (per-expert column counts →
   GEMM vs GEMV regime), attention prefill (CSA2 / MLA with the sparse top-k per query, causal), indexer prefill (O(n²)-ish
   scan?), compressor, KV writes, barriers per ubatch, NUMA (design B + row-sharded experts, PLAN §2.1). Output: time per
   component per prompt length, the critical path, and how it scales.
2. **Rank levers** with modelled gain and implementation cost: e.g. Q8_0 PP GEMM at the §5.2 ceiling (int16 scales, U8 path),
   MXFP4 GEMM v2 (per-256 activation scales, rejected in #21 for bytes — re-evaluate for PP only if layout can differ for PP?),
   ubatch size / threads / HT for PP (PP is compute-bound: HT may help), attention prefill kernel (heads-as-columns GEMM),
   indexer prefill, prefix KV cache reuse across requests (lossless; mainline `cache_prompt` / slot save-restore — does it work
   for the DSV4/GLM caches on CPU?).
3. **Implement the top lever** that no running lane owns (check `docs/tasks/README.md` index: 020 Q8_0 TG, 025b Q4_K, 026 FA
   decode, 030 MXFP4 GEMM merged, 032 expert row-shard, 034 Q6_K, 035 IQ4, 036 multi-stream, 037 GLM decode path), behind the
   usual proofs; list the rest as follow-up specs (I'll turn them into tasks).

## Oracle / proof
Whatever you implement: unit/kernel tests under SDE via `bash scripts/oracle-run.sh --sde -- ...`, `test-backend-ops -b CPU`
(and `--repack` where relevant) filtered subsets, KLD on tiny models (same flags both sides) or bit-exactness, `bash
scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`); runs via `scripts/oracle-run.sh` (lock),
≤ 2 threads; tiny models only (D29/D30). Bytes rule 6a applies to any weight layout. No dev-hardware timing claims (D30).

## Done when
Prefill model + ranked levers in the doc, the top unowned lever implemented and proven, follow-up specs listed.
