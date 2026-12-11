# 058 — Upstream scan: DSV4.1 / GLM-5.3 / CPU-correctness fixes since 39e0748 worth cherry-picking

Research + cherry-picks · branch `task/058-upstream-scan` · Opus lane · UPSTREAM.md, D21.

## Why
Our base is mainline 39e0748 (2026-12-10) with no regular sync. Since then upstream may have fixed DSV4.1 / GLM-DSA model code, GGUF loading,
the KV caches, speculative decoding (DSpark/MTP), server bugs, or CPU-backend correctness — all in scope for cherry-picks (UPSTREAM.md).

## Work
1. Read the public ggml-org/llama.cpp history after 39e0748 (GitHub, `gh api` / web — public repo, read-only; never push there) and list
   commits touching: `src/models/deepseek4*`, `glm-dsa`, `llama-kv-cache-dsv4*`, `common/speculative*`, `tools/server`, `ggml/src/ggml-cpu`
   (correctness, not AVX2/AVX-512/ARM perf), `gguf`, `llama-model-loader`, MXFP4/MXFP8. For each: what it fixes, whether our tree has the bug,
   conflict risk with our changes (we changed ggml-cpu heavily), recommendation.
2. Cherry-pick the clear wins per UPSTREAM.md's method (`git format-patch` from a local clone in tmp/, `git am -3`, `upstream: <sha>` in the
   message), one commit each, each with a test or a tiny-model check that shows the fix; leave risky ones as a list.
3. `bash scripts/gate.sh` PASS; tiny models only; builds/runs via the locks.
