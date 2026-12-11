# 036 — 1–3 parallel streams on SNB: small-n paths, slot KV, server defaults (D1)

Wave B · branch `task/036-multi-stream-serving` · D1 (1–3 parallel streams; 80 % single stream), D7, D27.

## Why
With `llama-server -np 2..3`, each decode step batches the next token of every active slot into one ubatch of n = 2–3
columns. On this memory-bound box the SNB GEMV kernels read each weight once for up to 4 columns (#8 MXFP4; Q8_0 / Q4_K /
Q6_K / IQ4 lanes 020/025/034/035 follow the same n ≤ 4 shape), so a 2nd and 3rd stream should cost almost no extra weight
bytes — aggregate throughput ≈ 2–3× single-stream minus attention/KV. Nobody has checked that the server's decode batch
actually stays on those paths (vs. falling into PP tiling, per-sequence splits, or a mask path that scales with n), nor how
the DSV4.1/GLM KV caches (`src/llama-kv-cache-dsv4.cpp`, MLA) behave with 3 sequences.

## Work
1. Trace the decode step with 1, 2, 3 active slots on tiny `deepseek41`, `glm-dsa`, `qwen3moe` (`.dev/models/tiny/`):
   ubatch shape, which kernel each MUL_MAT / MUL_MAT_ID / FA node hits (use `LLAMA_OP_DUMP` #3 + a counter or log behind an
   env flag, off by default), whether experts are gathered per token (MUL_MAT_ID with n tokens × top-k → per-expert n ≤ 3)
   and whether anything scales with n in bytes. Table: op × n → path, cost(n)/cost(1) (code + cost model).
2. Fix only what forces a slow path for n = 2..3 (small, bit-exact or KLD-checked), list the rest.
3. Correctness: greedy outputs of 3 concurrent requests with `-np 3` identical to the same 3 prompts run one at a time
   (`--temp 0`, same seed), for all three archs; under SDE at least once.
4. Cost model: aggregate TG t/s for 1/2/3 streams for DSV4.1 d26 and GLM q4k on the recommended NUMA config (extend
   `tools/costmodel.py` with `--streams n`; coordinate with lane 031, which adds `--spec` — rebase and keep both).
5. Propose server defaults for the kit (`kit/serve.sh` / `server.env`: `-np`, `--ctx-size` per slot vs total with 128K
   per stream, D2) — document, don't change kit defaults in this PR beyond comments.

## Oracle / proof
Token-identical outputs (concurrent vs sequential) under SDE via `bash scripts/oracle-run.sh --sde -- ...` (server bound to
127.0.0.1, high port, killed after; ≤ 2 threads); op/path table; cost-model table; `bash scripts/gate.sh` PASS. Builds via
`scripts/snb-build.sh` (lock, `GGML_OPENMP=OFF`), runs via `scripts/oracle-run.sh` (lock). API key rules (#5): loopback binds
need no key; never commit keys.

## Done when
Path table + identical-output proof + cost-model table + proposed defaults in the PR; any small fixes merged-ready.
