# 046 — Explain the DSV4.1 FA-prefill KLD residual (#34 follow-up)

Investigation + fix if a bug · branch `task/046-fa-prefill-residual`.

## Why
#34's SNB FA prefill keeps Q in fp32 (main rounds Q to q8_0 per dot). Emulating main's rounding brought glm-dsa's KLD vs main to
0.0008, but **deepseek41 only to 0.038** — unexplained. Either another numeric difference exists in the DSV4 path (sinks, the
compressed-KV / SWA mask, `kv_rows`, scale handling, softmax on masked rows) or there is a bug only the DSV4 shapes hit.

## Work
1. Reproduce on tiny `deepseek41` (`.dev/models/tiny/`): per-node diff between `GGML_FA_PREFILL_SNB=0` and `=1` (with the Q-rounding
   emulation from #34's PR, or by temporarily forcing it) — find the first FLASH_ATTN_EXT node whose output differs beyond fp32-order
   noise, and which rows/heads (`LLAMA_OP_DUMP` / a debug env, off by default).
2. Explain it with file:line. If it is a bug, fix it with a regression case in `tests/test-fa-prefill-snb.cpp` and
   `test-backend-ops` FA cases for the DSV4.1 shapes; if it is a legitimate numeric difference, document it in
   `docs/research/prefill-snb.md`.
3. `scripts/kld.sh` (#37) numbers before/after; `bash scripts/gate.sh` PASS.

## Done when
The residual is explained (and fixed if a bug), with evidence in the PR.
