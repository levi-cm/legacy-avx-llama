# 082 — FA decode on q8_0 K/V: keep the V accumulators in registers across keys (p4-store-bound V-MAD)

M2 · kernel · branch `task/082-fa-decode-vacc` · Astra lane (user request 2026-12-11)

## Why
#45 (`docs/research/kernel-margins.md`): the decode V multiply-add of the heads-as-columns kernel (#28, now with #66's KV split) is
**store-port bound** — 16 × 256-bit stores per 32 cycles, margin 0.77 at H = 4, 0.38 at H = 8 — because every key's `VKQ += p·V`
updates are written back to memory. GLM-5.3's `attn_core` is ≈ 13 % of its 128K token (#56) and compute-bound.

## Work
Block the V accumulation over keys (e.g. 4–8 keys per pass) with the VKQ slice for the current DV block held in ymm registers, so stores
happen once per block. Per-element summation order over keys must stay the same as today → **bit-identical** output (prove it).
AVX1 only. Keep #66's chunking, sinks, sparse column list (#35) and batch invariance. uiCA/llvm-mca before/after on the GCC loop (Athlon)
and MSVC.

## Oracle / proof
`test-fa-q8_0-hc`, `test-backend-ops -o FLASH_ATTN_EXT` decode cases (native full + SDE subset), bit-identical logits vs main on tiny
`glm-dsa` / `deepseek41` (q8_0 KV, ubatch 1).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11 (incl. 10b: delete `.dev/build-*` and `tmp/` when done). Builds only via
`bash scripts/snb-build.sh .dev/build-snb <targets>` (lock, ≤ 2 × -j4; refuses below 30 GB free disk); every test / SDE / model run
via `bash scripts/oracle-run.sh [--sde] -- ...` (lock), 1–2 threads, tiny models only (D29, D30: no big models, target speed only from
models / uiCA / llvm-mca). `bash scripts/gate.sh` PASS on the final head (it includes `scan-objects`, `linux-syntax-check`,
`graph-ref-check`, `numa-spec-invariance`, `server-lan-check`).
