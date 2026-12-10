# 020 — Q8_0 TG path: SNB repack with fp32 scales + GEMV kernel (second kernel priority)

Wave B · branch `task/020-q8_0-tg-kernel` · PLAN §2.3/§2.4, D4, D26.

## Why
D26 profile = MXFP4 routed experts + **Q8_0 for everything else**: attention (≈ 5.4 GB/token) + shared
expert (1.5 GB) + Engram wkv + head ≈ 7.9 of 12.8 GB/token on DSV4.1 (`tools/costmodel.py --model dsv41
--profile d26`). The fp16 audit (`docs/research/fp16-audit.md` item 1, merged #6) found the per-block
fp16 scale lookup inside quantized `vec_dot` (256 KB `ggml_table_f32_f16` = one SNB core's L2) costs
≈ 13–18 % of the DSV4.1 TG cycle budget; no converter can fix a scattered scalar lookup — only repacking
at load with fp32 scales (D4) can. Q8_0 is the biggest consumer.

## Current state
- `ggml_vec_dot_q8_0_q8_0` (`ggml/src/ggml-cpu/arch/x86/quants.c` ~:1437): AVX1 path, 2 blocks per
  iteration, sign trick (`mul_add_epi8_sse`), fp16 scales via table, 1 row at a time.
- Repack framework (`repack.cpp` extra buffer type) is AVX2-gated; **task 008 (Opus lane, running in
  parallel) enables an SNB repack buffer type for MXFP4**. Coordinate: put your layout + kernel in your
  own files (e.g. `ggml/src/ggml-cpu/arch/x86/snb-q8_0.{h,c}` or a section of a new SNB repack file) and
  keep the hook into the repack dispatch minimal. If 008 is merged on `main` before you open the PR,
  rebase onto its SNB repack path and reuse it; if not, implement the smallest enabling hook yourself and
  say so in the PR (the orchestrator will reconcile).

## Work
1. Short design note `docs/research/kernel-q8_0-tg.md`: layout (e.g. Q8_0_R4: 4 rows interleaved per
   32-element block, int8 quants contiguous per row-block, **fp32 scales** per row-block, 16/32 B aligned),
   activation side (q8_0 from `quantize_row_q8_0`, fp32 activation scales), inner loop instruction list,
   port assignment, bytes/weight incl. scales (fp32 scales: 36 B per 32 weights vs 34 B → +5.9 % bytes;
   compare with keeping fp16 scales pre-converted in a separate fp32 array per row-block; pick and justify).
2. Repack at load (`set_tensor`) for Q8_0 weights on the AVX1 build; works for `MUL_MAT` (attention,
   shared expert, head) — `MUL_MAT_ID` not needed for Q8_0 in D26 but must still work (fallback ok).
3. GEMV kernel for n = 1..4 columns (TG, 1–3 streams): 4 rows per pass, `pmaddubsw` with the sign trick
   or `pmaddwd` on sign-extended values — pick by uiCA, AVX1 float accumulators, no per-block horizontal
   adds, one reduction per 4 rows. Fallback for n > 4.

## Oracle / proof
- `test-backend-ops -b CPU -o MUL_MAT -p "type_a=q8_0"` (and MUL_MAT_ID with q8_0) under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`, single worker, all OK.
- `test-quantize-fns` under SDE.
- KLD: tiny `deepseek41`/`glm-dsa`/`llama` Q8_0 models from `.dev/models/tiny/` + SmolLM2-135M Q8_0 from
  `.dev/models/real/`: your build vs main's build with identical flags (KV default is q8_0 since #5),
  mean KLD within the noise floor (fp32 scales change the scale multiply order: expect tiny diffs, report).
  Use `scripts/kld.sh` if task 003 merged, else `llama-perplexity --kl-divergence-base/--kl-divergence`.
- uiCA `-arch SNB` (Athlon, `docs/tasks/README.md` item 7) on old vs new inner loop: cycles and p0 uops per
  32×4 weights.
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.

## Budget
Q8_0 at 30 GB/s/socket on 8 cores needs ≥ 1.3 weights/cycle/core (8.5 bits/weight); aim ≥ 2.5 for HT and
prefetch margin. Report p0 uops per 32 weights.

## Done when
Design note + repack + kernel, oracles green, uiCA table old vs new and the modelled share of the 13–18 %
recovered in the PR.
