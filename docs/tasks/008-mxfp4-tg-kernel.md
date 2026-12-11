# 008 — MXFP4 TG path: SNB repack-at-load + GEMV kernel (first kernel priority, D26)

Wave B · branch `task/008-mxfp4-tg-kernel` · PLAN §2.3/§2.4 · difficulty: high (Opus lane).

## Why
DSV4.1 Flash routed experts are native MXFP4 (D26 first model file: MXFP4 experts + Q8/FP8 rest). Routed
experts are ~45–55 % of bytes/token, so the MXFP4 GEMV (batch 1, `MUL_MAT_ID` with n=1 per expert) is the
single most important kernel. TG is memory-bound only if the kernel keeps up with ~30 GB/s/socket on
8 cores → ~2.5 weights/cycle/core at 4.25 bpw (`docs/research/target-hardware.md` §4).

## Current state
- `ggml_vec_dot_mxfp4_q8_0` (`ggml/src/ggml-cpu/arch/x86/quants.c` ~:1000): pshufb LUT + E8M0 scale,
  AVX1 path exists; one row at a time (nrc=1), per-block scale handling, horizontal sums per row.
- `repack.cpp` has an extra-buffer-type repack framework (`tensor_traits`, `extra_buffer_type`
  ~:4550-5240) but every x86 layout there is **AVX2-gated** (`ggml_backend_cpu_repack_buffer_type`,
  gates ~:4930-5110), so nothing repacks on SNB.
- Research: `docs/research/ik-llamacpp-cpu.md` §1.2 (ik `_R4/_R8` layouts), §4 (SNB execution model),
  §5.1 (GEMV design: pshufb LUT, unsigned-offset trick + bsum correction, multi-row, hadd-free),
  §5.4 (decode cost per format).

## Work
1. **Design note** `docs/research/kernel-mxfp4-tg.md` (short): chosen layout (e.g. MXFP4_R4: 4 rows
   interleaved per 32-element block, nibbles pre-arranged for one `pshufb` per 16 bytes, E8M0 scales
   pre-converted to fp32 per row-block, 32/64 B-aligned), activation side (q8_0 / q8 with fp32 scale
   and precomputed block sums), inner loop instruction list, port assignment and uiCA estimate,
   bytes/weight incl. scales, why it is or isn't memory-bound on the target at 8 cores/socket.
2. **Repack-at-load (D4)** for MXFP4 on SNB: enable the extra buffer type for AVX1 builds for this layout
   only (no AVX2 code; leave existing AVX2 layouts untouched), repack in `set_tensor`, fall back to the
   plain path for shapes that don't fit. Must work with `MUL_MAT` and `MUL_MAT_ID` (experts).
3. **GEMV kernel** (n = 1..4 columns, TG and the 1–3 stream case, D1): AVX1 float + 128-bit integer only.
   Multi-row (4 rows per pass), accumulators in fp32 `__m256`, no per-block horizontal adds, one final
   reduction per 4 rows. Keep a GEMM fallback (n > 4) via the existing path.
4. uiCA (`-arch SNB`, on the Athlon, see `docs/tasks/README.md` item 7; toolchain under
   `/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain/`) on the
   inner loop body (no `ret`, see REPORT.md caveats): cycles per 32×4 weights, p0 uops per weight.
   Compare with the current `ggml_vec_dot_mxfp4_q8_0` loop the same way.

## Oracle / proof
- `test-backend-ops -b CPU -o MUL_MAT -p "type_a=mxfp4"` and `-o MUL_MAT_ID -p "type_a=mxfp4"` under SDE
  `-snb` (single worker), all OK (this compares against the CPU reference path).
- `test-quantize-fns` under SDE.
- KLD: if task 003 (`scripts/kld.sh`, tiny models in `.dev/models/tiny/`) is on `main`, run tiny
  `deepseek41`/`qwen3moe` MXFP4-expert models: your build vs main build, mean KLD within the noise floor
  documented by 003; else compare `llama-perplexity` on a tiny MXFP4 model against main's build and
  state that the full KLD check is pending.
- `snb_scan.py` clean (if 001 merged) + SDE runs.
- PCAlina builds only via `scripts/snb-build.sh` (lock, -j4); every run 1–2 threads (D29).

## Budget
The kernel must sustain ≥ 2.5 weights/cycle/core on SNB by uiCA (≈ 30 GB/s/socket at 8 cores, i.e.
memory-bound), aim for ≥ 4 (margin for HT and prefetch). Report p0 uops per 32 weights. If the budget is
not reachable, say why with the uiCA output.

## Done when
Design note + repack + kernel merged-ready, all oracles above green, uiCA table old vs new in the PR.
