# 025 — Q4_K TG path: SNB repack with fp32 scales + GEMV kernel (GLM-5.3 priority)

Wave B · branch `task/025-q4_K-tg-kernel` · PLAN §2.3/§2.4, D4, D11 (GLM-5.3 matters).

## Why
GLM-5.3 Q4_K (Unsloth Q4_K_XL-class) ≈ 23.1 GB/token; Q4_K is ≈ 90 % of those bytes. Today
`ggml_vec_dot_q4_K_q8_K` (`ggml/src/ggml-cpu/arch/x86/quants.c` ~:2167) on AVX1 unpacks 6-bit sub-block
scales/mins per 256-block with scalar-heavy code, looks up the fp16 `d`/`dmin` through the 256 KB table
(`docs/research/fp16-audit.md` item 1), and handles one row at a time. Cost model v2 (#10): GLM q4k compute ceiling
11.2 t/s with fp16-scale LUTs vs 15.9 after an fp32-scale repack, memory bound ≈ 4.2–5 t/s — the kernel must keep
≥ 2× margin over memory on 8 cores/socket including HT effects, and K-quant scale unpacking is the classic SNB p0
hog (`docs/research/ik-llamacpp-cpu.md` §5.4).

## Work
1. Design note `docs/research/kernel-q4_K-tg.md`: layout (e.g. Q4_K_R4: 4 rows interleaved per 256-block, nibbles
   pre-arranged, the 8 sub-block scales and mins **pre-multiplied into int16 or fp32** at load, `d`/`dmin` fp32),
   activation side (`q8_K` from `quantize_row_q8_K` — task 019 makes it AVX1; bsums for the min correction),
   inner loop (pmaddubsw + pmaddwd with int16 scales, fp32 accumulate), port budget, bytes/weight incl. scales
   (keep within +3 % of 4.5 bpw or justify).
2. Repack at load into the SNB repack buffer type (task 008's `GGML_REPACK_MXFP4_R4_SNB` path in
   `ggml/src/ggml-cpu/repack.cpp`; Q8_0 lane 020 adds its own type in parallel — keep your type separate, rebase
   before the PR). `MUL_MAT` and `MUL_MAT_ID` (GLM experts are Q4_K).
3. GEMV kernel n = 1..4 columns, 4 rows per pass, no per-block horizontal adds; fallback for n > 4.

## Oracle / proof
- Own unit test (like `tests/test-mxfp4-repack.cpp`): repacked kernel vs plain `ggml_vec_dot_q4_K_q8_K` vs a scalar
  reference, many shapes, `MUL_MAT_ID` too; integer parts bit-identical; under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`. If task 023 (`test-backend-ops --repack`) is on main, also run
  `test-backend-ops -b CPU --repack -o MUL_MAT -p "type_a=q4_K"` (+ MUL_MAT_ID).
- `test-backend-ops -b CPU -o MUL_MAT -p "type_a=q4_K"` (plain path unchanged) + `test-quantize-fns` under SDE.
- KLD: tiny `glm-dsa` Q4_K and `llama` Q4_K models (`.dev/models/tiny/`) repack vs `--no-repack`, same flags;
  mean KLD within noise (`scripts/kld.sh` if 003 merged, else `llama-perplexity --kl-divergence`).
- uiCA `-arch SNB` (Athlon) old vs new: cycles and p0 uops per 256×4 weights; compute ceiling on the target vs the
  memory bound (cost model).
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads.

## Budget
Q4_K at 30 GB/s/socket on 8 cores needs ≈ 2.3 weights/cycle/core (4.5 bpw); target ≥ 4.6 (2× margin).

## Done when
Design note + repack + kernel, oracles green, uiCA table and compute-vs-memory margin in the PR.
