# 014 — SNB-friendly bf16 paths (bit-exact)

Wave B · branch `task/014-bf16-snb-paths` · PLAN §2.4 (fp16-free → bf16/fp32), research
`docs/research/ik-llamacpp-cpu.md` §3.2 last bullet.

## Why
DSV4.1 keeps the router/gate (BF16 [384,5120] per layer, ×40), the compressor, the indexer K and (native
files) embed/head in BF16. Mainline's AVX1 bf16 dot (`ggml/src/ggml-cpu/vec.cpp` `ggml_vec_dot_bf16`,
the `__AVX__` branch ~:172-200) widens bf16 with `pmovzxwd` + `pslld 16` + `vinsertf128`. On SNB `pslld`
and `pmovzxwd` compete for port 0 with `vmulps` (p0) — the FP multiply is the bottleneck of the loop.
`punpcklwd/punpckhwd zero, x` (p1/p5 on SNB, check `docs/toolchain/snb-instructions.csv`) gives the same
fp32 bits with no p0 uop.

## Work
1. Inventory every bf16↔fp32 conversion on the AVX1 build in `ggml/src/ggml-cpu/` (`vec.cpp`, `vec.h`,
   `simd-mappings.h`, `ops.cpp` get_rows/cpy/set_rows, `ggml-cpu.c` `ggml_cpu_fp32_to_bf16` /
   `ggml_cpu_bf16_to_fp32`, the bf16 `from_float` used to quantize src1 for bf16 matmuls, llamafile sgemm
   bf16 gate). Table in the PR: site, AVX1 implementation today, p0 uops per 8 values.
2. Replace the widening with `punpck{l,h}wd` against zero on the AVX1 branch (keep AVX2/AVX-512 branches
   untouched). Vectorize `ggml_cpu_bf16_to_fp32` and `ggml_cpu_fp32_to_bf16` for AVX1 if they are scalar
   (fp32→bf16 must keep the exact rounding of `GGML_FP32_TO_BF16`, incl. NaN handling). Keep the
   accumulation order of `ggml_vec_dot_bf16` identical → bit-identical results.
3. llvm-mca `-mcpu=sandybridge` / uiCA on the old vs new inner loop (Athlon toolchain, see
   `docs/tasks/README.md` item 7): cycles per 32 elements and p0 pressure.

## Oracle / proof
- `test-backend-ops -b CPU` under SDE `-snb`, single worker: `-o MUL_MAT -p "type_a=bf16"`,
  `-o GET_ROWS -p bf16`, `-o CPY -p bf16`, `-o SET_ROWS -p bf16` all OK.
- New exhaustive unit test (`tests/test-bf16-snb.cpp`): all 65536 bf16 → fp32 equal to the scalar macro;
  fp32 → bf16 equal to the scalar macro on all fp32 boundary classes (±0, subnormals, inf, NaN with
  payloads, round-to-even ties) + 10^8 random. Under SDE `-snb`.
- Bit-exact end-to-end: `llama-perplexity` on a tiny bf16 model (from `.dev/models/` if task 003 created
  one; else convert any < 500M model to BF16 with `llama-quantize ... BF16`), `-t 1`: identical output
  vs main's build (`--kl-divergence` KLD == 0 if `scripts/kld.sh` exists on main).
- Builds via `scripts/snb-build.sh` (lock). Runs 1–2 threads (D29).

## Budget
AVX1 bf16 dot inner loop: no p0 uops besides the `vmulps`; ≤ 1.0 cycles per 8 elements by uiCA.

## Done when
Inventory + bit-exact kernels + tests green under SDE + mca/uiCA table in the PR.
