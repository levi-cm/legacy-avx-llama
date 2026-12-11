# MXFP4 TG kernel for Sandy Bridge: R4 repack + GEMV (task 008)

Code: `ggml/src/ggml-cpu/repack.{h,cpp}` (layout, activation prep, scalar reference, traits),
`ggml/src/ggml-cpu/arch/x86/repack.cpp` (AVX1 kernel), `tests/test-mxfp4-repack.cpp`.
Active only in builds with `__AVX__ && !__AVX2__` (the SNB build). AVX2 builds keep `mxfp4_8x8`.

## 1. Layout (repack at load, D4)

MXFP4 tensors with `ne[1] % 4 == 0` go to the CPU_REPACK buffer; others stay plain (the loader asks
`supports_op`, which returns false, so they get the normal buffer and the old `vec_dot` path).
`MUL_MAT` (2D) and `MUL_MAT_ID` (3D experts) are both handled.

Per group of 4 rows (`4 * nb01` bytes, identical size to the plain rows, so experts and row offsets
are unchanged), `nb = K/32`:

| part | bytes | content |
|---|---|---|
| `qs[nb][64]` | 64 / block | byte `16L + 4r + c` = row `r`, plain `qs[4L + c]`: low nibble k = `4L+c`, high nibble k = `16+4L+c` |
| `es[nb][4]` | 4 / block | E8M0 `e` of row `r`, stored as `e > 1 ? e-1 : 0` |

**Bytes per weight: 68 B / 128 weights = 4.25 bpw, the same as plain MXFP4.** The scales stay one byte.
Converting them to fp32 at load would cost 5.0 bpw (+17.6 % DRAM traffic); bf16 would cost 4.5 bpw
(+5.9 %). In a memory-bound kernel that is a direct TG loss, so the byte is decoded in the loop instead,
without p0 uops: `punpcklbw(0, e')` = `e'<<8`, then `pavgw(x, 0)` = `e'<<7` (exact, because x is even),
then `punpck{l,h}wd(0, x)` = `e'<<23`, which is the fp32 bit pattern of 2^(e-128) = `GGML_E8M0_TO_FP32_HALF(e)`.
This costs 4 p15 uops and 1 p5 uop per 8 scales.

Deviation: `e` = 0 or 1 (block scale ≤ 2^-127, every weight < 2e-37) decodes to 0 instead of a
denormal. `e` = 255 decodes to 2^127, which matches ggml.

## 2. Activation side

Per `src1` column, quantized once per op:
- **Quantizer:** the q8_0 quantizer of the plain path (`type_traits_cpu[Q8_0].from_float`), so all
  integer dot products are bit-identical to `vec_dot_mxfp4_q8_0`. Only the fp32 summation order differs.
- **Layout:** stored in 320-byte pairs of blocks, so one pointer per column walks everything:

| offset | content |
|---|---|
| +0 | `yq[2][8][16]`: k-quad q (4 int8), repeated 4× (one copy per row). `pmaddubsw` takes it directly as a memory operand, so no `pshufd` is needed. |
| +256 | `yd[2][4]`: fp32 `d` (fp16-rounded as in `block_q8_0`), repeated 4×. One aligned ymm load per block pair. |
| +288 | `ys[2][4]`: int32 `12·Σq`, repeated 4×. This is the unsigned-offset correction. |

- **Size:** 5 B per k. K = 7168 gives 35 KB per column (L1/L2). Work is split over (column, block) units,
  so a single TG column is shared by all threads.

## 3. Inner loop (per 2 blocks × 4 rows = 256 weights, 1 column)

- **Decode:** 8 × `vmovdqu` 16 B. Low nibbles: `vpand m4`. High nibbles: `vpsrlw 4` + `vpand m4`.
  Then `vpshufb` into the LUT `kvalues_mxfp4 + 12` (unsigned 0..24). Total: 16 pand, 8 psrlw, 16 pshufb.
- **Dot:** 16 × `vpmaddubsw w, [y]` (u8 × s8).
  - 4 of them are summed with `vpaddw` per half block. The headroom is 4·2·24·127 = 24384 < 32767.
  - Each half is widened with `vpmaddwd ones`: 4 per block pair.
  - Then `vpaddd`, and `vpsubd [ys]` removes the +12 offset.
- **Scale:** E8M0 decode as in §1. `vinsertf128` joins the int32 of both blocks, then `vcvtdq2ps`,
  `vmulps dx·dy`, `vmulps` and `vaddps` into one ymm accumulator (lanes = 4 rows × 2 blocks).
- **Reduction:** none per block. At the end of a 4-row group, one `lo + hi` fold gives 4 outputs.
- **Prefetch:** `prefetcht0` 1 KB ahead, 2 per iteration. This follows design rule 8 and is untested on
  the target.

**p0-only uops per block pair** = 8 `psrlw` + 16 `pmaddubsw` + 4 `pmaddwd` + 2 `vmulps` = 30.
- That is **3.75 p0 uops per 32 weights** for n = 1.
- For n columns it is (8 + 22n) / (8n) per 32 weight·columns: 3.25 (n=2), 3.08 (n=3), 3.0 (n=4).
- The old `vec_dot_mxfp4_q8_0` AVX loop needs 13 per 64 weights = **6.5 per 32**. It runs
  `pmaddwd` after every `pmaddubsw`, plus 2 scalar `vmulss` for fp16 × E8M0 per block pair.

The p0 floor is set by the format: `pmaddubsw` per 16 weights, the nibble shift per 32 weights, and
float scaling per block. Two traps cost cycles in the first version and are fixed in the code:
1. **Indexed addressing.** SNB un-laminates micro-fused loads that use indexed addressing, so
   `pmaddubsw xmm, [base+idx*8]` costs 2 issue slots. Clang merged all streams into one scaled index.
   Fix: one pointer per stream, kept separate with an empty `asm` barrier (GNU compilers only).
2. **Unrolling.** gcc -O2 did not unroll the per-column loops. Fix: `#pragma GCC unroll`.

Batches: `MUL_MAT`/`MUL_MAT_ID` with n ≤ 4 columns (per expert for MUL_MAT_ID) call the kernel once.
- **TG and 1–3 streams (D1):** n = 1..3.
- **n > 4:** chunks of 4 columns over row tiles of about 64 KB of weights (L2), i.e. a decode-amortizing
  GEMM fallback on the same layout.
- **PP:** a real GEMM (U4S, `ik-llamacpp-cpu.md` §5.2) is out of scope here.

## 4. uiCA / llvm-mca (SNB)

The loop body is extracted from compiler asm without `ret` (see `docs/toolchain/REPORT.md`). uiCA
`-arch SNB` and llvm-mca 21 `-mcpu=sandybridge` ran on the Athlon. All numbers assume L1 hits.

| kernel / compiler | weights per iter | uiCA cyc/iter | cyc/weight | weights/cycle | llvm-mca RThroughput |
|---|---|---|---|---|---|
| old `ggml_vec_dot_mxfp4_q8_0` AVX loop, clang -O2 | 64 (1 row) | 18.17 | 0.284 | 3.52 | 14.0 |
| new v1 (indexed addressing), clang -O2, n=1 | 256 | 37.00 | 0.145 | 6.92 | 32.0 |
| **new final, gcc 14 -O3, n=1** | 256 | **33.20** | **0.130** | **7.71** | 30.3 |
| new final, clang -O2, n=1 | 256 | 34.00 | 0.133 | 7.53 | 31.0 |
| new final, gcc -O3, n=2 | 256 × 2 col | 54.00 | 0.105 / w·col | 9.48 | 52.0 |
| new final, gcc -O3, n=3 | 256 × 3 col | 78.25 | 0.102 / w·col | 9.81 | 74.0 |
| new final, gcc -O3, n=4 | 256 × 4 col | 103.00 | 0.101 / w·col | 9.94 | 96.0 |

- **n = 1 bounds (clang final):** uiCA reports Ports 30.67, Issue 26.0, DSB 17.3, and bottleneck
  "Scheduling", i.e. SNB's static port binding of `pand` onto busy p0.
- **n = 1 vs the old loop:** the new kernel needs about **2.2× fewer cycles per weight**. The old path
  also pays an `hsum` and a call per row, which is not modelled here.

## 5. Memory-bound or not (target E5-4650, `target-hardware.md` §4)

- **Bandwidth per core:** about 30 GB/s per socket realistic, over 8 cores at 2.9 GHz, is 1.29 B/cycle per
  core. At 0.531 B/weight a core must consume **2.43 weights/cycle**.
- **Kernel speed:** n = 1 does 7.7 weights/cycle. That is **3.2× headroom**, so TG stays memory-bound.
  - Margin for HT sharing, L2 misses on the activation stream and imperfect overlap.
  - Still 2× headroom against the theoretical 42.7 GB/s at the 2.7 GHz base clock (3.7 weights/cycle needed).
- **p0 per weight:** 30 / 256 = 0.117 cycles. The p0 budget of 0.41 cycles/weight at 2.43 weights/cycle
  is used to 29 %.
- **Not measured, needs the field kit:**
  - real DRAM rate per core with 8 threads per socket;
  - whether the 1 KB software prefetch helps;
  - HT on/off.

## 6. Correctness

- `test-mxfp4-repack` runs 102 cases under SDE `-snb` with 1 and 2 threads and compares 3 paths:
  repacked SIMD, repacked scalar (`use_ref`) and plain. All NMSE ≤ 1e-13.
  - **MUL_MAT:** k = 32..2880 (incl. odd block counts), n up to 1028, 1–17 columns, batched src1.
  - **MUL_MAT_ID:** broadcast and per-slot src1, 1–33 tokens.
  - **Shapes the repack refuses:** checked.
- `test-backend-ops` does not allocate weights in CPU_REPACK, so it does not cover this path.
- **KLD** on tiny `qwen3moe` and `deepseek41` MXFP4-expert models (repack vs `--no-repack` at the same
  ubatch): mean KLD 7e-6 – 7e-5. Changing only the ubatch in unchanged code gives 0.025 – 0.056. See the
  PR for the numbers.

## 7. Fused MoE gate+up+GLU (task 022)

The DSV4.1 / qwen3moe / GLM graphs run `MUL_MAT_ID(gate)`, `MUL_MAT_ID(up)`, `GLU(swiglu | swiglu_clamp)` as three
adjacent nodes. In SNB builds, `ggml_cpu_try_fuse_ops` (`ggml-cpu.c`) matches that triple (either matmul order,
`ggml_can_fuse_subgraph`: gate and up have no other consumer and are not outputs), and
`tensor_traits_mxfp4_r4_snb::compute_forward_mmid_glu` (`repack.cpp`) runs it as one op:

- **One pack, one barrier.** The activation is packed once, and one barrier publishes it and the expert row map.
- **Shared rows.** Each thread runs the same 4-row groups of the gate and up weights (the §3 kernel, unchanged)
  into an L1 scratch tile (≤ 64 groups × 4 columns × 2 = 8 KiB).
- **GLU in the epilogue.** It applies the GLU with the same element-wise functions as the GLU op
  (`ggml_vec_swiglu_f32`, `ggml_vec_swiglu_clamp_f32`) and writes only the GLU output.
- **Bit-identical.** gate/up come from the same kernel on the same packed columns, and the GLU is element-wise,
  so the output is the same as unfused (0 ulp, `tests/test-mxfp4-moe-glu.cpp`).
- **Fallback.** Unsupported cases (other GLU ops, biases/scales between, `use_ref`, plain weights) run the three
  nodes unchanged.
- **Opt-out.** `GGML_CPU_DISABLE_MOE_FUSION=1` (this fusion only), `GGML_CPU_DISABLE_FUSION=1` (all CPU fusions),
  `--no-repack` (no repacked weights, so nothing to fuse).

The weights stay two separate repacked tensors, with no load-time interleave of gate and up rows:
- the bytes, the inner loop and the p0 budget are identical either way;
- the only difference is two weight streams per thread instead of one;
- a merged tensor would need loader changes (one GGML tensor fed from two GGUF tensors through a `set_tensor`
  that requires offset 0) and graph changes (`build_moe_ffn` applies the clamp only `if (gate_exps)`, so the
  merged path would drop the DSV4.1 swiglu limit).

Per MoE layer and token, the fusion saves:
- 2 executed nodes, 3 barriers (2 node + 1 pack) and 1 activation pack;
- the F32 gate/up round trip, 2·n_ff·n_used·4 B written + read.
