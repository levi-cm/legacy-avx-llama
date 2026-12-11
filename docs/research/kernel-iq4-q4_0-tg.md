# Q4_0 / IQ4_NL / IQ4_XS TG kernels for Sandy Bridge: R4 repack + GEMV (task 035)

Code:
- `ggml/src/ggml-cpu/repack.{h,cpp}`: layouts, activation packing, scalar reference kernels, three traits types.
- `ggml/src/ggml-cpu/arch/x86/repack.cpp`: AVX1/SSSE3 GEMV `ggml_gemv_{q4_0,iq4_nl,iq4_xs}_r4_snb`.
- `tests/test-iq4-q4_0-repack.cpp`.
Active only in `__AVX__ && !__AVX2__` builds (the SNB build); every other build keeps its existing paths.

This is task 008's MXFP4 R4 pattern (`docs/research/kernel-mxfp4-tg.md`) applied to the three non-K 4-bit
formats: same 4-row interleave, same activation pair layout, same kernel skeleton, different codebook and scale
handling. Protocol item 6a (bytes rule) is the design constraint: **all three layouts are byte-for-byte the plain
GGUF size**, so `nb[]`, the expert row offsets, the allocator and the loader are untouched, and no TG bytes are
spent on decode convenience.

## 1. Layouts (byte-neutral, 6a)

Per group of 4 rows, which is exactly `4 * nb01` bytes, the same as the four plain rows:

**Q4_0 and IQ4_NL** (`block_q4_0` / `block_iq4_nl` = `d` fp16 + 16 nibble bytes, 18 B per 32 weights), `nb = n/32`:

| part | bytes | content |
|---|---|---|
| `d16[nb][4]` | 8 / block | row `r`: the fp16 block scale `d`, as stored in the GGUF |
| `qs[nb][64]` | 64 / block | byte `16L + 4r + c` = row `r`, plain `qs[4L + c]`; low nibble k = `4L+c`, high nibble k = `16+4L+c` |

72 B per 128 weights = **4.5 bpw, exactly the plain size**. (fp32 scales would have been 5.0 bpw = +11 % DRAM
traffic, i.e. ≈ −10 % TG on a memory-bound kernel; 008 rejected the same option for MXFP4.)

**IQ4_XS** (256-element super-blocks, `d` fp16 + `scales_h` + 4 × `scales_l` + 128 nibble bytes = 136 B per row):

| part | bytes | content |
|---|---|---|
| `d16[4]` | 8 / super-block | row `r`: the fp16 super-block scale |
| `ls[8][3]` | 24 / super-block | 6-bit sub-block scale of sub-block `i`, row `r` = bits `6r..6r+5` of the little-endian 24-bit word `i` (the GGUF `ls` value, `-32` applied in the kernel) |
| `qs[8][64]` | 512 / super-block | sub-block `i`: the 64-byte pattern above (8 × 32 weights) |

8 + 24 + 512 = 544 B per 4 rows × 256 weights = **4.25 bpw, exactly the plain size**. Keeping the 6-bit packing
costs the kernel a bit-field expansion (§4) but saves 0.25 B/weight versus unpacked int8 scales (544 → 584 B,
+7.4 %). At 4.25 bpw a core needs 2.39 weights/cycle for 1.29 B/cycle of DRAM (30 GB/s per socket over 8 cores at
2.9 GHz), so +7.4 % bytes would have been a direct TG loss.

**Activations.** Q4_0 and IQ4_NL reuse the MXFP4 q8_0 pair layout (`GGML_Q4_R4_SNB_ACT_PAIR` = 320 B per block
pair: pre-broadcast k-quads at +0, `dy` at +256, the unsigned-offset correction at +288). The quantizer is the
plain path's `from_float` for Q8_0, so **every integer dot product is bit-identical** to
`ggml_vec_dot_q4_0_q8_0` / `ggml_vec_dot_iq4_nl_q8_0`; only the fp32 summation order differs. IQ4_XS uses the plain
path's q8_K quantizer (`vec_dot_type` of IQ4_XS) in a 1088-byte super-block area (64 pre-broadcast quads + the fp32
`d` ×4), so its integers are bit-identical to `ggml_vec_dot_iq4_xs_q8_K`. The offset correction is `8·Σq8` for
Q4_0's `(q - 8)` and 0 for the signed IQ4 codebook; IQ4_XS needs none because its codebook signs are handled
explicitly (§2).

## 2. Decode per 32-weight block and 4 rows (128 weights)

| format | nibble → value | widening | scale |
|---|---|---|---|
| Q4_0 | identity (no `pshufb`), unsigned 0..15 | 4 `pmaddubsw` summed in int16 (8 · 15 · 127 = 15240 < 32767), one `pmaddwd` | `-8·Σq8`; fp16 `d` per row |
| IQ4_NL | `pshufb` into the signed codebook, then `psignb` pairs: `|v|` for the unsigned `pmaddubsw` operand and `sign(v)·y` for the signed one | every `pmaddubsw` widened immediately (`pmaddwd` with ones): the codebook spans −127..113, so 4 products per int16 lane would overflow | fp16 `d` per row |
| IQ4_XS | as IQ4_NL | as IQ4_NL, but `pmaddwd` with the 6-bit sub-block scale instead of ones: the scale costs 0 uops | fp16 `d` per 256-block × q8_K `d`, applied once per super-block |

The ik §5.1 idea of biasing the codebook into unsigned bytes does **not** work for the IQ4 LUT: it spans 241 values,
so a 2-product `pmaddubsw` already saturates int16 (`2 · 241 · 127 > 32767`). The sign trick is the cheap option:
2 `p15` uops per `pmaddubsw`, on a port pair with 2/cycle throughput (SNB `pshufb`/`psignb` = `p15`, 0.5 cyc).

**p0 uops per 32 weights** (`pmaddubsw`, `pmaddwd`, `psrlw`, `vmulps` only; SNB p0 = 1/cycle):

- Q4_0: 4 `psrlw` + 8 `pmaddubsw` + 2 `pmaddwd` = **14** (plus ~2 for the fp16 scale conversion).
- IQ4_NL: 4 `psrlw` + 8 `pmaddubsw` + 8 `pmaddwd` = **20**.
- IQ4_XS: 20 as IQ4_NL, plus ~2 amortized for the scale extraction and conversion per super-block.

## 3. fp16 block scales: converted in the loop, not at repack

The scales stay 2 bytes and are widened in registers by `q4_r4_snb_f16x4()`, which is **bit-identical** to
`GGML_CPU_FP16_TO_FP32` (= `ggml_compute_fp16_to_fp32` = the `ggml_table_f32_f16` entry), including subnormals,
±0 and NaN payloads: it is the same formula (normals `bits((mag<<13) + 0x70000000) · 2^-112`, denormals
`bits(mag | 0x3F000000) - 0.5`, select on exponent 0, sign OR-ed in), 15 instructions per 4 values with 2 of them
on p0. That removes the 256 KB `ggml_table_f32_f16` lookups that the plain AVX1 loops do per block
(`docs/research/fp16-audit.md` item 1/3) without adding a byte.

`simd-fp16-snb.h`'s `ggml_snb_f16_to_f32_x8` (task 006) is the same thing but 30 instructions per 8 values because
it also reproduces the fp32→fp16 rounding path; the kernel here needs fp32 only, so it uses the leaner
transcription of the scalar formula (same result, verified by the unit test against the plain path).

## 4. IQ4_XS 6-bit sub-block scales

`iq4_xs_r4_snb_ls()` expands one 24-bit word into the `pmaddwd` operand `[s0,s0,s1,s1,s2,s2,s3,s3]` with pure
vector code: one `vmovd`, three uniform `psrld` (0/6/12/18 = 0/6/12/18 via three shifts of the same dword), four
`pand 63`, `punpck`-tree to four dwords, `psubd 32`, then `pshuflw`/`pshufhw` to duplicate each low 16 bits
(≈14 uops, 3 of them on p0, per sub-block = per 128 weights). The first version built the vector with scalar
`movzbl`/`shl`/`or` and a stack round-trip (≈30 uops); uiCA went from 0.283 to 0.241 cycles/weight on that change
alone.

## 5. uiCA / llvm-mca (SNB)

Loop bodies extracted from the gcc 14.2 `-O3 -march=sandybridge` object without `ret` (mkloop on the Athlon), run
with uiCA `-arch SNB` and llvm-mca 21.1.8 `-mcpu=sandybridge`. All numbers assume L1 hits; "w" = weight·columns per
iteration, so `w/cyc` is directly comparable across unroll factors and n.

| kernel | w / iter | uiCA cyc/iter | cyc / w | **w / cycle** | mca RThroughput |
|---|---|---|---|---|---|
| **old** `ggml_vec_dot_q4_0_q8_0` AVX1 loop | 64 | 15.43 | 0.241 | 4.15 | 14.0 |
| **new** Q4_0, n=1 | 256 | 38.40 | 0.150 | **6.67** | 34.0 |
| new Q4_0, n=2 | 512 | 62.50 | 0.122 | 8.19 | – |
| new Q4_0, n=4 | 1024 | 112.50 | 0.110 | 9.10 | – |
| **old** `ggml_vec_dot_iq4_nl_q8_0` AVX1 loop | 64 | 16.23 | 0.254 | 3.94 | 14.5 |
| **new** IQ4_NL, n=1 | 256 | 56.00 | 0.219 | **4.57** | 49.8 |
| new IQ4_NL, n=2 | 512 | 91.50 | 0.179 | 5.60 | – |
| new IQ4_NL, n=4 | 1024 | 162.75 | 0.159 | 6.29 | 148.0 |
| **old** `ggml_vec_dot_iq4_xs_q8_K` AVX1 loop | 256 | 70.50 | 0.275 | 3.63 | 61.3 |
| **new** IQ4_XS, n=1 | 128 | 30.83 | 0.241 | **4.15** | 26.3 |
| new IQ4_XS, n=2 | 256 | 51.75 | 0.202 | 4.95 | 45.0 |
| new IQ4_XS, n=4 | 512 | 89.25 | 0.174 | 5.74 | 81.3 |

- **Margin over the memory bound** (the only thing that matters for TG on the target): a core must consume
  2.29 weights/cycle at 4.5 bpw (Q4_0, IQ4_NL) and 2.39 at 4.3125 bpw (IQ4_XS). The kernels do **2.8× / 1.9× /
  1.7×** that at n=1 (the TG case) and 2.4-4× at n=2..4, so TG stays memory-bound with the 1.5× margin protocol
  6a requires, and p0 use is 40-60 % of the TG budget.
- **vs the plain loops**: 1.6× (Q4_0), 1.16× (IQ4_NL), 1.14× (IQ4_XS) fewer cycles per weight at n=1 — and the
  plain loops additionally pay 2 fp16 table lookups per 64 weights per row (4 per block pair), which uiCA models
  as L1 hits and which in reality thrash a 256 KB table (`fp16-audit` item 2), plus one `hsum` and a call per row.
- Q4_0 is the fastest because the codebook is linear: no `pshufb`, no `psignb`, 4 `pmaddubsw` chained in int16.
- IQ4_NL/IQ4_XS are p15-bound (`pshufb` + `psignb` at 0.5 cyc each: 24 p15 uops per 128 weights for IQ4_NL), not
  p0-bound; that is the price of a 241-wide signed codebook (§2).

## 6. Correctness

`tests/test-iq4-q4_0-repack.cpp`, 312 cases, 1 and 2 threads, natively and under SDE `-snb`:
- MUL_MAT: k ∈ {32, 96, 256, 2880} (Q4_0/IQ4_NL) and {256, 768, 1024, 3072} (IQ4_XS), n ∈ {4, 12, 36},
  m ∈ {1..5, 8, 17}, k=1024 n=1028 m=1/9, batched src1 (b2 = 2).
- MUL_MAT_ID: broadcast (n11 = 1) and per-slot (n11 = n_used) src1, 1/2/3/9/33 tokens, and **duplicate expert ids**
  (two ids in one token row) — that last case needs the `n_as × n_ids × n_tok` row map (§7).
- Refused shapes (rows not a multiple of 4) checked for all three formats.
- Three paths compared: plain buffer (old vec_dot), CPU_REPACK SIMD, CPU_REPACK `use_ref` (scalar kernel on the
  same repacked layout). Max NMSE 1e-14.
- The test also decodes the plain GGUF blocks in **double precision** (no ggml code paths) and checks both device
  paths against it: plain and repacked agree with the independent reference to the same 3e-5 (activation
  quantization noise), which is what caught the one layout bug in this task (6-bit scales stored as two's
  complement while the kernels read them as an offset-by-32 field).

## 7. Notes / traps found

1. **Duplicate expert ids**: `ggml_compute_forward_mul_mat_id` sizes its row map `n_as × ids->ne[0] × ids->ne[1]`
   because one token row may name the same expert twice. The #8 traits allocate `n_as × n_tok` (also in the 022 GLU
   fusion) — that overflows and corrupts memory for such ids (`tbo.sh --repack` MUL_MAT_ID `dup=1` cases fail with
   ERR ≈ 0.14). Task 035's traits size the map like ggml does; **#8 and 022 still have this bug** (reported as a
   follow-up, not fixed here).
2. Only the 4-row-group interleave is used (`ne[1] % 4 == 0`, and `ne[0] % 256 == 0` for IQ4_XS); anything else is
   refused in `supports_op`, so the loader keeps those tensors in the plain buffer.
3. n > 4 columns are processed as 4-column chunks over row tiles that keep ~64 KiB of weights in L2 (008's `run()`),
   not the #21 GEMM: the PP GEMM is written for the MXFP4 codebook/E8M0 scales and porting it to the IQ4 codebook is
   a follow-up (TG is the M1 target and TG is n=1..3).
4. No GLU fusion for these formats (022 is MXFP4-only); same follow-up argument.

## 8. KLD (repack vs `--no-repack`, same flags)

`llama-perplexity --kl-divergence`, base = plain path, test = repacked path, `-c 128 --chunks 8 -t 2 -tb 2 -b 128`,
text = `docs/research/*.md` + `docs/PLAN.md`. Mean KLD (median) at `-ub 128`:

| model (all tensors at that format) | Q4_0 | IQ4_NL | IQ4_XS | plain ub1 vs ub128 (same model, no repack) |
|---|---|---|---|---|
| tiny-llama (dense) | 0.0014 (0.0012) | 0.0010 (0.0009) | 0.0027 (0.0024) | 0.0014 / 0.0011 / 0.0031 |
| tiny-qwen3moe (MoE) | 0.035 (0.0014) | 0.020 (0.0008) | 0.0065 (0.0012) | 0.0022 / 0.0036 / 0.018 |
| tiny-deepseek41 (MoE) | 0.023 (0.0017) | 0.058 (0.0018) | – | 0.021 / 0.082 / – |

Floor (plain vs plain, same flags): −1e-6. The dense model and deepseek41 are at or below the noise of an unchanged
batch split; the qwen3moe **medians** are at the noise too, but its **means** for Q4_0/IQ4_NL sit above it, driven by
outlier tokens of a random-weight model whose next-token distribution is nearly uniform (PPL 4.7e6, same-top-p
96.6 % vs 97.4 % for IQ4_XS). Nothing in the integer path differs (it is bit-identical, §1), so this is fp32
summation order (2-block `ymm` lanes + one `lo+hi` fold per 4-row group versus the plain loop's per-block `sumf`).
Open question in the PR: acceptable, or should n=1 mirror the plain accumulation order?
