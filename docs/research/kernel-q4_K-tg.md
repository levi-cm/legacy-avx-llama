# Q4_K TG kernel for Sandy Bridge: byte-neutral R4 repack + GEMV (task 025)

Code: `ggml/src/ggml-cpu/repack.{h,cpp}` (layout, activation prep, scalar reference, traits),
`ggml/src/ggml-cpu/arch/x86/repack.cpp` (`ggml_gemv_q4_K_r4_snb`, AVX1 kernel), `tests/test-q4k-repack.cpp`.
Active only in builds with `__AVX__ && !__AVX2__` (the SNB build, `GGML_REPACK_Q4_K_R4_SNB`). AVX2 builds keep
`q4_K_8x8_q8_K`. Q4_K is GLM-5.3's main weight type (~90 % of its 23.1 GB/token), hence the priority (PLAN §2.3).

**The repack is byte-neutral (4.5 bpw, protocol item 6a):** the 6-bit sub-block scales/mins stay packed (12 B
per row and block) and `d`/`dmin` stay fp16. Only the *order* of the existing bytes changes. The kernel unpacks
both per block in registers, so it needs no fp16 LUT and adds no DRAM traffic — on the memory-bound target a
bigger layout would be a direct TG loss (see §6).

## 1. What the plain path costs

`ggml_vec_dot_q4_K_q8_K` (`arch/x86/quants.c:2167`) on AVX1, one row at a time (`nrc = 1`), per 256-block:

* 4 × 16-byte `pand`/`psrlw`+`pand` pairs, 16 `pmaddubsw`, **16 `pmaddwd`** (one per `pmaddubsw`, because the
  sub-block scale is applied afterwards through a broadcast int16 vector, not by `pmaddwd`), 8 `psrlw`.
* the 12 packed 6-bit scale/min bytes are unpacked per block and **per row** with the SWAR sequence
  (`shr`/`and`/`or` on 32-bit lanes, 4 `vpinsrd`), then `pmovzxbw` → 2 vectors.
* `d` and `dmin` are `ggml_half` → **two 256 KB-table lookups** (`ggml_table_f32_f16`, `fp16-audit.md` item 1)
  plus a scalar `vmulss`, per block *and per row*.
* `d` and `dmin` are accumulated in **two separate float accumulators** (main term, min term) that are only
  combined after the horizontal sum.
* one 256-bit accumulate + a horizontal sum per call (`vec_dot` is called once per (row, column)).

uiCA `-arch SNB` on the clang -O2 loop body (§5): **50.50 cycles per 256 weights = 0.197 cyc/weight, 5.07
weights/cycle**, port 0 at 50.4/50.5 = 100 % of the runtime. The 41 p0 uops per block are
16 `pmaddubsw` + 17 `pmaddwd` + 8 `psrlw`; the ~20 scalar scale-unpack uops and the two table lookups sit on
top of that, and the row-at-a-time structure cannot amortize any of the decode over more than one column.

## 2. Layout (repack at load, D4) — 144 B per row and block, 4.5 bpw

Q4_K tensors with `ne[1] % 4 == 0` go to the CPU_REPACK buffer; others stay plain (the loader asks
`supports_op`, which returns false, so they keep the normal buffer and the plain `vec_dot` path).
`MUL_MAT` (2D) and `MUL_MAT_ID` (3D experts, GLM's routed experts are Q4_K) are both handled.

A 4-row group of one 256-block occupies exactly **576 bytes = 4 × 144**, i.e. the same size as four plain
`block_q4_K`. No `get_alloc_size` hook is needed (`tests/test-q4k-repack.cpp` fails if the repacked buffer is
larger than the plain one).

| part | bytes | content |
|---|---|---|
| `qs[512]` | 512 | byte `16*i + 4*r + c` = row `r`, plain `qs[32*(i/8) + 4*(i%8) + c]` (`i = 0..31`, `c = 0..3`). One 16-byte load = 4 rows × 4 source bytes = 4 rows × 8 k. Low nibbles of load `i` → sub-block `2*(i/8)`, `k = 64*(i/8) + 4*(i%8) + c`; high nibbles → sub-block `2*(i/8)+1`, `k + 32`. |
| `sm[48]` | 48 | the four rows' 12 packed 6-bit bytes (`block_q4_K.scales[12]`), transposed into three 16-byte groups: `A[4r+j] = scales[j]`, `B[4r+j] = scales[4+j]`, `C[4r+j] = scales[8+j]` (`j = 0..3`). |
| `dm[16]` | 16 | fp16 `d[4]`, fp16 `dmin[4]` — the raw 2+2 bytes of each row's block, unconverted. |

6-bit decode, exactly `get_scale_min_k4()` of `ggml-quants.c`, with `s = sb & 3`:

```
sub-block s     : scale = A[4r+s] & 63,          min = B[4r+s] & 63
sub-block 4 + s : scale = (A[4r+s] >> 6) << 4 | (C[4r+s] & 0x0f)
                  min   = (B[4r+s] >> 6) << 4 | (C[4r+s] >> 4)
```

The A/B/C split is a pure byte transposition of the 12 bytes (still 12 B per row): it puts "the 4 rows' 4
field bytes" into one 16-byte load each, which is what makes the SIMD unpack in §4 a `psrlw`/`pand`/`por`
chain on three registers instead of a cross-row byte shuffle.

Why this is the right trade: the de-packaged variant (int8 scales/mins + fp32 `d`/`dmin`, the first revision of
this PR) was 152 B = **4.75 bpw (+5.6 %)**. Compute headroom buys nothing here — TG is memory bound in both
versions — so +5.6 % bytes on the 90 % of GLM's traffic is ≈ −5 % TG for +16 % kernel headroom nobody can spend
(§5, §6). Total cost of byte-neutrality, measured: **130.0 instead of 112.0 uiCA cycles per 1024 weights
(+16 %), i.e. 7.88 instead of 9.14 weights/cycle** (+13 extra p0 uops for the 6-bit unpack and ~+10 for the
fp16 conversion of `d`/`dmin`, minus the 8 table lookups the plain path does).

### Bytes per weight: 4.5 bpw, no delta

| item | plain (per row, per block) | repacked | delta |
|---|---|---|---|
| quants | 128 | 128 | 0 |
| scales + mins | 12 (6-bit packed) | 12 (6-bit packed, transposed) | 0 |
| `d` + `dmin` | 4 (fp16) | 4 (fp16) | 0 |
| **total** | **144 B = 4.5 bpw** | **144 B = 4.5 bpw** | **0** |

## 3. Activation side

Per `src1` column, quantized once per op with the **plain path's q8_K quantizer**
(`ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float`), so all integer dot products are bit-identical to
`ggml_vec_dot_q4_K_q8_K`; only the fp32 summation order differs. Per 256-block (`GGML_Q4_K_R4_SNB_ACT_BLOCK`
= 1104 bytes, all 16-byte aligned):

| offset | bytes | content |
|---|---|---|
| +0 | 1024 | `yq[64][16]`: quad `2*i` = q8_K quants `k = 64*(i/8) + 4*(i%8) + 0..3`, repeated 4× (one copy per row); quad `2*i+1` = the same `+32`. `pmaddubsw` takes it directly as a memory operand, so there is no `pshufd` per use. |
| +1024 | 4 | `dy` = the q8_K block scale `d` (already fp32 in `block_q8_K`) |
| +1040 | 64 | `bs[4][16]` int16: `[bs(2p), bs(2p+1)]` repeated 4×, where `bs(sb)` = sum of the 32 q8_K quants of sub-block `sb` (`bsums[2*sb] + bsums[2*sb+1]`) |

Size: 1104 B per 256 k = 4.31 B/k, i.e. 26.5 KB per column at GLM's hidden 6144 (L1/L2). Work is split over
(column, block) units, so a single TG column is shared by all threads.

## 4. Inner loop (per 256-block × 4 rows = 1024 weights, per column)

1. **Decode** 32 × 16-byte loads; `pand m4` for the low nibbles, `psrlw 4` + `pand m4` for the high ones.
   No `pshufb` and no LUT: Q4_K values are already the unsigned 0..15 that `pmaddubsw` wants.
2. **Dot**: 64 × `vpmaddubsw w_u4, [yquad]` (`u8 × s8`), 2 per load. The 8 `pmaddubsw` of one 32-value
   sub-block are chained in int16 (`vpaddw`, port 1/5). Headroom: `8 · 2 · 15 · 128 = 30720 < 32767`, so the
   chain is **exact** — no saturation, and no `pmaddwd` per `pmaddubsw`.
3. **6-bit scales/mins** (§2) are unpacked per block in registers: 3 × 16-byte loads, then
   `SL = A & 63`, `SH = (A >> 2) & 0x30 | (C & 0x0f)`, `ML = B & 63`, `MH = (B >> 2) & 0x30 | C >> 4`
   (6 shift/and/or ops, byte-parallel, all 8 sub-blocks of the 4 rows at once). `>> 2 & 0x30` moves the 2 high
   bits into the low nibble of the assembled byte in one op.
   Per sub-block pair `p` one `vpshufb` gathers the four rows of two sub-blocks into int16 lanes
   (`pmovzxbw` folds into the zeroing half of the `pshufb` mask, so the compiler emits one op), and
   `punpck{l,h}wd(x,x)` duplicates each lane pair → the `pmaddwd` scale operands
   `[sc(r0),sc(r0),sc(r1),sc(r1),…]`; a second `vpshufb` gives the min operand in row-pair order.
   **5 shuffle uops + 2 mask loads per sub-block pair.**
4. **Scale**: one `vpmaddwd(sb_sums, sc16)` per sub-block → int32 lane = row. The int16 sub-block scale makes
   the scale multiply free (the "k-quant trick"); 8 `pmaddwd` + 7 `vpaddd` per block.
5. **Min**: 4 `vpmaddwd(mins16, bsums16)` (two sub-blocks per `pmaddwd`, lane = row) + 3 `vpaddd` → the
   `− dmin · Σ m·bsum` correction, i.e. the 6-bit mins never touch the weight stream in the loop.
6. **Float**: `d`/`dmin` of the 4 rows are converted **once per block** with
   `ggml_snb_f16_to_f32_x8()` (`simd-fp16-snb.h`, merged #6): one 16-byte load → `ymm` = `[d0..d3 | dmin0..dmin3]`,
   `vextractf128` splits it. Bit-identical to `GGML_CPU_FP16_TO_FP32` / `ggml_table_f32_f16` (that header is
   tested against all 65536 fp16 inputs), so no 256 KB table is touched and nothing changes numerically.
   Then `acc += cvt(isum) · (dx ⊗ dy)` and `acc -= cvt(imin) · (dn ⊗ dy)` — 2 `vcvtdq2ps`, 4 `vmulps`,
   1 `vaddps`, 1 `vsubps`, 1 `vbroadcastss` per column.
7. **Reduction**: none. The `xmm` accumulator lanes *are* the 4 rows; the only horizontal step is the single
   4-float store per 4-row group.
8. **Prefetch**: 4 × `prefetcht0` one block (576 B) ahead. Untested on the target (design rule 8).

**p0-only uops per block (1024 weights)** = 32 `psrlw` + 64 `pmaddubsw` + 12 `pmaddwd` + 2 `psrlw` + 6 float
(2 `vcvtdq2ps`, 3 `vmulps`, 1 `vsubps`) + the share of the fp16 converter and the decode that uiCA schedules
on port 0 = **123.6** (uiCA), i.e. **0.121 cycles/weight for n = 1**. Measured with uiCA: n = 1 130.00 cyc/1024
weights, n = 2 215.50/2048, n = 3 298.25/3072, n = 4 384.75/4096 (table below).

Batches: `MUL_MAT`/`MUL_MAT_ID` with n ≤ 4 columns (per expert for `MUL_MAT_ID`) call the kernel once.
**TG and 1–3 streams (D1):** n = 1..3. **n > 4:** chunks of 4 columns over row tiles of about 64 KB of
weights (L2), i.e. a decode-amortizing GEMM fallback on the same layout. PP's real GEMM (U4S,
`ik-llamacpp-cpu.md` §5.2) is out of scope here.

## 5. uiCA / llvm-mca (SNB)

Loop bodies extracted from compiler asm without `ret` (see `docs/toolchain/REPORT.md`), compiled with
`zig cc -target x86_64-linux-gnu -march=sandybridge -O2 -S`; uiCA `-arch SNB` and llvm-mca 21 `-mcpu=sandybridge`
ran on the Athlon X4. All numbers assume L1 hits.

| kernel / compiler | weights per iter | uiCA TP (cyc/iter) | cyc/weight | weights/cycle | p0 uops | llvm-mca `Block RThroughput` |
|---|---|---|---|---|---|---|
| old `ggml_vec_dot_q4_K_q8_K` AVX1 loop, clang -O2, 1 row | 256 | 50.50 | 0.1973 | **5.07** | 50.4 | 45.0 |
| first revision, 4.75 bpw, n = 1 (reference) | 1024 | 112.00 | 0.1094 | 9.14 | 112 | 112.0 |
| **new, 4.5 bpw, n = 1** | 1024 | **130.00** | **0.1270** | **7.88** | 123.6 | 117.0 |
| new, n = 2 | 4 rows × 2 cols | 215.50 | 0.1052 | 9.50 | 204.8 | 197.0 |
| new, n = 3 | 4 rows × 3 cols | 298.25 | 0.0971 | 10.30 | 283.0 | 277.0 |
| new, n = 4 | 4 rows × 4 cols | 384.75 | 0.0939 | 10.65 | 362.4 | 357.0 |

* **n = 1 vs the old plain loop: 1.55× fewer cycles per weight** (5.07 → 7.88 weights/cycle). Part of the
  plain path's cost is not in the loop at all: one function call and one horizontal sum per (row, column), and
  no decode sharing across columns.
* **vs the 4.75 bpw revision: +16 % cycles** (112.0 → 130.0) for **−5.3 % bytes**. That is the intended trade:
  the kernel keeps **3.4× margin** over the memory bound (§6), so the extra 18 cycles/block are permanently
  idle, while the bytes are spent on every token.
* Ports, n = 1: uiCA `Ports 117.00`, `Issue 93.50`, `DSB 62.33`, `Dependencies 11.00`, reported throughput
  130.00 (`Bottleneck: unknown`: the port-0 count is the binding single resource, but uiCA finds no single
  property that alone explains 130.0 — the remainder is the load/store and front-end mix of a 374-uop body).
  llvm-mca agrees with the port figure to the uop (`Block RThroughput` 117.0 vs uiCA `Ports` 117.00).
* Load ports are never the limit: 145 load uops (weights, activations, masks) against 2 load ports and 130
  cycles for n = 1.

## 6. Memory-bound or not (target E5-4650, `target-hardware.md` §4)

* **Bandwidth per core:** ≈30 GB/s per socket realistic over 8 cores at 2.9 GHz = 1.29 B/cycle per core.
  At 0.5625 B/weight (4.5 bpw) a core must consume **2.30 weights/cycle**.
* **Kernel speed:** n = 1 does 7.88 weights/cycle → **3.4× headroom**; TG stays memory-bound.
  At the theoretical 42.7 GB/s/socket and the 2.7 GHz base clock (1.98 B/cycle → 3.51 weights/cycle) the
  margin is still 2.2×. That is well above the ≥ 1.5× the protocol asks for, including HT sharing and L2
  misses.
* **p0 budget:** at 2.30 weights/cycle the budget is 0.435 cycles/weight; the kernel uses 0.121 (28 %).
* **Per token (model, not a measurement):** GLM-5.3 ≈23.1 GB/token at 4.5 bpw = 4.11e10 weights/token.
  - memory bound: 23.1 GB at ≈120 GB/s aggregate = 192 ms → **5.2 t/s**;
  - compute ceiling: 7.88 weights/cycle × 32 cores × 2.9 GHz = 7.3e11 weights/s → 56 ms → **17.8 t/s**.
  So the kernel is ≈3.4× above the memory bound (cost model v2 in #10 projected 11.2 t/s for the fp16-LUT
  path and 15.9 t/s for an fp32 repack; the kernel itself is not the limit any more).
  **This is why the layout is byte-neutral:** a 4.75 bpw repack would make the same token read 24.4 GB
  (23.1 × 152/144) = 203 ms → 4.9 t/s, i.e. −5 % TG for a compute margin nobody can convert into time.
* **Not measured, needs the field kit:** real DRAM rate per core with 8 threads per socket; whether the
  576 B software prefetch helps; HT on/off.

## 6b. Prompt processing (protocol item 6b)

A repacked weight can only be read by its own kernels, so the repack also owns PP. This branch has no Q4_K PP GEMM, so
**every n > 4** (5..16 included) runs through the same GEMV kernel in **4-column chunks over ~64 KB row tiles**
(`tensor_traits_q4_K_r4_snb::run`, L2-resident weight tile); at n = 512 that is 128 chunks per row tile. That keeps the
per-column path for 5 ≤ n ≤ 16, and because each output element is an independent dot product the result does not depend
on the batch composition at all (#27). Measured with uiCA `-arch SNB` (L1/L2 hit assumption) against the plain paths,
per weight and column:

| path (n = 512 uses this) | unit | uiCA cycles | cyc / weight·column | MAC/cycle |
|---|---|---|---|---|
| **this layout, 4-column chunks** | 4 rows × 256 k × 4 cols = 4096 MACs | **384.75** | **0.0939** | **10.65** |
| plain tiled Q4_K GEMM (`tiled_run_microtile_avx<32,true,0,1>`, #31/#27 path for plain weights) | 256 weights × 4 cols = 1024 MACs: 8 × 17.00 inner (s loop) + 23.50 epilogue | **159.5** | 0.1558 | **6.42** |
| plain per-column `ggml_vec_dot_q4_K_q8_K` (the ≤ 16 token path) | 256 weights × 1 col | 50.50 | 0.1973 | 5.07 |

* **PP is not slower with the repack: 1.66× the plain tiled Q4_K GEMM** (10.65 vs 6.42 MAC/cycle) and 2.10× the plain
  per-column loop. The tiled kernel is port-0 bound at **16 p0 uops per 128 MACs** (one `pmaddwd` per `pmaddubsw`,
  because it folds the int16 scale into every widening) plus a 23.5-cycle scalar epilogue per 1024 MACs (per-column
  horizontal sums, `vmulss` chain, read-modify-write of the `buf` accumulator). The R4 kernel chains 8 `pmaddubsw` in
  int16 and reduces with lanes = rows, so it pays 12 `pmaddwd` per 4 rows × 256 k × 4 cols, and no horizontal sum.
* Modelled GLM-5.3 Q4_K prefill ceiling (weight GEMM only, 32 cores × 2.9 GHz, 4.11e10 weights/token): **41.6 tok/s**
  here vs 14.5 tok/s for the tiled GEMM (the cost model's old "≈ 14 tok/s" figure) and 11.4 tok/s for the plain loop.
* Honest limits of that number: L1/L2-hit uiCA model, weight GEMM only (no attention/indexer/KV), and at n = 512 the
  weights are re-read once per 4-column chunk from the 64 KB L2 tile (≈ 1.5 B/cycle at 10.65 MAC/cycle, well inside L2
  bandwidth, but not free). A wider column tile is the obvious next step (see task 044 below); extrapolating the
  measured per-column slope (86.5 cycles per 1024 weights per extra column) an 8-column chunk would give ≈ 11.2
  MAC/cycle (+5 %), which is why it is not done here.
* **Batch invariance (#27, `GGML_CPU_BATCH_INVARIANT_N = 16`):** every output element is an independent dot product over
  the 256-blocks, so m = 1..17 columns are **bit-identical** to m = 1 (the 1..4 / > 4 column chunking only decides which
  call computes a column). `tests/test-q4k-repack.cpp` asserts exactly that (`m = 2, 9, 16, 17` vs `m = 1`, 0 differing
  elements), so speculative verification cannot diverge from plain decoding, and the per-column path is kept for
  5 ≤ n ≤ 16 as the protocol asks.
* **GEMM-friendly for task 044:** the nibble interleave is 4 rows × 8 k-blocks per 16-byte load, the per-block scales
  (`+512/+528/+544`, 4 rows × 4 sub-block fields each) and fp16 `d`/`dmin` (`+560`) are at fixed offsets, and the 6-bit
  unpack is per block and column-independent — a PP GEMM only has to widen the column dimension (2 or 4 accumulator
  sets) and can keep the whole GEMV block loop as is.

## 7. Correctness

`tests/test-q4k-repack.cpp` runs 128 cases (1 and 2 threads) and compares up to four paths on the same weights:

* `plain` — plain buffer, `ggml_vec_dot_q4_K_q8_K` (AVX1): the independent check of the *load-time layout*;
* `rep` — CPU_REPACK buffer, the new SIMD kernel;
* `rep_ref` — CPU_REPACK buffer with `use_ref`: the scalar reference kernel on the same repacked bytes
  (it unpacks the 6-bit fields and converts `d`/`dmin` with `GGML_FP16_TO_FP32` independently);
* `scalar ref` — for cases whose activations survive q8_K losslessly (per 256-block `s·integers`, one
  `±127·s`, so the q8_K scale is exactly `±s`): the dot product recomputed in **double** from
  `dequantize_row_q4_K` output. This checks the whole quantized dot product, not just the layout.

Tolerances: NMSE ≤ 1e-10 between the three backend paths (integer parts identical, fp32 summation order
different), NMSE ≤ 1e-12 against the double reference. Every case also fails if the repacked weights take more
bytes than the plain ones (protocol 6a). Shapes: k = 256..6144 (1..24 blocks), n = 4..1028 rows, 1..17 columns,
batched src1, the real-model shape k = 1536 × n = 576 × m = 1..8 (SmolLM2 `ffn_down`), `MUL_MAT_ID` broadcast
(`n11 = 1`, up/gate) and per-slot (`n11 = n_used`, down), 6–16 experts, the same shapes with **repeated expert ids
inside a token's row** (`id = 0` for every slot, so one expert owns `n_ids · n_tokens` map rows — the full
per-expert capacity), 4 batch-invariance cases (m = 2, 9, 16, 17 columns bit-identical to m = 1, §6b), and the
shapes the repack must refuse (`ne[1] % 4 != 0`). The test fails if a supported shape is not actually repacked
(`tensor->extra == nullptr`), so it cannot pass vacuously.

`MUL_MAT_ID` row map: `ggml` allows the same expert id to appear more than once in a token's id row, so the
per-expert map (and `work_size`) is sized `n_ids · n_tokens` per expert, not `n_tokens`. Getting this wrong is
silent memory corruption, not a wrong-number test: with the pre-fix sizing the repacked q4_K dup cases in
`test-backend-ops -b CPU --repack -o MUL_MAT_ID -p 'type_a=q4_K,.*dup=1'` fail 4/4 (they are the only dup cases
with a repack path that lands here; f16/q4_0/q8_0 have no SNB repack type).

SDE (`sde.exe -snb`), `test-quantize-fns`, `test-backend-ops -b CPU -o MUL_MAT,MUL_MAT_ID -p type_a=q4_K`,
`test-backend-ops --repack` including the `dup=1` cases (via `scripts/tbo.sh --sde-subset`, groups
`mul_mat_repack_q4k` / `mul_mat_id_repack_q4k`) and the exact commands are in the PR body. KLD (repack vs `--no-repack`, identical
flags, 1 thread, q8_0 KV on both sides; *ref-build* = the same tree built with `GGML_AVX=OFF GGML_SSE42=OFF`,
i.e. the plain path with `ggml_vec_dot_q4_K_q8_K_generic`: a second, independent, arithmetically different but
exact-integer implementation of the same dot product, i.e. the fp32-reordering floor of each model):

| model / run | mean KLD repack-vs-plain | mean KLD *ref-build*-vs-plain | same top p (repack / ref) |
|---|---|---|---|
| SmolLM2-135M Q4_K, c 512, ub 512, 8 chunks | **0.000000** (max 5.5e-5) | 0.004656 ± 0.000126 | 100.0 % / 94.5 % |
| SmolLM2-135M Q4_K, c 128, ub 1 (pure TG), 2 chunks | **0.007005** ± 0.000520 | 0.006949 ± 0.000481 | 92.9 % / 96.0 % |
| tiny-glm-dsa Q4_K, c 128, ub 128, 8 chunks | **0.013738** ± 0.006310 | 0.018854 ± 0.007149 | 98.6 % / 96.8 % |

At ub 512 the repacked path is bit-nearly-identical to plain (the only difference is that the plain AVX1 kernel
keeps the min term in a second float accumulator and adds it after the horizontal sum, so its
`Σ d·dy·sumi` and `Σ dmin·dy·sumim` are summed separately); at ub 1 the difference is the same size as the
independent-implementation floor, i.e. the estimator/summation-order noise of this very
summation-order-sensitive model family (changing only the ubatch in unchanged code gives mean KLD 0.000000).
The numbers are also **identical to the previous (4.75 bpw) revision of this PR** (0.007005 ± 0.000520 and
0.013738 ± 0.006310), which is the expected result: the rework changed the layout, not the arithmetic.

## 8. Follow-ups (not done here)

* Prefetch distance (576 B, 4 lines) is a guess; tune on the target.
* The n = 1 loop spills the accumulator and reloads the `pshufb` masks from `.L1` (only 16 xmm registers: 7
  loop-invariant constants + the fp16 converter's own). uiCA's port-0 figure is 117.0, the measured throughput
  130.0; if the field kit ever shows the kernel within 2× of the memory bound, revisit (`-O3`, a tighter
  constant set, or processing 2 sub-block pairs per iteration).
* PP: a real GEMM on this layout (**task 044**): 8- or 16-column tiles with 2/4 accumulator sets, one 6-bit unpack
  and one fp16 conversion per block instead of per 4 columns (§6b has the layout requirements and the expected +5..10 %).
* Q5_K / Q6_K on the same pattern (task 034 does Q6_K: the R4 nibble interleave + packed 6-bit scales with a
  per-block in-register unpack generalizes directly).
* GLM-5.3's other 10 % are Q6_K / Q8_0 → task 034 / 020 keep their own types; nothing here is shared.
