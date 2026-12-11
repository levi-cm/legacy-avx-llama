# Q4_K TG kernel for Sandy Bridge: R4 repack with de-packaged int8 scales + GEMV (task 025)

Code: `ggml/src/ggml-cpu/repack.{h,cpp}` (layout, activation prep, scalar reference, traits),
`ggml/src/ggml-cpu/arch/x86/repack.cpp` (`ggml_gemv_q4_K_r4_snb`, AVX1 kernel), `tests/test-q4k-repack.cpp`.
Active only in builds with `__AVX__ && !__AVX2__` (the SNB build, `GGML_REPACK_Q4_K_R4_SNB`). AVX2 builds keep
`q4_K_8x8_q8_K`. Q4_K is GLM-5.3's main weight type (~90 % of its 23.1 GB/token), hence the priority (PLAN §2.3).

## 1. What the plain path costs

`ggml_vec_dot_q4_K_q8_K` (`arch/x86/quants.c:2167`) on AVX1, one row at a time (`nrc = 1`), per 256-block:

* 4 × 16-byte `pand`/`psrlw`+`pand` pairs, 16 `pmaddubsw`, **16 `pmaddwd`** (one per `pmaddubsw`, because the
  sub-block scale is applied afterwards through a broadcast int16 vector, not by `pmaddwd`), 8 `psrlw`.
* the 12 packed 6-bit scale/min bytes are unpacked per block and **per row** with the SWAR sequence
  (`shr`/`and`/`or` on 32-bit lanes, 4 `vpinsrd`), then `pmovzxbw` → 2 vectors.
* `d` and `dmin` are `ggml_half` → **two 256 KB-table lookups** (`ggml_table_f32_f16`, `fp16-audit.md` item 1)
  plus a scalar `vmulss`, per block *and per row*.
* one 256-bit accumulate + a horizontal sum per call (`vec_dot` is called once per (row, column)).

uiCA `-arch SNB` on the clang -O2 loop body (§4): **50.50 cycles per 256 weights = 0.197 cyc/weight, 5.07
weights/cycle**, port 0 at 50.4/50.5 = 100 % of the runtime. The 41 p0 uops per block are
16 `pmaddubsw` + 17 `pmaddwd` + 8 `psrlw`; the ~20 scalar scale-unpack uops and the two table lookups sit on
top of that, and the row-at-a-time structure cannot amortize any of the decode over more than one column.

## 2. Layout (repack at load, D4)

Q4_K tensors with `ne[1] % 4 == 0` go to the CPU_REPACK buffer; others stay plain (the loader asks
`supports_op`, which returns false, so they keep the normal buffer and the plain `vec_dot` path).
`MUL_MAT` (2D) and `MUL_MAT_ID` (3D experts, GLM's routed experts are Q4_K) are both handled.
The repacked group of 4 rows is **larger** than the 4 plain rows (608 vs 576 bytes), so the buffer type grows
a `get_alloc_size` hook (`tensor_traits_base::alloc_size`, default = `ggml_nbytes`) and the loader allocates
`4.75/4.5` of the plain size per repacked tensor.

Per group of 4 rows and per 256-block (`nb = n / QK_K` blocks, 608 bytes each; all regions 16-byte aligned):

| part | bytes | content |
|---|---|---|
| `qs[512]` | 512 | byte `16*i + 4*r + c` = row `r`, plain `qs[32*(i/8) + 4*(i%8) + c]` (`i = 0..31`, `c = 0..3`). One 16-byte load = 4 rows × 4 source bytes = 4 rows × 8 k. Low nibbles of load `i` → sub-block `2*(i/8)`, `k = 64*(i/8) + 4*(i%8) + c`; high nibbles → sub-block `2*(i/8)+1`, `k + 32`. |
| `sc[32]` | 32 | byte `8*p + 4*j + r` = 6-bit sub-block scale of row `r`, sub-block `2*p + j` (int8, values 0..63) |
| `mi[32]` | 32 | byte `8*p + 2*r + j` = 6-bit sub-block min of row `r`, sub-block `2*p + j` (int8) |
| `dm[32]` | 32 | `float d[4]`, `float dmin[4]` — the super-block scale/min, **fp32**, one per row |

The 6-bit scale and min fields are **de-packaged and pre-arranged at load** into exactly the operand order the
kernel needs: `sc + 8*p` is 8 bytes = `[sc(r0,2p) sc(r1,2p) sc(r2,2p) sc(r3,2p) | sc(r0,2p+1) … ]`, so one
`pmovzxbw xmm, m64` + `punpck{l,h}wd(x,x)` turns it into the two `pmaddwd` scale vectors
`[sc0,sc0,sc1,sc1,sc2,sc2,sc3,sc3]` (lane 2r, 2r+1 = row r). `mi + 8*p` is
`[m(r0,2p) m(r0,2p+1) m(r1,2p) m(r1,2p+1) …]`, i.e. the `pmaddwd` operand for the min term as stored.
`d`/`dmin` are converted `fp16 → fp32` once at load: **no 6-bit SWAR unpack and no fp16 table lookup in the
inner loop**.

### Bytes per weight: 4.75 bpw (+5.6 % over 4.5), and why

| item | plain (per row, per block) | repacked | delta |
|---|---|---|---|
| quants | 128 | 128 | 0 |
| scales + mins | 12 (6-bit packed) | 16 (int8) | **+4** |
| `d` + `dmin` | 4 (fp16) | 8 (fp32) | **+4** |
| **total** | **144 B = 4.5 bpw** | **152 B = 4.75 bpw** | **+5.6 %** |

The task budget asks for ≤ +3 % or a justification. Both deviations pay for themselves in the inner loop:

* **fp32 `d`/`dmin` (+2.8 %)**: this is exactly `fp16-audit.md` item 1 / recommendation 1. The plain path does
  2 table lookups per block *per row* (8 per 1024 weights here) and drags the 256 KB `ggml_table_f32_f16`
  through L2, which evicts the weight and activation streams a TG kernel is walking. With fp32 the block
  epilogue is 2 aligned loads, and `dx`/`dn` are already in the vector domain.
* **int8 scales/mins (+2.8 %)**: the packed form is exactly 12 B/row/block, but turning it into the
  `pmaddwd` operand layout requires the 6-bit SWAR unpack *plus* a 4-row × 8-sub-block byte transpose,
  ≈ 60–90 uops per 1024 weights, mostly port 0/5 — 0.06–0.09 cycles/weight, i.e. it would become the largest
  single item in a 0.109 cyc/weight loop. Trading 2.8 % of DRAM traffic for 60 % of the p0 budget is the wrong
  way round for a kernel that is designed to be memory-bound.
* Rejected alternative that does meet +3 %: 6-bit packed scales (12 B) + fp32 `d`/`dmin` = 148 B = 4.625 bpw
  (+2.8 %). It costs the unpack above. Listed as a follow-up in case the field kit shows TG sitting at
  4.75 bpw DRAM-bound *and* p0 idle.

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
3. **Scale**: one `vpmaddwd(sb_sums, sc16)` per sub-block → int32 lane = row. The int16 sub-block scale makes
   the scale multiply free (the "k-quant trick"); 8 `pmaddwd` + 7 `vpaddd` per block.
4. **Min**: 4 `vpmaddwd(mins16, bsums16)` (two sub-blocks per `pmaddwd`, lane = row) + 3 `vpaddd` → the
   `− dmin · Σ m·bsum` correction, i.e. the 6-bit mins never touch the weight stream in the loop.
5. **Float**: `acc += cvt(isum) · (dx ⊗ dy)` and `acc -= cvt(imin) · (dn ⊗ dy)` — 2 `vcvtdq2ps`,
   4 `vmulps`, 1 `vaddps`, 1 `vsubps`, 1 `vbroadcastss`, 2 loads per block. `dx`/`dn` are fp32 vectors of the
   4 rows, `dy` a scalar broadcast from the activation buffer.
6. **Reduction**: none. The `ymm`/`xmm` accumulator lanes *are* the 4 rows; the only horizontal step is the
   single 4-float store per 4-row group.
7. **Prefetch**: 4 × `prefetcht0` one block (608 B) ahead. Untested on the target (design rule 8).

**p0-only uops per block (1024 weights)** = 32 `psrlw` + 64 `pmaddubsw` + 8 + 4 `pmaddwd` + 4 `vmulps`
= **112**, i.e. **0.109 cycles/weight for n = 1**. For n columns it is `(32 + 76n + 4n)/1024` per
weight·column: 0.094 (n = 2), 0.086 (n = 4) — the weight decode is amortized over the columns.
Measured with uiCA: n = 1 112.00 cyc/1024 weights, n = 2 194.50/2048, n = 4 366.50/4096 (table below).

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
| **new, n = 1** | 1024 | **112.00** | **0.1094** | **9.14** | 112 | 112.0 |
| new, n = 2 | 4 rows × 2 cols | 194.50 | 0.0950 | 10.53 | 192 | 192.0 |
| new, n = 4 | 4 rows × 4 cols | 366.50 | 0.0895 | 11.18 | 352 | 352.0 |

* **n = 1 vs the old loop: 1.80× fewer cycles per weight** (5.07 → 9.14 weights/cycle), and the gap is larger in
  practice because the old path also pays a function call and a horizontal sum per (row, column) and cannot
  share any decode across columns, while the new one is flat per extra column.
* The new loop is **port 0 bound** (uiCA: Ports 112.00, Issue 77.00, DSB 51.33, Dependencies 11.00,
  Bottleneck "Ports") exactly as the p0 count says: every `pmaddubsw`/`pmaddwd`/`psrlw`/`vmulps` is a p0 uop
  and nothing else is above 2 uops/cycle. The old loop is *Scheduling* bound (DSB 24.17, Ports 45.00) because
  of the scalar 6-bit unpack feeding `vpinsrd`/`vpmovzxbw` on the same ports.
* llvm-mca and uiCA agree to the uop (112.0 vs 112.00 for n = 1), which is the expected result for a
  port-bound loop.

## 6. Memory-bound or not (target E5-4650, `target-hardware.md` §4)

* **Bandwidth per core:** ≈30 GB/s per socket realistic over 8 cores at 2.9 GHz = 1.29 B/cycle per core.
  At 0.594 B/weight (4.75 bpw) a core must consume **2.18 weights/cycle**.
* **Kernel speed:** n = 1 does 9.14 weights/cycle → **4.2× headroom**; TG stays memory-bound.
  At the theoretical 42.7 GB/s/socket and the 2.7 GHz base clock (1.98 B/cycle → 3.33 weights/cycle) the
  margin is still 2.7×. That is the ≥2× the task asks for, including HT sharing and L2 misses.
* **p0 budget:** at 2.18 weights/cycle the budget is 0.459 cycles/weight; the kernel uses 0.109 (24 %).
* **Per token (model, not a measurement):** GLM-5.3 ≈23.1 GB/token ÷ 0.594 B = 3.89e10 weights/token.
  - memory bound: 23.1 GB at ≈120 GB/s aggregate = 192 ms → **5.2 t/s**;
  - compute ceiling: 9.14 weights/cycle × 32 cores × 2.9 GHz = 8.5e11 weights/s → 45.8 ms → **21.8 t/s**.
  So the kernel is ≈4.2× above the memory bound (cost model v2 in #10 projected 11.2 t/s for the fp16-LUT path
  and 15.9 t/s for the fp32 repack; the kernel itself is not the limit any more).
* **Not measured, needs the field kit:** real DRAM rate per core with 8 threads per socket; whether the 1 KB
  software prefetch helps; HT on/off.

## 7. Correctness

`tests/test-q4k-repack.cpp` runs 102 cases (1 and 2 threads) and compares up to four paths on the same weights:

* `plain` — plain buffer, `ggml_vec_dot_q4_K_q8_K` (AVX1): the independent check of the *load-time layout*;
* `rep` — CPU_REPACK buffer, the new SIMD kernel;
* `rep_ref` — CPU_REPACK buffer with `use_ref`: the scalar reference kernel on the same repacked bytes;
* `scalar ref` — for cases whose activations survive q8_K losslessly (per 256-block `s·integers`, one
  `±127·s`, so the q8_K scale is exactly `±s`): the dot product recomputed in **double** from
  `dequantize_row_q4_K` output. This checks the whole quantized dot product, not just the layout.

Tolerances: NMSE ≤ 1e-10 between the three backend paths (integer parts identical, fp32 summation order
different), NMSE ≤ 1e-12 against the double reference. Shapes: k = 256..6144 (1..24 blocks), n = 4..1028 rows,
1–17 columns, batched src1, the real-model shape k = 1536 × n = 576 × m = 1..8 (SmolLM2 `ffn_down`),
`MUL_MAT_ID` broadcast (`n11 = 1`, up/gate) and per-slot (`n11 = n_used`, down), 6–16 experts, and the shapes the
repack must refuse (`ne[1] % 4 != 0`). The test fails if a supported shape is not actually repacked
(`tensor->extra == nullptr`), so it cannot pass vacuously.

SDE (`sde.exe -snb`), `test-quantize-fns`, `test-backend-ops -b CPU -o MUL_MAT -p type_a=q4_K` and the exact
commands are in the PR body. KLD (repack vs `--no-repack`, identical flags, 1 thread, q8_0 KV on both sides):

| model / run | mean KLD repack-vs-plain | mean KLD *ref-build*-vs-plain | same top p |
|---|---|---|---|
| SmolLM2-135M Q4_K, c 512, ub 512, 8 chunks | **0.00410** | 0.00466 | 95.1 % / 94.5 % |
| SmolLM2-135M Q4_K, c 128, ub 1 (pure TG), 2 chunks | **0.00701** | 0.00695 | 92.9 % / 96.0 % |
| tiny-glm-dsa Q4_K, c 128, ub 128, 8 chunks | **0.01374** | 0.01885 | 98.6 % / 96.8 % |
| tiny-llama Q4_K, c 128, ub 128, 8 chunks | **0.00183** | 0.00199 | 97.8 % / 97.2 % |

*ref-build* = the same tree built with `GGML_AVX=OFF GGML_SSE42=OFF` (`SNB_BUILD_PROFILE=ref`), i.e. the plain path
with `ggml_vec_dot_q4_K_q8_K_generic`: a **second, independent, arithmetically different but exact-integer**
implementation of the same dot product. It is the fp32-reordering sensitivity floor of each model: **the repacked
kernel is as close to the plain path as another correct implementation is** (at ub 1 they agree to 0.8 %, which is
the noise of the KLD estimator itself). Changing only the ubatch in unchanged code gives mean KLD 0.000000, so the
comparison is sharp, and this model family is simply very sensitive to fp32 summation order (the tiny random-weight
models saturate fp32 logits, which is why their absolute numbers are large).

## 8. Follow-ups (not done here)

* 6-bit packed scales + fp32 `d`/`dmin` (4.625 bpw) if the field kit shows DRAM-bound TG with p0 headroom.
* Prefetch distance (608 B, 4 lines) is a guess; tune on the target.
* PP: a real GEMM on this layout (U4S, `ik-llamacpp-cpu.md` §5.2) instead of the 4-column chunking.
* Q5_K / Q6_K on the same pattern (task 020 / 022 keep their own types; the R4 + int8-scale layout generalizes).
* The `alloc_size` hook added to `tensor_traits_base` is generic, but only Q4_K uses it today; Q8_0 (lane 020)
  keeps the plain size.
