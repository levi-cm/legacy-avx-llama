# Q6_K TG kernel for Sandy Bridge: R4 repack + GEMV (task 034)

Code: `ggml/src/ggml-cpu/repack.{h,cpp}` (layout, activation prep, scalar reference, traits),
`ggml/src/ggml-cpu/arch/x86/repack.cpp` (AVX1 kernel), `tests/test-q6_K-repack.cpp`.
Active only in builds with `__AVX__ && !__AVX2__` (the SNB build); AVX2 builds keep the plain path.
**Byte-neutral**: 840 B per 4-row group and 256-block, exactly the plain `4 x 210` B (protocol item 6a).

## 1. Why, and what the old path costs

`ggml_vec_dot_q6_K_q8_K` (AVX1 branch) runs **one row per call**: 8 `pmaddubsw` + 8 `pmaddwd` per
256-block into **two** int32 accumulators, scale broadcast with `pshufb` + `pmovsxbw` per sub-block
pair, the `-32` offset from the q8_K `bsums`, and the fp16 `d` through the 256 KB
`ggml_table_f32_f16` (one lookup per block, `docs/research/fp16-audit.md` item 1). Two consequences:

* The fp32 `d` product and the two `vpaddd` chains are the only loop-carried dependencies, and there
  are only two of them, so the loop is **latency-bound**, not port-bound (uiCA: 0.305 cycles/weight
  for 3.3 weights/cycle while its p0 pressure would allow 5.8).
* A GEMV of `n` columns needs `n` calls per row, so a 4-row group costs 4 calls + 4 hsums, and the
  activation block is re-read once per row.

## 2. Layout (repack at load, D4)

Q6_K tensors with `ne[1] % 4 == 0` go to the CPU_REPACK buffer; others stay plain (the loader asks
`supports_op`, which returns false, so they keep the normal buffer and the old `vec_dot` path).
`MUL_MAT` (2D) and `MUL_MAT_ID` (3D experts) are both handled. Per group of 4 rows and 256-block
`nb = K/256`, 840 bytes = the plain 4 x 210:

| part | bytes | content |
|---|---|---|
| `ql01[256]` | 1 / weight | byte `w` = `lo4(row0,w) | lo4(row1,w) << 4` |
| `ql23[256]` | 1 / weight | byte `w` = `lo4(row2,w) | lo4(row3,w) << 4` |
| `qh[256]`   | 1 / weight | byte `w` = `hi2(row0,w) | hi2(row1,w)<<2 | hi2(row2,w)<<4 | hi2(row3,w)<<6` |
| `scales[64]`| 16 / row  | byte `16*r + s`: the int8 sub-block scale of weights `16*s..16*s+15` of row `r` |
| `d[4]`      | 2 / row   | the plain **fp16** `d` per row, widened per block by `ggml_snb_f16_to_f32_x4` |

Rows 0/1 share a byte (one nibble each), rows 0..3 share the `qh` byte (2 bits each), so 16 rows of
`ql` cost exactly the plain `8 + 4` bytes per 16 weights, and one 16-byte load covers weights
`16*sb..16*sb+15` of two (or four) rows. The sub-block scales are stored **row-major**: the dot needs
them broadcast (`pshufb` with an all-`sb` mask), the `-32` correction needs 8 consecutive scales of one
row (`pmovsxbw` of an 8-byte load) — row-major makes both cheap without a transpose.

**Why not fp32 `d` or int16 scales.** Per 256-block and 4-row group, fp32 `d` costs +8 B (+0.95 %)
and int16 pre-broadcast scales +16..+48 B (+7.6 %); in a memory-bound TG path that is a direct loss
(seen in #25: +5.6 % bytes ≈ -5 % GLM TG for no TG gain). Both are decoded in registers instead:
`d` with the bit-exact 4-lane converter (20 instructions per block, off the critical path), the int8
scale with `pshufb`/`pmovsxbw` (p15, 2/cycle on SNB, not on the p0 budget).

## 3. Activation side

Per `src1` column, quantized once per op with the q8_K quantizer of the plain path
(`type_traits_cpu[Q8_K].from_float`, AVX1 since #15 after `quantize_row_q8_K_ref`), so all integer dot
products are bit-identical to `vec_dot_q6_K_q8_K`. Stored in 320-byte slots per block, 16-byte aligned
so every kernel load is aligned:

| offset | content |
|---|---|
| +0 | fp32 `d` of the q8_K block |
| +16 | `qs[256]`: the q8_K quants, `k = 0..255` in order (the signed operand of `pmaddubsw`) |
| +272 | `bsums[16]`: the q8_K bsums (sum of the 16 quants of sub-block `s`) |

320 B per block and column (K = 4096: 5 KB, L1-resident) — the activation is not on the DRAM path.

## 4. Inner loop (per 16-weight sub-block and 4 rows = 64 weights)

* **Unpack:** 3 x 16-byte loads (`ql01`, `ql23`, `qh`). Low nibbles: `pand m15` / `psrlw 4` + `pand
  m15`. The 2 high bits become `hi2 * 16` with **one `pshufb` into a 16-entry LUT** (index `hi2` for
  rows 0/2, `hi2*4` for rows 1/3, since their fields sit 2 bits higher) instead of a shift + mask per
  row; `paddb` adds the nibble (both operands have one nibble free, so `paddb` == `por`). Rows 2/3
  share one `psrlw 4` of the masked high plane.
* **Dot:** 4 `pmaddubsw(q_row, y)` (unsigned q, signed y) + 4 `pmaddwd(sc_row, ...)` — the k-quant
  trick: the int8 sub-block scale costs no extra uop — into **one 4-lane int32 accumulator per row**
  (lanes = 4 groups of 4 weights). q <= 63 and |y| <= 127, so `pmaddubsw` cannot saturate.
* **Scales:** `pshufb(scrow_r, broadcast(sb))` + `pmovsxbw` per row = 8 uops per sub-block.
* **`-32` offset:** once per block and row, `32 * sum_s scale(s,r) * bsums(s)` via 2 `pmaddwd` +
  1 `pslld` (p0), subtracted from the accumulator.
* **Float:** per block and row pair, `dx = [d_r x4 | d_{r+1} x4]` (fp16 x4 converted once),
  `dxy = dx * broadcast(dy)`, `acc += dxy * cvtepi32_ps(isum)`, one ymm accumulator per column and
  row pair (lanes = 2 rows x 4 k-groups). One horizontal fold (`haddps`, 3 uops) per row and column
  at the very end.
* **Prefetch:** `prefetcht0` 1 KB ahead, 2 per block. Untested on the target.

## 4b. Prompt processing / batch-invariant columns (protocol item 6b)

A repacked weight can only be read by its repack kernels, so this layout also takes over PP. The same
inner loop runs in a second shape, `gemv_q6_K_r4_snb<NC, NR>`:

* **NR = 4, NC <= 2** (TG, D1 1-3 streams): one weight pass serves all four rows; 4 x NC int32
  accumulators plus NC ymm float accumulators.
* **NR = 2, NC <= 4** (3-16 columns = speculative verification batches, `GGML_CPU_BATCH_INVARIANT_N`
  from #27, and PP): one row pair per pass, so only 2 x NC int32 and NC ymm accumulators are live and
  nothing spills; the price is one extra read of the `qh` plane per block (L1, no DRAM).

Both shapes are **per column** (each column has its own accumulators and the same summation order), so
a token's result does not depend on the batch size: `tests/test-q6_K-repack.cpp` checks n = 1 vs n = 8
bit-identical for the same token. More columns than 4 run in 4-column chunks over row tiles of
~48 KiB that stay in L2, which keeps PP a compute-bound pass over the weights.

Cost per weight x column (uiCA, loop bodies from compiler asm, Athlon):

| path | work per measured block | uiCA cycles | cycles per weight x column | MAC/cycle |
|---|---|---:|---:|---:|
| plain PP path: tiled K-quant GEMM (`tiled/tiled-kernel.cpp`, AVX1 `<16,false,32,1>`) | 64 | 13.25 | 0.207 | **4.83** |
| **this kernel, PP shape** (4 sub-blocks x 2 rows x 4 columns) | 512 | 81.5 | **0.159** | **6.3** |
| this kernel, TG shape (1 column, 4 rows, incl. epilogue) | 1024 | 240 | 0.234 | 4.27 |

The PP shape is therefore **not slower** than the plain tiled GEMM: ~23 % faster per weight x column
before the tiled path's own dequant-into-tile traffic (a separate ~3 B/weight write and read), and its
epilogue (the 4-row TG one costs 0.049 per weight x column at 1 column) is amortised over 4 columns.
Dev host end to end (SmolLM2-135M Q6_K, 2 threads, relative only, noisy host): `pp512` 136-213 t/s
with the repack vs 131-177 t/s with `--no-repack` - equal or faster, never slower.

## 5. uiCA / llvm-mca (SNB)

Loop bodies extracted from the compiler asm (clang 20 via `zig cc -march=sandybridge -O2 -S`, no `ret`),
assembled with gcc 14.2 on the Athlon and analysed with uiCA (`-arch SNB`) and llvm-mca
(`-mcpu=sandybridge`). All numbers assume L1 hits.

| kernel | work per measured block | uiCA cycles | llvm-mca RThroughput | cycles/weight | weights/cycle |
|---|---|---:|---:|---:|---:|
| old `ggml_vec_dot_q6_K_q8_K` AVX1: sub-loop lambda (128 w, 1 row) | 128 w | 32.33 | 26.0 | | |
| old: block epilogue (fp16 `d`, bsums, fp32 step) | per 256 w | 13.44 | 6.5 | | |
| **old, per 256 weights of one row** (2 lambda + epilogue) | 256 w | **78.1** | 58.5 | 0.305 | **3.28** |
| **old, 4 rows** (4 calls, per-call prologue/hsum not modelled) | 1024 w | 312.4 | 234 | 0.305 | 3.28 |
| new: sub-block loop (8 sub-blocks x 4 rows) | 512 w | 99.0 | 82.3 | | |
| new: block epilogue (correction + fp32 step) | per 1024 w | 42.0 | 29.0 | | |
| **new, per 256 weights x 4 rows** (2 sub-loops + epilogue) | 1024 w | **240.0** | 193.6 | 0.234 | **4.27** |

* Port pressure of the new loop (uiCA, per 1024 weights): p0 121.4, p1 99, p5 107.6, p2/p3 74, p4 45;
  issue 107.3, DSB 71.7. p0 uops per weight: **0.118** (old: 0.159). The loop is issue/latency-bound
  (429 instructions per 1024 weights, ~2.9 instructions/cycle), not p0-bound.
* The new kernel needs **1.6x more instructions per weight** (0.68 vs 0.42) but **1.30x fewer cycles
  per weight**: the old loop serialises on two int32 chains (its 10-cycle `pmaddubsw -> pmaddwd`
  dependency with only 2 accumulators), while 4 rows give 4 independent chains and one activation
  load serves all 4 of them.
* clang keeps the 4 int32 accumulators in memory (95 spill/reload lines per 1024 weights) because of
  the flood of short-lived vectors; that costs ~0.09 memory uops per weight but no p0 slots. MSVC
  (`scripts/snb-build.sh`) and clang both compile the same source; the numbers above are clang's.

## 6. Memory bound and margin (target E5-4650)

* Per core at 30 GB/s per socket, 8 cores, 2.9 GHz: 1.29 B/cycle; Q6_K is 0.8203 B/weight, so TG
  needs **1.58 weights/cycle** (0.634 cycles/weight).
* New kernel 4.27 weights/cycle = **2.7x** over the memory bound (old: 3.28 = 2.1x). p0 budget at
  1.58 w/c is 0.634 cycles/weight; the kernel uses 0.118 (19 %).
* Still **2.2x** margin against the theoretical 42.7 GB/s at the 2.7 GHz base clock (2.6 w/c needed).
* Not measured, needs the field kit: real DRAM rate per core with 8 threads/socket, whether the 1 KB
  prefetch helps, HT on/off. No dev-hardware speed claim.

## 7. Correctness

* `tests/test-q6_K-repack.cpp` (in `scripts/gate.sh`, `scripts/tbo.sh`): 113 cases, three paths per
  case — plain buffer (plain `vec_dot_q6_K_q8_K`), CPU_REPACK (this kernel), CPU_REPACK with `use_ref`
  (scalar kernel on the same layout). k = 256/512/768/4096, n = 4/12/52/1028, 1..17 columns, batched
  src1, `MUL_MAT_ID` with broadcast and per-slot src1, `ids = -1` slots, and the shapes the repack must
  duplicate expert ids within a token's row (the row map is sized `n_ids * n_tokens`), batch invariance
  (n = 1 vs n = 8 for the same token, bit-identical), `ids = -1` slots, and the shapes the repack must
  refuse. All NMSE <= 1e-13 (integer dots identical, fp32 order differs); under SDE `-snb` with 1 and
  2 threads: 113/113.
* `test-backend-ops -b CPU --repack` for `type_a=q6_K` (MUL_MAT, MUL_MAT_ID) and
  `scripts/tbo.sh --sde-subset` (which now includes the q6_K repack groups): 528/528 under SDE.
* `test-quantize-fns` under SDE: pass (quantization untouched).
* Quality: SmolLM2-135M-Instruct quantized to Q6_K (`--output-tensor-type q6_K`), PPL on 10 x 512
  tokens: **17.2866 with and without the repack** (identical per-chunk values), greedy 32 tokens
  byte-identical. The random-weight tiny `llama` Q6_K model gives PPL 6106844 (repack) vs 6089616
  (`--no-repack`), i.e. 2.8e-3 relative — that model sits at PPL 6e6 where the softmax is
  ill-conditioned (the same effect #8 saw: 0.025-0.056 mean KLD from changing only the ubatch); the
  full 003 KLD harness (`scripts/kld.sh`, not merged) remains a follow-up.
* Dev host, relative only (2 threads, same binary, not a target claim): SmolLM2-135M Q6_K prompt
  182 vs 86 t/s and generation 74 vs 36 t/s, repack vs `--no-repack`.

## 8. Follow-ups

* A wider PP tile (8 columns): `gemv_q6_K_r4_snb<8, 2>` would need 16 int32 accumulators, i.e. the
  4-column shape is the register limit on x86-64 without spilling.
* `MUL_MAT_ID` per-slot src1 (`n11 = n_used`) runs one `gemv` call per expert as in #8; a gathered
  variant could share the activation pack across the 4-column chunks.
* The MoE gate/up GLU fusion of task 022 is MXFP4-only; a Q6_K variant would be mechanical.
* Re-derive the Q6_K share of the GLM-5.3 head from the cost model with this kernel's 4.27 w/c.
