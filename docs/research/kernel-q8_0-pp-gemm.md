# Q8_0 prompt-processing GEMM on Sandy Bridge: 4-column tile on the Q8_0_R4 layout

Task `docs/tasks/043-q8_0-pp-gemm.md` (M3). Code: `ggml/src/ggml-cpu/arch/x86/snb-q8_0-gemv.h`
(`snb_q8_0_gemm_r4_group`, `snb_q8_0_gemm_r4`) and the dispatch in `snb-q8_0.cpp`; tests in
`tests/test-q8-0-tg-snb.cpp`. Runs only in `__AVX__ && !__AVX2__` builds, on the #32 layout
(`docs/research/kernel-q8_0-tg.md`) with an **unchanged activation pack** and **no weight layout
change** (bytes rule 6a).

Marks: **[verified]** = historical checks on the original task branch, **[uops]** = uiCA 6ebeeab `-arch SNB` and
llvm-mca-style port data from the uops.info SNB table, on loop bodies compiled with
`zig cc -target x86_64-linux-gnu -march=sandybridge -O2` (clang 22) and run on the Athlon,
**[model]** = arithmetic from `docs/research/target-hardware.md`.

**Headline.** 68.50 cycles per 512 MAC = **7.47 MAC/cycle** in uiCA (17.13 cycles per 128 weight-uses),
against 26.57 (4.82 MAC/cycle) for #32's per-column loop and 31.00 (4.13 MAC/cycle) for llamafile's
tinyBLAS Q8_0 GEMM measured the same way: **1.55x and 1.81x**. The result is *bit-identical* to the
GEMV, so the n > 16 dispatch costs nothing in numerics. This historical Clang result is below the spec's 8 MAC/cycle:
that number is exactly the int8-MAC ceiling (16 p0 uops per 128 MAC), and the exact per-block fp32
weight scale costs one more p0 uop per 128 MAC (§3). Getting past it needs a lossy activation
quantizer or extra weight bytes, both out of scope here (§8).

## 1. What was wrong

#32 repacked Q8_0 into the 4-row-interleaved Q8_0_R4 layout (byte-neutral, fp16 scales converted in
registers) and gave it a GEMV that is bit-identical to decode for 1..4 columns. For more columns it
kept a **per-column loop**: for one row group, block by block, one `isum` per column with its own
`ggml_snb_f16_to_f32_x4` call, its own `pabsb`s and its own two `vmulps`. `MUL_MAT` with n > 16
columns (every PP batch) took that loop, i.e. 4.82 MAC/cycle — *slower* than the plain tinyBLAS path
it had replaced (4.13 in this build, 4.83 in #34's measurement of a different tinyBLAS shape), which
is exactly what protocol item 6b forbids for a repack.

## 2. Kernel

Per row group (4 rows) the kernel keeps one block (128 B of quants) decoded in registers and sweeps
**4 columns** over it, two columns per 256-bit fp32 accumulator:

```
for each block b of the k range:
    dx = [dx0..dx3 | dx0..dx3]                 // the group's 4 fp16 block deltas, converted once per row tile
    for j in 0..7:                             // the block's 8 x 16 B quant chunks
        aw = pabsb(w[j])                       // one pabsb for all 4 columns
        for c in 0..3:
            isum[c] += pmaddwd(pmaddubsw(aw, psignb(y[c][j], w[j])), ones)
    for cp in 0..1:
        fi = cvtepi32_ps([isum[2cp] | isum[2cp+1]])          // 2 columns in one ymm
        acc[cp] += fi * (dx * [dy[2cp] | dy[2cp+1]])         // 2 x vmulps for 2 columns
```

* The weight stream is walked **once** per four-column chunk, and `pabsb`/the weight
  loads are paid per 4 columns instead of per column.
* Two columns share a 256-bit accumulator, so the float epilogue costs half a `vmulps` per column:
  lanes 0-3 are column 2cp, lanes 4-7 column 2cp+1 — the same trick as the MXFP4 PP GEMM (#30 §2).
* The int8 arithmetic is exactly the GEMV's: `pmaddubsw` on `|w|` and `sign(w)*y`, `pmaddwd(ones)`
  widening to one int32 lane per row, hence **exact** in int32 (|sum| <= 5.2e5), and **one fp32
  multiply per block in ascending block order** — so every output element is the bit-for-bit value
  the GEMV (and the per-column loop) produces. `tests/test-q8-0-tg-snb.cpp` asserts that equality
  over 30 120 elements (ncols 17..512, k 32..512, 1..576 rows, odd tails, 3-thread row splits).
* The per-block deltas are converted **once per row tile** into a per-thread scratch with the same
  `ggml_snb_f16_to_f32_x4` the GEMV uses (bit-identical values, no weight bytes added), stored as
  `[dx4|dx4]` so the inner loop loads one 32-byte scale vector per block.
* Cache blocking: a row tile of ~128 KB of weights (and at most 32 KB of scale scratch) stays in L2
  while the 4-column chunks pass over it, so the weights come from DRAM once and the activation
  slice is re-read once per row tile. `snb_q8_0_gemm_tile_groups()` bounds the tile by both and
  rounds it down to a multiple of 4 rows (a tile that started mid-group would address the weights
  with the wrong group index — that was a real bug, caught by the ≥40-row test case).
* The `ncols % 4` tail runs on the per-column loop, which produces the same bits, so the tail needs
  no separate numerics argument.

## 3. p0 ledger [uops]

`pmaddubsw`, `pmaddwd` and `vmulps` are p0-only on SNB and p0 issues one uop per cycle, so p0 is the
resource that decides this kernel. Per 128 weights x column (4 rows x 32 k x 1 column):

| step | instruction | port | per 128 MAC x col |
|---|---|---|---|
| 16 u8·s8 MAC -> 8 sat. int16 pair sums | `pmaddubsw` | **p0** | 8 |
| 8 int16 -> 4 int32, one lane per row | `pmaddwd` | **p0** | 8 |
| `dx * dy` for the block, 2 columns per ymm | `vmulps` | **p0** | 0.5 |
| `int32 sum * (dx*dy)`, 2 columns per ymm | `vmulps` | **p0** | 0.5 |
| \|w\| (unsigned operand), per block, 4 columns | `pabsb` | p15 | 2 |
| sign(w)·y | `psignb` | p15 | 8 |
| accumulate chunks in int32 | `vpaddd` | p15 | 7 |
| int32 -> fp32 | `vcvtdq2ps` | p1 | 0.5 |
| fp32 accumulator | `vaddps` | p1 | 0.5 |
| isum pairing / dy broadcast | `vinsertf128`, `vblendps` | p5 | ~1.5 |
| weights 8 x 16 B (÷ 4 columns), activation 8 x 16 B, scales, 1 prefetch | | p23 | ~10.5 |
| | | **p0 total** | **17.0** |

128 MAC / 17 p0 cycles = **7.53 MAC/cycle**; uiCA's cycle-level simulation gives **68.50** cycles for
the 512-MAC iteration, i.e. 7.47.

* p0 is what binds. The same body's p15 uses 18 uops (9 cycles of a 2/cycle resource), p1 one uop,
  and it is 193 instructions — uiCA's second-order limits (predecoder 16 B/cycle, decoder 4/cycle,
  issue) all land below 68.
* The int8 MACs alone are **16 p0 uops = 8.0 MAC/cycle**, so 8.0 is the ceiling of this layout for an
  exact Q8×Q8 dot; the exact fp32 block scale is the last p0 uop. Two ways past 8.0 exist and both
  are out of scope: chain two `pmaddubsw` in int16 (which needs |w|·|y| <= ~64, i.e. a 6-bit
  activation quantizer — lossy, D8) or move the weight scale into the layout as int16 sub-scales
  (+2 B per block per row ≈ +6 % bytes, protocol 6a). Even at 7.5 MAC/cycle Q8_0 PP is 1.55x faster
  than the Q8_0 path it replaces, which is what protocol item 6b needs.
* **Widening on p15 was written and measured** (the `pmovsxwd`/`phaddd` variant, one to three chunks
  per block): 85.5 cycles per 512 MAC at w=1, i.e. 25 % *worse*. Two reasons, both structural: the
  p15 widening needs 5 uops per chunk (2 `pmovsxwd`, 1 `psrldq`, 2 `vpaddd`) against `pmaddwd`+paddd
  = 2, and SNB's 16 B/cycle predecoder then ties with p0 (uiCA reports a large "unknown" residue on
  those bodies). Same conclusion as `docs/research/kernel-mxfp4-pp.md` §2.1.
* The row-group kernel is deliberately `noinline`: inlined into the row-tile/column driver, clang adds
  the driver's loop bookkeeping to the loop body and the predecoder drops the number to 72.75 cycles
  (7.04 MAC/cycle). Out of line it measures 68.50.

## 4. Comparison (uiCA 6ebeeab `-arch SNB`, same compiler and flags) [uops]

| kernel | columns/pass | MAC/iter | p0/iter | uiCA cyc/iter | cycles per 128 MAC | MAC/cycle |
|---|---|---|---|---|---|---|
| #32 per-column loop (`snb_q8_0_gemm_q8`, n > 4) | 1 | 128 | 20 | 26.57 | 26.57 | 4.82 |
| llamafile tinyBLAS Q8_0 `gemm<4,2>` (plain path) | 2 | 32 | 5 | 7.75 | 31.00 | 4.13 |
| #34's numbers for the same two loops | | | | 28.86 / 53.00 per 256 | 28.86 / 26.50 | 4.44 / 4.83 |
| **this GEMM (dispatch for n > 16)** | **4** | **512** | **68** | **68.50** | **17.13** | **7.47** |

* All three bodies were taken from `-O2 -march=sandybridge` output of the code that ships (tinyBLAS
  from `llamafile/sgemm.cpp` in the same tree) and analysed without the trailing branch, per
  `docs/toolchain/REPORT.md` §4.
* tinyBLAS's own k-loop body is one (row, column, 32 k) block = 32 MAC with 5 p0 uops *plus* two
  fp16 table lookups (`unhalf()`: `movzwl` + `vmovss` into the 256 KB `ggml_table_f32_f16`) and a
  `vmulss`/`vshufps` chain to build the scale, which is what costs it the cycles that the p0 count
  alone would allow.
* PP at n = 512 therefore runs **1.55x** faster than #32's loop and **1.81x** faster than the plain
  tinyBLAS path (protocol item 6b), at identical numerics (GEMV bits). Cross-over: the GEMM wins from
  5 columns on (same argument as #30 §7), but 5..16 columns are deliberately left on the per-column
  path so that speculative-decoding verification batches stay bit-identical to n = 1 decode (#27,
  `GGML_CPU_BATCH_INVARIANT_N`).

## 5. Dispatch

`snb_q8_0_tensor_traits::compute_forward` (MUL_MAT on repacked Q8_0):

| columns | path |
|---|---|
| 1..4 | GEMV, unchanged (#32) |
| 5..16 | per-column loop, unchanged (verify batches, `GGML_CPU_BATCH_INVARIANT_N`) |
| >= 17 | 4-column GEMM; the `ncols % 4` tail on the per-column loop |

`GGML_CPU_SNB_Q8_0_GEMM=0` forces the per-column loop for A/B on the target; the work buffer grows by
one per-thread scale scratch of `tile_groups x nb x 32 B` (up to 32 KB/thread for typical k; at k = 5120, 30 KB) for n > 16.

## 6. Numerics [verified]

* Weight quants and scales: unchanged. The layout is #32's, byte-neutral; the GEMM only *reads* it.
* Activation pack: unchanged (Q8_0_A4: the regular Q8_0 `from_float` quants plus one fp32 scale per
  block).
* int32 block sums: exact, same value as the GEMV's (`pmaddubsw` pair sums <= 32258, `pmaddwd` into
  int32, |block sum| <= 516128).
* fp32: one multiply per block in ascending block order, with `dx*dy` formed the same way as the GEMV
  (`vmulps(dx4, broadcast(dy))`), so the products are the same bits and the sum is the same sum.
  GEMM output = GEMV output **bit for bit**; the test asserts it, and at model level the logits are
  identical as well (§7).
* The per-block scale conversion uses `ggml_snb_f16_to_f32_x4`, i.e. exactly the value the GEMV and
  the plain vec_dot use.

## 7. Checks run [verified]

* `tests/test-q8-0-tg-snb.cpp`: 38 100 value checks against an exact double reference built from the
  dequantized weights and activations of the same op, max rel 3.76e-08; 30 120 GEMM output elements
  bit-identical to the per-column path and to a 4-column GEMV; odd tails (17/18/19), batches up to
  512 columns, 1..576 rows (1..144 row tiles), 3-thread row splits. Under SDE `-snb` as well.
* `test-backend-ops -b CPU` Q8_0 `MUL_MAT` (127/127, incl. `m=2880,n=32,k=2880` and
  `m=32,n=509,k=2112`, which take the GEMM) and `tbo.sh --sde-subset` (498 ok / 0 fail).
* KLD, same binary, `-c 512 -b 512 -ub 512 --chunks 4 -t 2 --threads-batch 2`, tiny Q8_0 models:
  GEMM (default) vs the per-column path (`GGML_CPU_SNB_Q8_0_GEMM=0`) gives **mean KLD -0.000000**
  and identical PPL on tiny-llama and tiny-deepseek41 (they are bit-identical); both give the same
  KLD against `-nr` (no repack) as each other: 0.001251 / 0.061813 — the repack path's own fp32
  summation-order floor, unchanged by this task.

## 8. What is not verified here

* **No speed measurement on the target** (D30): uiCA assumes L1 hits for the weights and the
  activation pack; the L2/L3 behaviour of the row tiles (128 KB weights + 4-column activation slice)
  is modelled, not measured. `GGML_CPU_SNB_Q8_0_GEMM=0` is the A/B switch for the box.
* The prefilter distance (2048 B) and the 4-column tile width are guesses that only the box can
  settle; 6 and 8 columns were not built (registers: 8 weight + 4 int32 accumulators already).
* The **≥ 8 MAC/cycle** target of the spec is not reached (7.47). It is 8.0 for the int8 MACs alone
  and the exact fp32 block scale costs the difference; §3 lists the two levers that would pass it
  (6-bit activation chaining — lossy; int16 sub-scales in the layout — +6 % bytes), both of which
  need an owner decision.
* The activation pack is 4x the quants (Q8_0_A4's replication), which is what makes the loads
  shuffle-free. A leaner PP activation layout (compact 4-byte chunks + `vpshufd`) would cut the
  activation traffic 4x; measured cost: +8 p15 uops per 128 MAC, i.e. no p0 change. Follow-up.
* 2 threads per core (HT) was not modelled: the kernel is p0-bound, so HT can only hide latency.

## 9. Integration on main

The v2 branch preserves `ggml_cpu_src_data(params, src0)` for both GEMV and GEMM,
including packed NUMA replicas. The main gate already includes `test-q8-0-tg-snb`,
so its newer target list is retained. The scale tile is now indexed in complete row groups
(instead of allocating four scratch entries and converting the same scales four times per group).
The NUMA repack test adds n=19 with partial rows and a column tail. The measurements in sections
3?7 are historical Clang results from the original branch; current-head evidence belongs in the PR.
