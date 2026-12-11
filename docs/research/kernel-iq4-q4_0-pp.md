# Q4_0 / IQ4_NL / IQ4_XS prompt-processing GEMM for Sandy Bridge: R4 layout, 8-column tile (task 045)

Code:
- `ggml/src/ggml-cpu/arch/x86/repack.cpp`: `gemm_q4_r4_snb_32<FMT, NCP>` (Q4_0, IQ4_NL), `gemm_iq4_xs_r4_snb<NCP>`,
  `q4_r4_snb_w8`, `q4_r4_snb_decode_lin` / `iq4_r4_snb_decode_lut`, `q4_r4_snb_dot_lin` / `iq4_r4_snb_dot_lut`,
  entry points `ggml_gemm_{q4_0,iq4_nl,iq4_xs}_r4_snb`.
- `ggml/src/ggml-cpu/repack.cpp`: per-format `gemm()` / `gemm_ncols` in the policies, `select_gemm()`, the dispatch in
  `q4_r4_snb_run()`.
- `tests/test-iq4-q4_0-repack.cpp` (m = 17..512 cases); the existing `mul_mat_repack_iq4` / `mul_mat_id_repack_iq4`
  groups of `scripts/tbo.sh` already run the n > 16 shapes in the gate.
Follow-up of #33 (`docs/research/kernel-iq4-q4_0-tg.md`), protocol item 6b. Active only in `__AVX__ && !__AVX2__`
builds, on the unchanged #33 layouts and activation buffers.

**Headline.** PP at n = 512 was #33's 4-column GEMV chunking, which re-decodes every weight block once per 4 columns
and walks the weight stream `ncols/4` times. The GEMM decodes a 4-row block once and reuses it for 8 columns, pairs
two columns in one 256-bit float accumulator, and halves the passes over the weight tile. uiCA (SNB) per weight ×
column: **Q4_0 0.087 (−26 %), IQ4_XS 0.177 (−13 %), IQ4_NL 0.152 (−5 %)** versus the same-session measurement of the
4-column GEMV, and **2.8× / 1.55× / 1.7×** versus the plain per-column `vec_dot` path. Dispatch is `ncols > 16`
(`GGML_CPU_BATCH_INVARIANT_N`, #27), so 5..16-column batches (speculative verification) keep the per-column GEMV and
its accumulation order; nothing changes for n ≤ 16.

## 1. What the kernel does

Per group of 4 rows (`gstride = 4*ne01`, the #33 layout), per column tile of up to `2*NCP = 8` columns:

* **decode one weight block once**: Q4_0 = 4 × 16 B loads, 4 `psrlw`, 8 `pand` (nibbles → 8 vectors in activation
  quad order); IQ4_NL/IQ4_XS = the same plus 8 `pshufb` into the signed codebook `kvalues_iq4nl`;
* **per column**: the format's integer dot product (below), widened to int32, then a float epilogue for a **pair of
  columns** in one ymm (lanes 0-3 = column `2cp`, lanes 4-7 = column `2cp+1`): `vcvtdq2ps`, `dx·dy` (one `vmulps`,
  the fp16 block scale decoded with #6's `q4_r4_snb_f16x4` and duplicated into both halves), `isum · dxy`, `vaddps`.
  One `vmulps` per block × column instead of the GEMV's two;
* the pair loop walks blocks in twos (the activation buffer is a pair of 320-byte block areas), so the odd last block
  is one extra half iteration and an odd column count ends with one 1-column GEMV call from the caller.

The activation buffers, their quantizers (q8_0 for Q4_0/IQ4_NL, q8_K for IQ4_XS), the fp16 scale handling and the
`8·Σq8` offset for Q4_0's `(q − 8)` are unchanged from #33, so **every integer dot product is bit-identical to the
GEMV and to the plain path**; only the fp32 accumulation order differs (the GEMV folds even/odd blocks, the GEMM
accumulates per block) — see §6.

## 2. p0 ledger (p0 uops per 128 weights = one 4-row block × one column)

SNB p0 (1 uop/cycle) is where `pmaddubsw`, `pmaddwd`, `psrlw`, `pmullw` and `vmulps` live (uops.info SNB table:
`PMADDUBSW`/`PMADDWD` = 1 uop `1*p0`, `PSRLW xmm,imm` = `1*p0`, `PSHUFB`/`PSIGNB` = `1*p15` at 0.5 cyc, `PAND` =
`p015` at 0.33, `PADDW`/`PADDD` = `p15` at 0.5).

| format | integer dot | p0 | decode (÷8 cols) | float (÷2 cols) | fp16 (÷8) | **total** |
|---|---|---|---|---|---|---|
| Q4_0 | 8 `pmaddubsw` chained in int16 + **1** `pmaddwd`, minus `8·Σq8` | 9 | 0.5 (`psrlw`) | 1.0 | 0.25 | **10.75** |
| IQ4_NL | 8 × (`pmaddubsw` + `pmaddwd`), `|v|` operand + `psignb` sign trick | 16 | 0.5 | 1.0 | 0.25 | **17.75** |
| IQ4_XS | as IQ4_NL, sub-block scale folded into the `pmaddwd` | 16 | 0.5 (`psrlw`) + 0.6 (`ls` unpack) | 0.125 (one step per super-block) | 0.06 | **17.75** |

The Q4_0 result is the interesting one: **the GEMV's int16 chain is only 4 quads long** (one `pmaddwd` per half block,
2 per block × column), because each activation pair of the GEMV feeds at most 4 quads into one chain. A GEMM block
feeds all 8 quads, and Q4_0's nibbles are 0..15 (unsigned) with `|q8| ≤ 127`, so 8 chained `pmaddubsw` stay in int16:

    |sum| ≤ 8 quads · 2 products · 15 · 127 = 30 480 < 32 767

That is exact integer arithmetic (no saturation), so Q4_0 gets away with **one** `pmaddwd` per block × column: 9 p0
instead of the GEMV's 10, and 10.75 instead of 12.5 including decode and float.

IQ4_NL/IQ4_XS cannot do that: the codebook spans −127..113 and the sign trick makes both operands signed-magnitude,
so one `pmaddubsw` lane can already reach `2 · 127 · 127 = 32 258` and every one has to be widened at once (8
`pmaddwd`). The GEMM still wins there by amortising the decode over 8 instead of 4 columns (1 → 0.5 `psrlw`) and by
halving the float epilogue (2 → 1 `vmulps` per block × column); the `psignb`/`pshufb` work is p15 and not binding
(~18 p15 per block × column against 2/cycle).

## 3. Tile shape, dispatch and cache blocking

* **Inner tile: 4 rows × 8 columns × 2 blocks.** Live registers: 8 decoded weight vectors + `NCP = 4` ymm
  accumulators + 2 int32 temporaries + LUT/mask (Q4_0 has no LUT, IQ4 needs one). The 8-column tile is the
  register-file limit, exactly as in #21; 4 columns (`NCP = 2`) is the fallback and is 10-12 % slower per
  weight × column on Q4_0/IQ4_NL and 12 % slower on IQ4_XS.
* **Row tiles for > 8 columns** (`q4_r4_snb_run`): groups of 4 rows totalling ~64 KiB of weights stay in L2 while the
  8-column chunks pass over them. To first order PP weight traffic is `ncols/8` passes over the tile instead of
  `ncols/4`, i.e. **half at n = 512** (64 vs 128 passes). uiCA does not model that; it is the second reason the GEMM
  is the right path at n = 512 and it costs nothing when the tile is L1/L2 resident.
* **Dispatch**: `use_gemm = gemm != nullptr && ncols > GGML_CPU_BATCH_INVARIANT_N`, i.e. `n > 16` columns. 5..16
  columns keep #33's 4-column chunking, so speculative-decoding verification batches stay bit-identical to n = 1
  decode (#27). Inside a chunk the even part runs the GEMM and an odd trailing column runs one 1-column GEMV.
  `use_ref` (test-backend-ops reference mode) keeps the scalar GEMV for every column count, so the reference path is
  unchanged.

## 4. uiCA (SNB), PP at n = 512

Loop bodies extracted from the gcc 14.2.1 `-O3 -march=sandybridge` object (the loop body only, no `ret`; the
drivers carry a `noinline` attribute so each column tile has its own symbol), assembled with `as`, run on the Athlon
with `uiCA 6ebeeab -arch SNB`. All numbers assume L1 hits. "w·c" = weight × column pairs per iteration, so
`cyc / w·c` is directly comparable across kernels and column counts. `p0/128w·c` is the structural cost from §2.

| kernel | cols/pass | w·c/iter | insns | p0/iter | p0/128w·c | uiCA cyc/iter | **cyc/w·c** | **MAC/cyc** |
|---|---|---|---|---|---|---|---|---|
| plain `ggml_vec_dot_q4_0_q8_0` | 1 | 64 | 54 | 9 | 18.00 | 15.43 | 0.2411 | 4.15 |
| plain `ggml_vec_dot_iq4_nl_q8_0` | 1 | 64 | 56 | 11 | 22.00 | 16.23 | 0.2536 | 3.94 |
| plain `ggml_vec_dot_iq4_xs_q8_K` | 1 | 256 | 249 | 41 | 20.50 | 70.50 | 0.2754 | 3.63 |
| #33 GEMV Q4_0 (`gemv_q4_r4_snb<0,4>`) | 4 | 1024 | 293 | 100 | 12.50 | 112.50 | 0.1099 | 9.10 |
| #33 GEMV IQ4_NL (`gemv_q4_r4_snb<1,4>`) | 4 | 1024 | 614 | 148 | 18.50 | 162.75 | 0.1589 | 6.29 |
| #33 GEMV IQ4_XS (`gemv_iq4_xs_r4_snb<4>`) | 4 | 512 | 376 | 78 | 19.50 | 102.50 | 0.2002 | 5.00 |
| **GEMM Q4_0 `NCP=4` (dispatch)** | **8** | 2048 | 597 | 172 | **10.75** | 178.50 | **0.0872** | **11.47** |
| **GEMM IQ4_NL `NCP=4` (dispatch)** | **8** | 2048 | 1236 | 284 | **17.75** | 310.25 | **0.1515** | **6.60** |
| **GEMM IQ4_XS `NCP=4` (dispatch)** | **8** | 1024 | 693 | 142 | **17.75** | 181.25 | **0.1770** | **5.65** |
| GEMM Q4_0 `NCP=2` | 4 | 1024 | 334 | 92 | 11.50 | 100.50 | 0.0981 | 10.19 |
| GEMM IQ4_NL `NCP=2` | 4 | 1024 | 667 | 148 | 18.50 | 167.00 | 0.1631 | 6.13 |
| GEMM IQ4_XS `NCP=2` | 4 | 512 | 385 | 74 | 18.50 | 101.25 | 0.1978 | 5.06 |

* **Calibration**: the same pipeline reproduces #33's published plain-path rows exactly (0.2411/0.2536/0.2754 vs
  0.241/0.254/0.275, 4.15/3.94/3.63 MAC/cycle), and its GEMV rows for Q4_0 (112.50 vs 112.50) and IQ4_NL (162.75 vs
  162.75). The IQ4_XS GEMV row reads 102.50 here against the 89.25 in `kernel-iq4-q4_0-tg.md`; the loop is the same
  code, the extracted `while`-body candidate differs by one peeled iteration (±13 %). Against that older number the
  IQ4_XS GEMM is at parity (0.177 vs 0.174); against this session's apples-to-apples measurement it is −13 %.
* **PP at n = 512** is `ncols / (2*NCP)` passes of the same loop, so the per-iteration rate *is* the n = 512 rate:
  the GEMM is 2.8× (Q4_0), 1.7× (IQ4_NL) and 1.55× (IQ4_XS) the plain path, and 1.26× / 1.05× / 1.13× the repack's
  own 4-column GEMV, with half the weight-tile passes on top.
* **Where the headroom went**: Q4_0 runs at 172 p0 uops in 178.5 cycles (96 % p0-bound, 597 instructions =
  3.3 IPC) — the GEMM is essentially at its p0 floor, and the floor is 10.75 p0 uops per 128 weights × column
  (9 integer + 1.75 for decode/float/fp16). IQ4_NL is at 284 p0 in 310.25 cycles (91 %) but its body is 1236
  instructions (4.0 IPC) because gcc spills the decoded codebook vectors, and IQ4_XS is at 142 p0 in 181.25 cycles
  (78 %, 3.8 IPC): both are partly *issue*-bound from spill traffic, not p0-bound.

## 5. What would move the ceiling

1. **IQ4 codebook without the sign trick** (both IQ4 formats): the 8 `pmaddwd` per block × column exist only because
   `|v|` can reach 127. A 7-bit activation quantizer (`|q| ≤ 63`) would allow chaining 2-4 `pmaddubsw` into one
   widening (14.2 MAC/cycle at 8 chains), but that is lossy and needs a KLD argument (D8).
2. **Biasing IQ4's codebook to unsigned** (the trick that works for MXFP4's `+12`) does *not* work here: the codebook
   spans 241 values, so `2 · 241 · 127 > 32767` saturates int16 even for a single `pmaddubsw`.
3. **Fewer spills in the IQ4 loops** (est. +10-15 % on IQ4_NL, +20 % on IQ4_XS): the codebook vectors (`v[8]` and
   their `|v|`) plus 8 int32 accumulators for IQ4_XS's super-block sum do not fit in 16 registers. Options: 8-row
   groups (halves the activation traffic but not p0), a U4S byte intermediate (#21 §9.3, worthless for MXFP4's cheap
   decode, potentially useful here), or restructuring the IQ4_XS loop so the int32 sum over the 8 sub-blocks stays in
   memory without spilling the codebook.
4. **16-column tiles**: `NCP = 8` needs 8 more accumulators — pure spills, no p0 saving. Rejected.

## 6. Correctness

`tests/test-iq4-q4_0-repack.cpp`, 402 cases, 1 and 2 threads, natively and under SDE `-snb`:

* MUL_MAT: k ∈ {32, 96, 256, 2880} (Q4_0/IQ4_NL), {256, 768, 1024, 3072} (IQ4_XS) × n ∈ {4, 12, 36} × m ∈ {1..5, 8,
  16, 17}, plus **m ∈ {18, 19, 23, 32, 33, 64, 512}** (GEMM tiles of 8 columns plus 2/4/6-column and odd trailing-column
  tails), k=1024/n=1028 at m = 1/9/17/33, batched src1 (b2 = 2) and m = 17.
* MUL_MAT_ID: broadcast (n11 = 1) and per-slot (n11 = n_used) src1, 1/2/3/9/33/21 tokens, per-token columns above
  the dispatch bound, and duplicate expert ids (two ids in one token row) incl. a 19-token PP case.
* Three paths compared per case: plain buffer (per-column `vec_dot`), CPU_REPACK SIMD (GEMV below 16 columns, GEMM
  above), CPU_REPACK `use_ref` (scalar kernel on the same repacked layout → the GEMM's reference). Max NMSE 1e-14.
* A build with a temporary print in the three GEMM entry points shows the dispatch really is taken: 750 calls over the
  suite, at `ncols = 2/4/6/8` (733 × 8) for all three formats — so the PP tile and the odd tails are all exercised.
* `test-backend-ops -b CPU --repack` (Gate 3) covers the same shapes against the ggml reference through the existing
  `mul_mat_repack_iq4` / `mul_mat_id_repack_iq4` groups (`scripts/tbo.sh`), which select n = 21/32/33/64/512 MUL_MAT and
  n = 17/32/33/64/300/600 MUL_MAT_ID cases. No separate PP group: the `--sde-subset` budget is 600 s and main already
  fills it to ~90 % (the two iq4 groups alone are 308 s + 171 s under SDE), so added groups only push the gate to
  `verdict=BUDGET`.

## 7. KLD (GEMM vs GEMV, repack vs `--no-repack`)

`llama-perplexity --kl-divergence`, `-c 512 --chunks 2 -t 2 -tb 2`, text `scripts/tiny-models/kld-text.txt`,
models quantized from the shared tiny f32 GGUFs (`llama-quantize`, 2 threads). Two comparisons per model:

| model | repack @ub 512 (GEMM) vs plain @ub 512 | repack @ub 512 (GEMM) vs repack @ub 128 (GEMV) |
|---|---|---|
| tiny-llama Q4_0 | 0.001744 ± 0.000043, top-1 96.47 % | −0.000000 ± 0.000001, top-1 100.00 % |
| tiny-llama IQ4_NL | 0.001867 ± 0.000048, top-1 96.67 % | 0.000001 ± 0.000001, top-1 100.00 % |
| tiny-llama IQ4_XS | 0.002933 ± 0.000084, top-1 93.33 % | 0.000000 ± 0.000001, top-1 100.00 % |
| tiny-deepseek41 (MoE) Q4_0 | 0.032843 ± 0.014354, top-1 95.10 % | 0.000810 ± 0.000025, top-1 98.63 % |
| tiny-deepseek41 (MoE) IQ4_NL | 0.098163 ± 0.030485, top-1 94.31 % | 0.028810 ± 0.019646, top-1 96.86 % |

* Column 2 is the repack's own cost against the plain path — the same magnitude #33 reported (0.0014 / 0.0010 /
  0.0027 on tiny-llama, 0.023 / 0.058 on deepseek41). For tiny-llama it is also identical at `-ub 128` and
  `-ub 512`, i.e. the GEMM's fp32 order changes nothing measurable there.
* Column 3 is the direct GEMM-vs-GEMV check (same weights, same tokens, only the column count differs): at or below
  the 16-bit logit-storage floor for the dense model, and inside the MoE model's own batch-split noise (0.02-0.08,
  `kernel-iq4-q4_0-tg.md` §8) for deepseek41 — its per-expert token groups land on either side of the 16-column
  dispatch bound, so the two runs use different kernels *and* different per-expert column counts.
* The plain-path batch split itself is bit-invariant here (−1e-6 for all three formats, top-1 100 %), so the
  differences are entirely the repacked kernels' fp32 summation order.

## 8. Modelled PP on the target

DSV4.1 Flash routed experts are MXFP4 (task 030); the Q4/IQ4 formats matter for GLM-5.3-class models and for
Q4_0/Q4_K mixes (D3). Per weight × column the GEMM needs `p0/128w·c / 128` cycles at best (Q4_0 0.084,
IQ4_NL 0.139, IQ4_XS 0.139) against the plain path's 0.241/0.254/0.275, so a PP pass over a Q4/Q6-mixed model gains
the same 1.5-2.8× on the 4-bit-matrix GEMMs; the memory bound (protocol 6a) is untouched because the layouts and
their bytes are unchanged.

## 9. Open questions / not verified

* L2/L3 behaviour of the 8-column tile at K = 4096..7168 on the target (the activation slice per 8-column chunk does
  not fit in 256 KiB L2; the weights tile is re-read `ncols/8` times). Not modelled by uiCA; needs the field kit.
* The IQ4_XS GEMV row of the #33 design note (89.25 cyc) vs this note's re-measurement of the same loop (102.50):
  which extraction is the steady state should be settled with a real target measurement.
* No GLU fusion for these formats (022 is MXFP4-only) — unchanged follow-up from #33.
