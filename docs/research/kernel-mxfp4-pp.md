# MXFP4 prompt-processing GEMM for Sandy Bridge: R4 layout, 8-column tile (task 030)

Code: `ggml/src/ggml-cpu/arch/x86/repack.cpp` (`ggml_gemm_mxfp4_r4_snb`, `gemm_mxfp4_r4_snb<NCP>`),
`ggml/src/ggml-cpu/repack.cpp` (`tensor_traits_mxfp4_r4_snb::run`, dispatch), tests
`tests/test-mxfp4-repack.cpp`. Active only in `__AVX__ && !__AVX2__` builds, on the #8 layout
(`docs/research/kernel-mxfp4-tg.md`) with an unchanged activation buffer.

**Headline.** On this layout the PP GEMM is bounded by port 0 at ~11.5 p0 uops per 128 weights × column,
of which 10 are irreducible (8 `pmaddubsw` + 2 `pmaddwd`). The #8 4-column GEMV already runs at 12 p0 uops
per 128 weights × column, so "decode once, many columns" is worth **+7 % at 4 columns, +10 % at 8 columns**
in uiCA — not the 1.5-2× that the same idea gives ik on formats with expensive decode (IQ2/IQ3 grids,
K-quants). §9 lists what would actually move the ceiling.

## 1. What the kernel does

Per 4-row group (`gstride` bytes = `nb` × 68 B) and per column tile of up to 8 columns:

* decode one weight block (64 B = 4 rows × 32 k) **once** into 8 unsigned byte vectors
  (`pshufb` into `kvalues_mxfp4 + 12` = 0..24): 4 loads, 8 `pand`, 4 `psrlw`, 8 `pshufb`;
* for every column: 8 `pmaddubsw` against the pre-broadcast q8 quads, chained 4+4 in int16 with 6 `paddw`,
  widened with 2 `pmaddwd(ones)`, minus the pre-computed `12·Σq` correction (1 `psubd`);
* float epilogue for a **pair of columns** in one ymm (lanes 0-3 = column 2cp, lanes 4-7 = column 2cp+1):
  one `vcvtdq2ps`, two `vmulps` (`dx·dy`, then `isum·dxy`) and one `vaddps`.

The block loop is over pairs of blocks (`b += 2`, second block's yq at +128, `yd` at +272, `ys` at +304),
with the odd last block and an odd last column handled separately (the latter by one 1-column GEMV call).

## 2. p0 ledger

| variant | p0 uops per 128 weights × column | per 32 weights × column |
|---|---|---|
| old `vec_dot_mxfp4_q8_0` AVX loop (per-row GEMV, #8 doc §3) | 13 (2 blocks) = 26 | 6.5 |
| #8 GEMV, 4 columns per pass | 12 = 8 `pmaddubsw` + 2 `pmaddwd` + 1 `vmulps` + 4 `psrlw`/4 | 3.0 |
| **this GEMM, 8 columns per pass** | **11.5** = 8 + 2 + 1 + 4/8 | 2.875 |
| floor for this layout (no decode, no float) | 10 | 2.5 |
| §5.2 U4S design (int16 sub-scales, one float step per superblock) | 10.1 | 2.53 |

* `pmaddubsw` is the int8 workhorse: 16 MAC per p0 uop, 8 per block, not reducible.
* The **2 `pmaddwd` are forced by int16 saturation**: 4 chained `pmaddubsw` = 4·2·24·127 = 24384 < 32767,
  5 would fit (30480) but 32 k gives 8 quads, so the split is 4+4 and each half needs its own widening.
  With ≤15-valued weights (Q4_0, Q4_K) one could chain all 8 → 14.2 MAC/cycle; MXFP4's +12 offset reaches 24
  and forbids it. (Sign-trick alternatives put the offset on the row side, where the correction becomes a
  per-row constant that must be multiplied by `dy` — as expensive as a real MAC column. Rejected.)
* The **1 float p0 op** is `vmulps`. `vcvtdq2ps`/`vaddps` are p1, the E8M0 decode is `punpck`/`pavgw`
  (p15/p5, no p0). `dx·dy` and `isum·dxy` are two multiplies per block × column; putting **two columns in one
  ymm** halves that to one p0 op per block × column, which is the whole reason this kernel is faster than the
  GEMV. (Two row groups in the ymm instead of two columns gives the same p0 count but needs
  16 live weight registers + 4 int32 temporaries + 4 accumulators → spills, measured 9.38 MAC/cycle, worse.)

### 2.1 The 16-register budget decides the tile

Live registers at the inner-loop peak: 8 decoded weight vectors, `NCP` ymm accumulators, 2 int32
temporaries, the LUT, dx = `8 + NCP + 5`. `NCP = 4` (8 columns) fits; the activation pointers (8 of them)
spill to the stack, which costs 38 memory uops per 473-instruction iteration and does not matter, because
p0 is the binding port (see §8).

| widening variant, 4 columns (measured, clang 22 `-O2 -march=sandybridge`) | p0 uops / 512 MAC·col | uiCA cyc / 512 MAC·col |
|---|---|---|
| `pmaddwd(ones)` (chosen) | 52 | **52.25** |
| `pxor 0x8000` + `punpck`/`pmovzxwd` widening (SSE2/4.1 only, p15) | 44 | 59.75 |

The p15 path trades 2 p0 uops for 6-7 p15 uops (`punpcklwd`/`punpckhwd`, `pmovzxwd`, `paddd`), p1/p5 saturate
(42-44 uops per iteration) and the flexible `pand`/`pxor` uops spill back onto p0 — net loss. Recorded here
because it also applies to the Q8_0/Q4_K lanes: **on SNB, moving widening off p0 does not pay**.

## 3. Tile shape and cache blocking

* **Inner tile: 4 rows × 8 columns × 2 blocks.** Weights 136 B, activations 8 × 256 B per block pair.
  The 8-column choice is a register-file constraint (§2.1), not a cache one.
* **Row tiles for > 8 columns** (`run()`): groups of 4 rows totalling ~64 KiB of weights stay in L2 while the
  8-column chunks pass over them (`ncols/8` passes). 64 KiB + 8-column activation slice (8 × `nb` × 5 B
  = 287 KB at K = 7168) do not both fit in 256 KB L2, so a bigger row tile would not help; the pass over the
  weights is L2-resident and the activation slice is re-read once per row tile either way.
* **Activation traffic is 1 B per MAC** at 4-row groups: per block and column the kernel reads 8 × 16 B of
  replicated q8 quads for 128 MAC. At 11 MAC/cycle that is 11 B/cycle from L1/L2 per core, i.e. 1/3 of L2's
  load bandwidth and 3/4 of L1's — one more reason the 4-row group is the practical floor for this layout.
  Halving it needs 8-row groups (two groups sharing the y registers), which does not reduce p0 and does not
  fit the register file at 8 columns. Follow-up.

## 4. Unsigned-offset trick and the correction term

Unchanged from #8: weights become unsigned 0..24 via a pre-offset LUT (`pshufb` on `kvalues_mxfp4 + 12`), so
`pmaddubsw` takes the *signed* activation operand straight from memory. The `+12` bias is removed per block ×
column with `isum -= 12·Σq`, where `12·Σq` was computed at quantization time (`ys` in the activation buffer,
one `int32 × 4` per block). Cost: 1 `psubd` (p15) and one 16-byte load per block × column, no p0.

Alternative (rejected): fold the correction into a per-lane int16 constant added to the int16 sum before
`pmaddwd`. Same cost (one `paddw`), and it would need a per-half-block `Σq` in the activation buffer, i.e. a
layout change for no gain.

## 5. int16 E8M0-derived scales: exact, but not worth it here

The §5.2 idea is to fold the weight scale into the `pmaddwd` operand (`pmaddwd(s, m16)` with
`m16 = [m0,m0,m1,m1,...]`, one int16 per row), so widening and scaling become one p0 uop and the float
epilogue moves to one step per superblock. For MXFP4 that is **exact** if it can be built, but it cannot be
built cheaply on this layout:

* `dx = 2^(e-128)` (`e` = the stored E8M0 byte + 1) is a power of two, so `m = 2^(e - e_min)` for a
  superblock is an integer; `pmaddwd` then returns `isum·m` exactly (no rounding at all).
* **Range:** `|isum| ≤ 32·12·127 = 48768`, so `m ≤ 2^15` keeps one block's product inside int32
  (48768·32768 = 1.6e9 < 2^31), but summing 8 blocks of a 256-k superblock overflows above `m ≤ 2^12`
  (48768·4096·8 = 1.6e9). So the exponent spread inside one 256-k superblock must be ≤ 12, with a scalar
  fallback otherwise — needs an exponent histogram of the real DSV4.1 experts, which nobody has.
* **Storage:** `m` is per (row, block) and needs 2 B instead of the current 1 B E8M0 byte → 68 → 72 B per
  block group = **+5.9 % weight bytes (+5.9 % TG traffic)**. Also `psllw` has no per-lane count on SNB
  (that is AVX2 `vpsllvd`), so `m` cannot be derived from `e` in the loop; it must be stored.
* **Activation side:** even with int16 weight scales the int32 accumulation cannot span blocks, because `dy`
  differs per 32-element block (`q8_0`). Only a per-256 activation scale (`Q8_K`-style) would let the
  epilogue move to one float step per superblock.

So: exact in principle, +5.9 % TG cost and a numerics change on the activation side in practice. Not in this
task; it is the recommended follow-up (§9). The kernel keeps the exact per-block float epilogue, i.e. **no
rounding is introduced beyond the fp16-rounded `dy` that `q8_0` already has** (identical to the plain path,
which the correctness test checks bit for bit in exact mode).

## 6. uiCA / llvm-mca (SNB), inner loop only

Loop bodies extracted from clang 22 `-O2 -march=sandybridge` output (no trailing `ret`), assembled with
`as`, run on the Athlon: `uiCA 6ebeeab -arch SNB`, `llvm-mca 21.1.8 -mcpu=sandybridge`. L1 hits assumed.
"per 1024" normalises to 1024 MAC × column so the column counts are comparable.

| kernel | columns/pass | MAC/iter | p0/iter | uiCA cyc/iter | uiCA cyc/1024 | llvm-mca RThr | MAC/cycle (uiCA) |
|---|---|---|---|---|---|---|---|
| #8 GEMV (`ggml_gemv_mxfp4_r4_snb<4>`) | 4 | 1024 | 96 | 113.50 | 113.50 | 100.3 | 9.02 |
| GEMM `NCP=2` | 4 | 1024 | 96 | 105.25 | 105.25 | 96.0 | 9.73 |
| GEMM `NCP=3` | 6 | 1536 | 140 | 158.25 | 105.50 | 140.0 | 9.71 |
| **GEMM `NCP=4` (dispatch)** | **8** | 2048 | 184 | 206.00 | **103.00** | 184.0 | **9.94** |
| GEMM, 2 row groups in the ymm (rejected) | 8 | 2048 | 192 | 248.50 | 124.25 | — | 8.24 |
| GEMM `NCP=4`, **gcc 14 -O3** (target-style build) | 8 | 2048 | 184 | 202.00 | 101.00 | 184.0 | 10.14 |

* gcc 14 `-O3` produces the same loop shape for `NCP=4` (184 p0 uops, 82 stack words) and uiCA gives
  202.00 cycles, i.e. 10.14 MAC/cycle — slightly better than clang's 9.94, so the dispatch does not
  depend on clang codegen.
* llvm-mca's resource bound equals the p0 count exactly (96 / 140 / 184), which confirms the loops are
  p0-bound by construction; uiCA's extra cycles are issue/scheduling residue: 94.8 % p0 utilisation for
  `NCP=4` (184/206 → 195.2 expected p0 with the flexible `pand` uops on p0), 85 % for the GEMV (96/113.5).
* The GEMM wins at *equal* p0 count already (105.25 vs 113.50 per 1024 at 4 columns) because the loop has
  fewer uops per MAC: no per-call pointer setup, one decode per block instead of one per 4-column chunk.
* The measured `103.00` per 1024 MAC·col at 8 columns is the number to compare with the cost model's
  assumption of ~8 MAC/cycle for int8 PP (`target-hardware.md` §4).

## 7. When it beats the 4-column GEMV (crossover)

The dispatch in `tensor_traits_mxfp4_r4_snb::run`:

| `ncols` (tokens per expert for `MUL_MAT_ID`, batch for `MUL_MAT`) | kernel | cyc / 1024 MAC·col (modelled) |
|---|---|---|
| 1-4 | GEMV (unchanged, #8) | 113.50 (4 cols) … 131 (1 col, p0 15) |
| 5-7 | GEMM 4 columns + GEMV for the odd tail | 105.25 (+ GEMV tail) |
| ≥ 8 | GEMM, 8 columns per pass | **103.00** |

Crossover is at **5 columns** (the GEMV cannot address more than 4 in one pass anyway, and the GEMM is
already 7 % cheaper there). At the target's PP operating point — ubatch 512, DSV4.1 top-6 of 384 routed
experts → ~8 tokens per expert; GLM top-8 of 256 → ~16 — `ncols` is 8-16, i.e. the 8-column tile.
`use_ref` (test-backend-ops reference mode) keeps the scalar GEMV for every column count, so the reference
path is unchanged.

## 8. Memory and port pressure (model, not measured)

Per block × column: 8 activation loads (16 B each, two cache lines per column per 8 quads), 1 `yd` load,
1 `ys` load, 1 weight load amortised (4/8) → 10.5 loads per 128 MAC = 0.082 loads/MAC; at 11 MAC/cycle that
is 0.9 loads/cycle against 2 — the load ports are at ~45 %, p0 at ~95 %. p4 (stores) is only the block-end
accumulator stores. This is the same balance as #8's TG kernel; what is *not* modelled is L2 miss behaviour
for the activation slice on the target (see §3 and the open questions).

## 9. What would actually move the ceiling

1. **Per-256 activation scales (`Q8_K`-style) + int16 weight scales** (needs `es` → 2 B or a side table):
   10.1 p0 uops per 128 weights × column = 12.6 MAC/cycle, i.e. +27 % over this kernel. Cost: +5.9 % weight
   bytes and a numerics change (`q8_0` → `Q8_K`-class activations), so it needs a KLD gate and the 019/020/025
   lanes. This is the design §5.2 actually described, and it is the only route to ~12.7 MAC/cycle.
2. **8-row groups** (two groups sharing the activation registers, `R8` layout): halves the 1 B/MAC activation
   traffic (the L2 argument in §3) but not p0. Needs 16 weight registers or a U4S byte intermediate.
3. **U4S byte buffer per row tile** (`ik`'s dequant-to-intermediate): worthless *for MXFP4* — the decode is
   only 4 p0 uops per 128 weights (8 % of the budget), so there is nothing to pre-pay; it doubles the weight
   bytes in L1/L2. Worth it for IQ2/IQ3-style grid formats (0.33 cycles/weight decode, `ik-llamacpp-cpu.md`
   §5.4), not here.
4. **A 6-bit activation quantizer** (`|q| ≤ 63`) would allow chaining 8 `pmaddubsw` into one `pmaddwd`
   (9 p0 per block = 14.2 MAC/cycle) but is lossy → needs a KLD/perplexity argument first (D8).

## 10. Modelled PP on the target (DSV4.1 d26)

Inputs: 32 cores at 2.9 GHz all-core; MXFP4 routed experts ≈ 8.6 GMAC/token (552 B total, top-6 of 384, as in
`models.md` §3); dense/attention ≈ 7.4 GMAC/token at ~8 MAC/cycle (fp32-class path); PP is compute-bound
(`target-hardware.md` §4). Time per token in units of GMAC/(MAC/cycle):

| | MXFP4 experts | rest | total | PP t/s |
|---|---|---|---|---|
| before (4-column GEMV) | 8.6/9.02 = 0.953 | 7.4/8.0 = 0.925 | 1.878 | 32·2.9e9/1.878e9 = **49.4** |
| after (8-column GEMM) | 8.6/9.94 = 0.865 | 0.925 | 1.790 | **51.8** |

+4.9 % on DSV4.1 PP overall, +10 % on the MXFP4 expert GEMM itself. These are uiCA/MAC-cycle numbers, not
target measurements (D30); the 021 cost model's PP ceiling (39.6 → 55.9 t/s) uses 8 MAC/cycle for int8 and
therefore already under-estimates both rows. The barrier/NUMA terms of that model are untouched here.

## 11. Open questions / not verified

* Exponent-spread histogram of real DSV4.1 MXFP4 experts (decides whether §9.1 needs a fallback path).
* L2 behaviour of the activation slice at K = 7168 on the target (8 columns × 287 KB does not fit 256 KB L2;
  the slice is re-read once per row tile). Not modelled by uiCA; needs the field kit.
* Whether HT (16 threads/socket) helps this kernel: p0-bound, so at most latency hiding; not measured.
* Software prefetch distance (`GGML_MXFP4_R4_SNB_PREFETCH`, shared with the GEMV) on the target.
* The +5.9 % weight-byte cost of §9.1 vs the +27 % PP gain is a TG/PP trade-off nobody has measured on the box.
