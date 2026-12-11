# Q8_0 TG path on Sandy Bridge: Q8_0_R4 repack with fp32 scales + batch-1..4 GEMV

Task `docs/tasks/020-q8_0-tg-kernel.md` (Wave B, PLAN §2.3/§2.4, D4, D26). Code:
`ggml/src/ggml-cpu/arch/x86/snb-q8_0-gemv.h` (layout + kernels), `snb-q8_0.{h,cpp}` (buffer type,
repack hook, threading), `tests/test-q8-0-tg-snb.cpp`.
Marks: **[verified]** = read/built/tested here, **[uops]** = uiCA 6ebeeab `-arch SNB` /
llvm-mca 21.1.8 `-mcpu=sandybridge` on the loops in `tmp/mca/` (bodies taken from the emitted asm),
**[model]** = arithmetic from `docs/research/target-hardware.md` and `docs/research/fp16-audit.md`.

---

## 1. What was wrong

Q8_0 is the second kernel priority after MXFP4 because D26 puts everything that is not a routed
expert into Q8: attention (~5.4 GB/token), shared expert (~1.5 GB), Engram wkv and the head, i.e.
**~7.9 of ~12.8 GB/token** on DeepSeek V4.1 Flash (`tools/costmodel.py --model dsv41 --profile d26`).
`ggml_vec_dot_q8_0_q8_0` on this build is

* one row at a time (`nrc == 1`), so the activation block is re-fetched for every row and every
  block ends in a horizontal reduction;
* **two `ggml_table_f32_f16` lookups per 32 weights** (the weight scale `x[ib].d` and the
  activation scale `y[ib].d`), a data-dependent scalar load into a 256 KB LUT that is exactly one
  SNB core's L2 (`docs/research/fp16-audit.md` item 1, §1.2 and §5.1). The activation-side lookup
  is repeated for every row.

The audit's conclusion for item 1 was that no converter helps a scattered scalar lookup — only the
D4 repack (scales as fp32 in the layout) does. This task does that for Q8_0.

## 2. Layout Q8_0_R4 [verified]

One **group = 4 consecutive rows**, k split into Q8_0 blocks of 32 values:

```
group g (rows 4g..4g+3), bytes per group = nb * 144, nb = k/32

  offset  b*128 ..:  16 B chunks j = 0..7 of block b
      [r0 k=4j+0..3][r1 k=4j+0..3][r2 k=4j+0..3][r3 k=4j+0..3]
  offset  nb*128 + b*16 ..:  4 x fp32 block scales of block b, one per row

  144 B per (32 weights x 4 rows)  ->  36 B per 32 weights  (9.0 bpw)
```

* 4-byte row interleave: one `pmaddwd` result holds the partial dot product of **one k-range for the
  four rows in its four int32 lanes** ⇒ no horizontal add per block, one fold per 4 rows at the end.
* Quants of a block are 128 B = two cache lines, 16-byte aligned; the scale vector is 16 B aligned;
  the tensor is 32-byte aligned (`get_alignment` 64). `nb*144` is a multiple of 16, so no block ever
  straddles a misaligned chunk.
* Rows beyond `nrows` in the last group are zero-filled (scales 0) and dropped on write.

Activation side **Q8_0_A4** (one column = one token, built once per matrix per token):

```
  nb*128 B   chunk j of block b = [y4j, y4j+1, y4j+2, y4j+3] repeated 4x
  nb*4   B   one fp32 scale per block
  column stride = align64(nb*132)     (k = 5120 -> 21 KB, L1/L2 resident)
```

The int8 quants come from the regular Q8_0 `from_float`, so they are bit-identical to the baseline
path; only the block scale is kept as fp32 instead of fp16. The 4x repeat makes `pmaddubsw` take
the activation directly as a memory operand with the k-values already in the right positions.

## 3. Inner loop and ports [uops]

Per (block, 4 rows, 1 column) — 8 x 16 B weights + 8 x 16 B activation quants:

| step | instruction | port | per 128 weights |
|---|---|---|---|
| \|w\| (unsigned operand) | `vpabsb` | p1/p5 | 8 |
| sign(w)·y (signed operand) | `vpsignb` | p1/p5 | 8 |
| 16 u8·s8 MAC -> 8 sat. int16 pair sums | `vpmaddubsw` | **p0** | 8 |
| 8 int16 -> 4 int32, **one lane per row** | `vpmaddwd` | **p0** | 8 |
| accumulate 8 chunks in int32 (exact) | `vpaddd` | p1/p5 | 7 |
| int32 -> float (exact, \|sum\| <= 5.2e5 < 2^24) | `vcvtdq2ps` | p1 | 1 |
| 4 row scales · dy (one 16 B load) | `vmulps` | **p0** | 1 |
| · the int32 sum | `vmulps` | **p0** | 1 |
| fp32 accumulator, one lane per row | `vaddps` | p1 | 1 |
| weights 8 x 16 B, activation 8 x 16 B, 1 broadcast + 1 scale load, 1 prefetch | | p2/p3 | 19 |
| | | **total** | **~65 uops, 18 on p0** |

`pmaddubsw`'s int16 lanes cannot overflow: with the sign trick a pair sum is ≤ 2·127·127 = 32258 <
32767, and `pmaddwd` halves it into int32. So the block dot is **exact in int32** — the only
rounding is `(float) isum * (dx·dy)` in fp32, once per block per row.

Per 32 weights x 4 rows: 18 p0 uops, 65 uops. Old path, same work (4 rows x 32 weights = 4
invocations of the 2-block body):

| variant | instructions | uops | p0 uops | uiCA TP (cycles) | llvm-mca Block RThroughput |
|---|---|---|---|---|---|
| old `ggml_vec_dot_q8_0_q8_0` (AVX1, 1 row, 2 blocks) | 43 | 43 | 11 | 11.00 / 64 w | 11.5 / 64 w |
| **old, normalised to 128 weight-uses** | 86 | 86 | **22** | **22.00** | 23.0 |
| **new Q8_0_R4 GEMV (NCOLS = 1)** | 64 | 65 | **18** | **18.00** | 18.0 |
| new, per 32 weights | | | **4.5** | 0.141 cycles/w | 0.141 |
| old, per 32 weights | | | **5.5** | 0.172 cycles/w | 0.180 |

So: **p0 uops per 32 weights 5.5 -> 4.5 (-18 %)**, instructions -26 %, cycles -18 %, and the
256 KB table leaves the inner loop (8 lookups per 128 weight-uses -> 0).

Both loops are **p0-bound** in uiCA (new: Ports 18.00 = p0 18; old: Ports 11.00 = p0 11), so the
cycle difference *is* the p0 difference — there is no second-order trick to buy here beyond the
16 madd uops that q8 x q8 fundamentally needs on SNB. Two smaller variants were rejected:
accumulating two blocks' int32 results into one `ymm` save one `vmulps` (18 -> 17 p0) at the cost of
an `vinsertf128` + an 8-lane scale vector; and the "unsigned-offset + bsum" trick cannot be used
because 2·255·127 = 64770 overflows int16 (`pmaddubsw` saturates), the same hazard ik hit in PR #141.

## 4. Bytes: 8.5 -> 9.0 bpw, and why

| option | bytes per (32 w x 4 rows) | bpw | extra bytes | p0 / 128 w | fp16 in loop | lossless |
|---|---|---|---|---|---|---|
| original GGUF block (`d` fp16, 1 row) | 4 x 34 = 136 | 8.50 | – | 22 | 2 lookups/block/row | yes |
| **A. fp32 scales inline (this task)** | 128 + 16 = **144** | **9.00** | **+5.9 %** | **18** | **no** | yes |
| B. fp16 inline + separate fp32 copy | 128 + 8 + 16 = 152 | 9.50 | +11.8 % | 18 | no | yes |
| C. fp16 inline + exact SNB converter per block | 128 + 8 = 136 | 8.50 | 0 % | 19 (~+15 more uops) | converter (30 instr / 8 values) | yes |
| D. bf16 scales | 128 + 8 = 136 | 8.50 | 0 % | 19 | widen only (p15) | **no** (8-bit significand) |

**Chosen: A**, as the spec asks (`fp32 scales per row-block`), and because it is the only option
that removes the fp16 conversion from the loop *and* stays exactly lossless: the GGUF's fp16 `d` is
widened to fp32 exactly (bit-exact, `ggml_snb_f16_to_f32_x4`), so every weight value is unchanged
and only the summation order of the fp32 accumulator differs (§7). B is strictly worse than A
(more bytes, same speed). D is rejected by D8 (lossy scale).

**C is the honest alternative and it is byte-optimal**: same 8.5 bpw as the GGUF, same p0 count per
weight as A ±1, and no table either. It is not chosen because (a) the spec and D4 call for fp32
scales and `AGENTS.md` says "no fp16 conversion instructions -> use bf16/fp32 scales", (b) it puts a
30-instruction branch-free converter back into the hot loop (+15 uops and +1 p0 per block, ~+6 %
total uops) and re-introduces an fp16 tail. If the box turns out to be hard BW-bound and the
+5.9 % hurts, C is the fallback to try — see Follow-ups. The A/B switch for that experiment is
already in the patch: `GGML_CPU_DISABLE_SNB_Q8_0=1` restores the plain path.

**Modelled TG effect** [model]: +5.9 % bytes on Q8_0 tensors = **+0.47 GB/token = +3.6 %** of
DSV4.1's ~12.8 GB/token. Against that, the audit's item 1 (per-block fp16 scale lookups, all
formats) is 13-18 % of the TG cycle budget; Q8_0 is its largest consumer, so removing the Q8_0 part
(≈ 8-11 %) leaves a **modelled net +4..7 %** on DSV4.1, 0 % on models without Q8_0 weights, and it
also removes 256 KB (ANSNB core's whole L2) from every core's working set. This is a model, not a
measurement (D30) and it can go either way on the real box (§8).

## 5. Where this sits against the target budget [model]

Budget per weight = (bpw/8)/1.75 B/cycle/core = **0.643 cycles/weight at 9.0 bpw**
(`target-hardware.md` §4: 30 GB/s/socket over 8 cores at 2.9 GHz).

| | cycles/weight | weights per p0-cycle | share of the byte budget |
|---|---|---|---|
| new Q8_0_R4 GEMV | **0.141** | **7.1** | 22 % |
| old vec_dot | 0.172 | 5.8 | 27 % |

Both are far below the memory budget, so **Q8_0 TG is memory-bound with either kernel** and this
change cannot be sold as a raw tok/s win: it trades +5.9 % bytes for -18 % p0 and for removing the
table. The p0 headroom is what makes the packet interesting for the cases that are *not* purely
BW-bound: 2 threads per core (HT), the 2-3 column case (`ncols = 4` is 4 x 36 = 72 p0 per 128
weights = 0.563 cycles/weight, still under the budget), and the NUMA/fusion work that will put more
work on the same core. It also means the Q8_0 GEMV will not become the p0 bottleneck once the
MXFP4 kernel (task 008) and the fusion pass land.

## 6. n > 4 (PP) [verified]

`MUL_MAT` with more than 4 columns runs the **same int8 arithmetic, one column at a time**: for a
row group the weights are fetched once from DRAM and then reused from L1 (nb x 144 B, 23 KB at
k = 5120) for every further column, the activation side is the same Q8_0_A4 pack, and the
accumulator is one `__m128` (one lane per row) per column. So PP keeps the baseline's numerics
(int8 x int8, same per-block scales, same `from_float` activations) instead of, say, dequantizing
the weights to fp32 and using exact F32 activations — the latter was implemented first and measured:
it moved the mean KLD on SmolLM2-135M-Q8_0 to **0.0034** (activation quantization removed, i.e. a
quality change), which this kernel does not do (see §7 and the PR).

Cost per (column, block): 16 loads + 8 `pabsb` + 8 `psignb` + 8 `pmaddubsw` + 8 `pmaddwd` +
7 `vpaddd` + cvt/2x mul/add ~ 59 uops per 128 weight-uses = 0.46 uops/weight-use, i.e. ~8.7 MAC
per cycle per core — not slower than the baseline Q8_0 PP path (~6-7 MAC/cycle), and it reads every
weight byte once from DRAM. A proper SNB int8 GEMM (multi-column blocking, `paddw`-chained) is the
Wave C "PP GEMM" task, not this one.

Scratch: the Q8_0_A4 pack costs 132 B per block per column (4x the 34 B of a plain Q8_0 row), so the
work buffer is ~4x upstream's for a big batch (43 MB at ncols = 2048, k = 5120). It is one
allocation per graph; a leaner PP activation layout is a follow-up.

## 7. Numerics [verified]

* Weight quants and scales: **identical values** — the repack is a permutation plus an exact fp16 ->
  fp32 widening. `tests/test-q8-0-tg-snb.cpp` checks every byte of every repacked block against the
  source `block_q8_0`, and `GGML_CPU_SNB_Q8_0_TRACE=1` re-checks the first 4 rows of every tensor
  **at load, against the bytes the loader hands to `set_tensor`** (all 211 Q8_0 tensors of
  SmolLM2-135M-Q8_0: 0 mismatches).
* Activation quants: produced by the same `from_float`, so bit-identical to the baseline; the block
  scale is kept as fp32 (baseline: fp16). It is the same value (exact widening), so this is not a
  precision change.
* Summation order: the block dot is exact in int32 and multiplied by `dx·dy` **once per block** in
  fp32; the baseline splits it into 4 int32 lanes, multiplies each by `dx·dy` and folds 8 lanes at
  the end. Measured: **max 2.4e-8 relative** (magnitude-scaled), i.e. one fp32 ulp.
* Op level, through the shipped path (`ggml-cpu.dll` + `CPU_SNB_Q8_0`, compared with the plain CPU
  buffer in the same process, every row and column of 11 shapes incl. all SmolLM2-135M shapes,
  n = 1, 2, 8, and a `view` of the weight): **max 7.7e-8** relative.
* Model level (`llama-perplexity --kl-divergence`, same binary, `GGML_CPU_DISABLE_SNB_Q8_0=1`):

  | model | mode | mean KLD | max KLD |
  |---|---|---|---|
  | SmolLM2-135M-Instruct-Q8_0 | TG (`-b 1 -ub 1`) | **1e-6** | 4.2e-5 |
  | SmolLM2-135M-Instruct-Q8_0 | PP (`-b 512 -ub 512`) | **0.000000** | 4.5e-5 |
  | tiny-llama / deepseek41 / glm-dsa / qwen3moe `-f32-q8_0` | `-c 64 --chunks 2` | **0.00000**, 100 % same top-p | — |
  | control: baseline vs itself | | 1e-6 | 4.2e-5 |

  i.e. the repacked path is indistinguishable from the plain path at the resolution of the KLD
  harness (the 1e-6/4e-5 floor comes from the uint16 log-prob file).

### 7.1 Two integration traps that cost the most time here

1. **Tied embeddings.** llama.cpp shares one tensor between the token embedding (`GET_ROWS`) and the
   output projection (`MUL_MAT`) and, for the output role, reads it through a **`view`**. A `view`
   does not copy `extra` from its source, so an `is_this_my_buffer(t)` test that looks at
   `t->extra` silently sends the op back to the plain path — which then reads the R4 layout as
   `block_q8_0` and produces *garbage that still looks plausible* (mean KLD 0.005, 0.08 nats per
   log-prob, top-1 unchanged). `snb_q8_0_is_ours()` therefore follows `view_src`, `GET_ROWS` is
   implemented for the R4 layout (`snb_q8_0_dequant_row`, bit-exact), and any op on a repacked
   tensor that this file cannot compute is a hard `GGML_ABORT` instead of a silent fallback.
2. **Views beyond offset 0 cannot work** with a group-major layout: `view_offs` is computed with the
   tensor's plain `nb[1]` (34 B per 32 values), while a row group here is 144 B per 4 rows, so the
   byte offsets do not line up. Only `view_offs == 0` (same rows from the start) is supported;
   anything else aborts (and `supports_op` refuses it). A `view_offs`-aware `nb[1]` would need a
   different layout (row-major), which would lose the 4-row interleave.

## 8. What is not verified here

* **No speed measurement on the target** (D30): no SNB hardware, dev timings are not target numbers.
  The uiCA numbers assume L1 hits for the streamed weights and the activation pack, which is what
  the HW prefetcher has to deliver; the prefetch distance (2048 B, ~1.8 blocks per group ahead) is a
  guess that needs the box.
* The +5.9 % bytes vs -18 % p0 trade (§4) can only be settled on the box with the A/B switch.
* The 256 KB table argument (audit §1.2) is an inference from cache sizes, not a measurement.
* PP is not faster *by design* — no regression either; the int8 GEMM is a later task.
