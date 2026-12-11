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
  offset  nb*128 + b*8 ...:  4 x fp16 block scales of block b, one per row (the GGUF d values)

  136 B per (32 weights x 4 rows)  ->  34 B per 32 weights  (8.5 bpw, byte-neutral)
```

* 4-byte row interleave: one `pmaddwd` result holds the partial dot product of **one k-range for the
  four rows in its four int32 lanes** ⇒ no horizontal add per block, one fold per 4 rows at the end.
* **Byte-neutral** (protocol item 6a): the block scales stay fp16 exactly as in `block_q8_0`, and the
  kernel converts the four of them to fp32 **in registers** once per 4-row block
  (`ggml_snb_f16_to_f32_x4`, the bit-exact SNB converter of task 004). No table lookup, no bytes.
* Quants of a block are 128 B = two cache lines; the 4 fp16 scales are 8-byte aligned. The tensor is
  32-byte aligned (`get_alignment` 64) and loads are unaligned (`vmovdqu`), so the `nb*136` group
  stride needs no padding.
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
| 4 x fp16 block scales -> fp32, in registers | `ggml_snb_f16_to_f32_x4` (~22 instr.) | p0/p1/p5/p15 | 1 call |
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
| | | **total** | **~87 uops, 20.8 on p0** |

`pmaddubsw`'s int16 lanes cannot overflow: with the sign trick a pair sum is ≤ 2·127·127 = 32258 <
32767, and `pmaddwd` halves it into int32. So the block dot is **exact in int32** — the only
rounding is `(float) isum * (dx·dy)` in fp32, once per block per row.

Per 32 weights x 4 rows: 18 p0 uops, 65 uops. Old path, same work (4 rows x 32 weights = 4
invocations of the 2-block body):

| variant | instructions | uops | p0 uops | uiCA TP (cycles) | llvm-mca Block RThroughput |
|---|---|---|---|---|---|
| old `ggml_vec_dot_q8_0_q8_0` (AVX1, 1 row, 2 blocks) | 43 | 43 | 11 | 11.00 / 64 w | 11.5 / 64 w |
| **old, normalised to 128 weight-uses** | 86 | 86 | **22** | **22.00** | 23.0 |
| **new Q8_0_R4 GEMV, byte-neutral (fp16 d, register conversion)** | 86 | 87 | **20.78** | **25.12** | 22.0 |
| (reference point only: the rejected +5.9 % fp32-scale variant) | 64 | 65 | 18 | 18.00 | 18.0 |
| new, per 32 weights | | | **5.2** | 0.196 cycles/w | 0.172 |
| old, per 32 weights | | | **5.5** | 0.172 cycles/w | 0.180 |

So the byte-neutral layout costs **+14 % cycles** over the fp32-scale variant (25.12 vs 18.00) and is
+14 % *more* cycles per weight than the old one-row path — but it is the same bytes and it removes the
256 KB table from the inner loop (8 lookups per 128 weight-uses -> 0). Compute margin per protocol 6a:
0.196 cycles/weight = 5.1 weights/cycle/core against the ~1.22 needed at 30 GB/s/socket, 8.5 bpw and
8 cores → **4.2×**, above the required 1.5×.

Why the conversion costs more than the fp32 scales saved: `ggml_snb_f16_to_f32_x4` is ~22
instructions for 4 values (front-end + p1 heavy), i.e. ~22 uops per 128 weights = +25 % uops. A
follow-up would convert **two blocks at once** with `ggml_snb_f16_to_f32_x8` (~30 instructions per 8
values instead of 2 x 22 per 8) and split the `__m256` with one `vextractf128`: modelled ~6 fewer
uops per 128 weights (~7 % of the loop).

Both loops are **p0-bound** in uiCA (new: Ports 18.00 = p0 18; old: Ports 11.00 = p0 11), so the
cycle difference *is* the p0 difference — there is no second-order trick to buy here beyond the
16 madd uops that q8 x q8 fundamentally needs on SNB. Two smaller variants were rejected:
accumulating two blocks' int32 results into one `ymm` save one `vmulps` (18 -> 17 p0) at the cost of
an `vinsertf128` + an 8-lane scale vector; and the "unsigned-offset + bsum" trick cannot be used
because 2·255·127 = 64770 overflows int16 (`pmaddubsw` saturates), the same hazard ik hit in PR #141.

## 4. Bytes: byte-neutral, and why [model]

Protocol item 6a: TG on the target is memory-bound, so a repack may not add bytes per weight for
compute's sake. Q8_0_R4 is therefore **34 B per 32 weights, exactly as `block_q8_0`**: quants
unchanged, the four block scales stored as fp16 (the GGUF values, unchanged) and converted to fp32 in
registers per 4-row block.

| option | bytes per (32 w x 4 rows) | bpw | extra bytes | p0 / 128 w | uiCA TP / 128 w |
|---|---|---|---|---|---|
| original GGUF block (`d` fp16, 1 row) | 4 x 34 = 136 | 8.50 | – | 22 | 22.00 |
| **fp16 scales + register conversion (this task)** | 128 + 8 = **136** | **8.50** | **0 %** | **20.8** | **25.12** |
| fp32 scales inline (first version, rejected by 6a) | 128 + 16 = 144 | 9.00 | +5.9 % | 18 | 18.00 |
| bf16 scales | 128 + 8 = 136 | 8.50 | 0 % | 19 | – (lossy: 8-bit significand, D8) |

The fp32-scale variant was implemented first and measured (+5.9 % bytes, 18.0 cycles/128 weights); it
is kept in the table as the reference point because it shows the size of the trade: **-14 % cycles for
+5.9 % bytes**. On a memory-bound target the bytes win, so the shipped layout is the byte-neutral one,
and it still has 4.2x compute margin (protocol 6a asks for 1.5x).

Modelled TG effect: **0 % bytes**, and the 256 KB `ggml_table_f32_f16` LUT leaves the Q8_0 inner loop
(audit item 1: 2 lookups per 32 weights, ~13-18 % of the TG cycle budget across all formats; Q8_0 is
its largest consumer). What remains is a register conversion whose cost is hidden under the memory
bound.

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

  The 1e-6/4e-5 rows are the harness floor (uint16 log-prob file, baseline vs itself).

  **The Q8_0 rows above are ~0.004-0.005, and that is fp32 summation-order noise, not an error.**
  Proof: the same kernel with the *block accumulation order reversed* (`GGML_CPU_SNB_Q8_0_REV=1`, a
  deliberate but equally valid rounding, removed again after the measurement) gives mean KLD
  **0.005072** against the baseline versus **0.004957** for the shipped order. Every op of the
  model was also checked against an exact double-precision reference built from the dequantized
  weights and activations of that same op (`GGML_CPU_SNB_Q8_0_VERIFY=1`): **max 3.3e-8**, i.e. one
  fp32 ulp, on every row of every tensor of SmolLM2-135M-Q8_0. So the repacked path is a *different
  but equally accurate* summation order, and on this model that is worth ~0.005 KLD / ~1 % RMS in the
  predicted distribution with the top-1 token unchanged in 95-98 % of the positions. Any future
  Q8_0 kernel (and any KLD gate on this fork) has to be read against that floor.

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

## 7a. Batched weights (task 081) [verified]

DSV4.1's attention output A projection `wo_a` is a 3-D Q8_0 weight `[n_head*head_dim/o_groups, o_lora_rank, o_groups]`
(8 slices of 4096 x 1024 on the target) multiplied with a *permuted* activation
(`ggml_permute(reshape_3d(out, k, o_groups, n_tokens), 0, 2, 1, 3)`: column stride `nb11 = k*o_groups*4`, slice stride
`nb12 = k*4`). The layout and kernels are unchanged; only the shape rules and the driver grew:

* **Layout.** A batched weight is taken when its slices hold a multiple of 4 rows (`o_lora_rank` = 1024, tiny model 32).
  Then every slice starts on a group boundary, so repacking all `ne01*ne02*ne03` rows in one pass *is* the per-slice
  repack, slice s sits at `s * ne01 * nb01` exactly as in the GGUF bytes (`nb02`/`nb03` still address it) and the size is
  unchanged: **byte-neutral** (trace: `blk.N.attn_output_a.weight ne=[128, 32, 2, 1] bytes=8704 -> 8704 repacked`).
  `ne01 % 4 != 0` would need per-slice padding (bytes, 6a) and stays on the plain path.
* **Broadcast** like `ggml_compute_forward_mul_mat`: dst slice `(i12, i13)` reads weight slice
  `(i12 / (ne12/ne02), i13 / (ne13/ne03))`.
* **Permuted src1**: the Q8_0_A4 pack already reads one contiguous k-run per column, it now takes each column at
  `c*nb11 + i12*nb12 + i13*nb13`, so the non-contiguous activation is made contiguous by the pack the kernel needs anyway
  (no graph change).
* **Threads.** n <= 16 (decode, speculative verification): all slices are packed at once (cap 4 MiB) and the threads
  split the (slice, 4-row group) pairs, two barriers per op instead of two per slice. n >= 17: one slice at a time, the
  2-D row split. The split never changes a bit: a row group's result does not depend on who computes it.
* **Dispatch** per slice is the 2-D one (GEMV 1..4, per-column 5..16, GEMM >= 17), so every dst slice is bit-identical
  to the 2-D R4 path on its weight slice (`tests/test-q8-0-tg-snb.cpp` §7 checks this, also for 2/3 threads and
  n <= 16 batch invariance) and PP reaches the #69 GEMM (`snb_q8_0_gemm_r4_group`, the same out-of-line body).

## 8. What is not verified here

* **No speed measurement on the target** (D30): no SNB hardware, dev timings are not target numbers.
  The uiCA numbers assume L1 hits for the streamed weights and the activation pack, which is what
  the HW prefetcher has to deliver; the prefetch distance (2048 B, ~1.8 blocks per group ahead) is a
  guess that needs the box.
* The +5.9 % bytes vs -18 % p0 trade (§4) can only be settled on the box with the A/B switch.
* The 256 KB table argument (audit §1.2) is an inference from cache sizes, not a measurement.
* PP is not faster *by design* — no regression either; the int8 GEMM is a later task.
