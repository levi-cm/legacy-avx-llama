# Task 107 — DSA indexer inclusive rates

**Stop both paths.** At 128K the GCC prototype gives +0.53% GLM-5.3 PP and
+0.28% TG against the checked-in M1 budget. Even the hand schedule gives
+0.64% and +0.51%. All rates and gains here are **modelled, unconfirmed until
the field kit runs on the box**. No kernel, dispatch or production rate changes.

## What counts as a score

One visible key for one query costs 32 heads × 128 FP32 MAC = 4,096 MAC.
Use Q8_0 K and aligned, contiguous full tiles. In [ops.cpp](../../ggml/src/ggml-cpu/ops.cpp)
at `825e541`, #50 converts four keys once for eight queries. Each
`ggml_indexer_dots2` pass does four keys × two queries × one head.
#55 converts six keys for one query, then `ggml_indexer_dots6<128>` does
six keys × two heads. The candidate uses four keys on both paths.

Let S be cycles for a pass including initialization, all 128 depths, horizontal
reduction, ReLU, weighting and score accumulation. C is conversion cycles
per 128-wide key including scale lookup, widening, conversion, multiply and
scratch stores. Thus PP costs 4S + C/8 cycles per score, TG costs 16S/R + C
for R keys. Rates below are 4,096 divided by that cost. Conversion is a
separate amortized producer. The dot and epilogue run in **one trace**.

| Path | S uiCA / MCA | C uiCA / MCA | Cycles/score uiCA / MCA | MAC/c uiCA / MCA |
|---|---:|---:|---:|---:|
| PP current GCC | 149.50 / 140 | 64 / 59.2 | 606.00 / 567.40 | 6.759 / 7.219 |
| PP current MSVC | 177 / 140 | 68 / 62 | 716.50 / 567.75 | 5.717 / 7.214 |
| PP GCC prototype | 138.75 / 137 | 52 / 35 | 561.50 / 552.38 | 7.295 / 7.415 |
| PP hand schedule | 138 / 137 | 38 / 39.2 | 556.75 / 552.90 | 7.357 / 7.408 |
| TG current GCC | 226 / 211 | 43.50 / 36.5 | 646.17 / 599.17 | 6.339 / 6.836 |
| TG current MSVC | 230.25 / 211 | 64.68 / 57.2 | 678.68 / 619.87 | 6.035 / 6.608 |
| TG GCC prototype | 141.50 / 138 | 52 / 35 | 618.00 / 587.00 | 6.628 / 6.978 |
| TG hand schedule | 140 / 138 | 38 / 39.2 | 598.00 / 591.20 | 6.849 / 6.928 |

MCA is Block RThroughput. For the same eight rows, llvm-mca total cycles
over 100 score passes were 14,596, 15,045, 13,741, 13,741, 21,597, 21,451,
13,843 and 13,843. The resource bound misses scheduling costs, especially
MSVC's repeated loads. GCC TG is close to #55's 642.33 cycles despite
different boundaries. #55 added isolated dot and epilogue estimates.

These are steady score loops. They exclude mask/prefix traversal, final
mask addition and output write, tails, possible Q alignment copy, function
ABI, dispatch, type/size checks and cache misses. The PP model already
charges score traffic separately. Branch bytes stay in the linearized trace,
so inner-loop fetch alignment, taken branches and prediction are approximate.
The hand schedule assumes no packing or alignment penalty.

## Schedule tested

Keep eight independent YMM accumulators. Load two aligned Q vectors and
four converted K vectors per step, sharing each K between both dots.
In PP move the query pair outside the head loop and keep both four-key scores
in one YMM register for 32 heads. TG pairs adjacent heads and gives up two
rows of reuse to remove the 4/5-row special case and free registers.

Reduce each quartet with the existing three `vhaddps` tree. Use two
`vperm2f128` (0x20, 0x31) to gather low and high halves of both quartets,
then one packed add, max against zero and multiply by the two broadcast
weights joined with `vinsertf128`. PP adds one vector. TG extracts the high
half and adds low then high to the running score. This preserves the intended
tree and head order by construction. No executable equivalence claim.

For Q8 use two memory-source XMM `vpmovsxbd` per eight bytes, then
`vinsertf128`, `vcvtdq2ps`, `vmulps` and an aligned store. This removes
the byte shift. The hand loop takes 9.50 cycles per 32 values. GCC unrolls
all four blocks and takes 52 cycles per row, actually worse than the
current TG producer. Keeping its 43.50 instead still costs 609.5 cycles.
The 128 FP adds in the dot already consume 128 cycles on port 1. Six
horizontal adds, the half sum, max and score update push the PP resource
bound to 137 before conversion. Even free conversion at that bound gives
only 1,024/137 = 7.47 MAC/c. TG needs a second ordered add.

GCC PP with depth unroll factors 1, 4 and 16 gave 138.75, 141 and 215
uiCA cycles. Full unrolling hoisted K loads into stack temporaries before
the head loop. The hand schedule uses the fully expanded depth body with
no spills. Its four-step variant gave the same 138 PP and 140 TG cycles.

## 128K sensitivity

Run `python tools/costmodel.py --m1-budget` and inspect each model's
`levers` under `pp_gain_pct` and `tg_gain_pct`. The three
`indexer_task107_*` entries substitute only the uiCA rates above.
All gains use 32 physical cores, Q8 KV and the unchanged M1 denominator
(PP 7 MAC/c at U512, TG 4,096/642.33). Negative current rows show the
effect of changing the estimate for existing code.

| Estimate | DSV4.1 d26 PP | GLM q4k PP | DSV4.1 d26 TG | GLM q4k TG |
|---|---:|---:|---:|---:|
| Current trace | −0.275% | −0.466% | −0.013% | −0.044% |
| GCC prototype | +0.314% | +0.533% | +0.083% | +0.279% |
| Hand schedule | +0.377% | +0.641% | +0.152% | +0.509% |

GLM needs 7.571 MAC/c PP or 7.371 TG for +1%. At kit U2048 PP needs
7.544 and gives +0.558% GCC or +0.671% hand. DSV4.1 needs more than
the FP32 dot ceiling on both paths.

**Baseline sensitivity matters for PP.** Replacing 7 with 6.759 for
current GCC moves GLM U512 from 66.109 to 66.418 ms/token. The prototype
at 65.758 then looks +1.004% faster (+1.051% at U2048), and the ideal
hand schedule gives +1.112% at U512. This depends on charging a slower
baseline. At trace offsets 0/16/32/48 current S was 149.5/149/149.5/149.
Using 149 drops the GCC U512 comparison to +0.96%. The MCA comparison
also saves only 15.0 cycles per score. There is no robust +1% proof against
the preset. Revisit PP if field profiling confirms a larger scan cost.

## Trace recipe

Compile the full TU using GCC 14.2.1 with
`g++ -O3 -march=sandybridge -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -c ggml/src/ggml-cpu/ops.cpp -o gcc.o`.
MSVC uses the Release /arch:AVX object from `scripts/snb-build.sh`.
Use `objdump -dw -Mintel` on ELF or extract the indicated COFF section
and disassemble as raw x86-64. Offsets below are hexadecimal, end exclusive.
Concatenate [A,B), N copies of [B,C), then [C,D). For conversion multiply
the resulting block cost by four unless the unit is a row.

| Unit | Section | A | B | C | D | N |
|---|---|---:|---:|---:|---:|---:|
| GCC PP | .text | ba64 | bab8 | bb34 | bbaf | 16 |
| GCC TG | .text | 9dd0 | 9e38 | 9ee5 | 9fb2 | 16 |
| GCC PP Q8 block | .text | 6920 | 6940 | 6979 | 6986 | 4 |
| GCC TG Q8 row | .text | a080 | a080 | a35a | a35a | 1 |
| MSVC dots2 | 761 | 2d | 94 | 104 | 17b | 16 |
| MSVC dots6 128 | 297 | 50 | a0 | 204 | 2d7 | 8 |
| MSVC row_to_f32 Q8 block | 768 | 131 | 150 | 184 | 190 | 4 |
| MSVC tg_convert 128 Q8 block | 302 | 80 | 92 | c5 | d3 | 4 |

Use `uiCA.py trace.bin -raw -arch SNB -alignmentOffset OFFSET -minIterations 50 -TPonly`
with A modulo 64 (zero for hand assembly). For LLVM 21.1.8 take AT&T
disassembly, normalize branch targets to a local label and padding to
`nop`, and run `llvm-mca -mcpu=sandybridge -iterations=100 trace.s`.
The PR includes the temporary probe and extraction scripts for reproduction.
