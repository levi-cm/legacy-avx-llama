# 065 — SNB kernel compute-margin audit (modelled, not measured on the target)

Base: `eaac0bb97cab7990698dec0e250931189aad1052` (includes #39; Q6_K R4 task 034 and Q8_0 PP task 043 not merged). Target: eight physical cores/socket, 30 GB/s local DRAM read bandwidth/socket, 2.7 GHz base / 2.9 GHz all-core turbo. No PCAlina timing is used. **GCC coverage is fresh except where marked H; the requested current-head MSVC comparison is incomplete** (see limitations). This is an analysis-only PR; no target code/layout/numerics change.

## 1. Normalization and result

Let `B` be the complete stored bytes per distinct weight including scales, `W` distinct weights in one iteration, `C` columns (or head uses) of each weight, and `T` cycles for the iteration. Then

```
required distinct weights/core/cycle = 30e9 / (8 * frequency_Hz * B)
work rate (MAC/core/cycle)          = W * C / T
unique weight rate                  = W / T
TG margin                           = (W / T) / required
                                    = MAC_rate / (C * required)
```

The denominator is **1.388889 B/cycle/core** at 2.7 GHz (1.293103 at 2.9). Divide by B, do not multiply. GGUF sizes from `ggml-common.h` and byte-neutral R4 layouts: MXFP4 17/32, Q8_0 34/32, Q4_K 144/256, Q4_0 and IQ4_NL 18/32, IQ4_XS **136/256 = 4.25 bpw** (not 4.3125 in the TG note's margin paragraph; its layout section is correct).

For n=4, a 4-column dot reuses a weight 4 times. Comparing MAC/cycle to the **single-column** DRAM requirement would overstate margin by 4x. If four streams instead execute independent GEMVs on distinct weights with no reuse, use the n=1 row for each. If reuse is in L2/L3 rather than DRAM, the roofline is different; the table asks whether a core can receive a *new* weight at 30 GB/s/socket and do all C uses. It is not a prediction of throughput or total token time. PP is compute-bound: use actual MAC/cycle and the plain-path ratio (protocol 6b), not a DRAM margin obtained by counting each repeated weight as fresh.

**HT model:** one thread/core (8 workers/socket) gets the full rate. With two identical workers/core (16/socket), assume exactly half the ports per worker: each gets half the computed rate and half the target DRAM share (15 GB/s equivalent per eight workers). The aggregate eight-core rate/margin is consequently the same. Column `HT/thread` below is the distinct weight rate for one sibling at 2.7 GHz; the core's total is twice that. No claim of real SMT gain, cache interference, memory latency hiding or partitioned-front-end effects. Turbo-off is the 2.7 GHz column, turbo-on margin = base margin × 2.9/2.7; W/cycle is unchanged.

### TG — common table (fresh GCC 14.2.1 `-O3 -march=sandybridge`)

`T` is uiCA cycles/iteration; MCA is Block RThroughput (resource estimate); p0 from the llvm-mca resource-pressure row (dynamic assignment, **not** a count of exclusively p0 instructions). H = prior evidence, F = fresh exact-byte loop extraction. All uiCA simulations assume L1 hits. Rates are rounded at display only.

| Format / path | Compiler / evidence | C | W | T | MCA | p0 | MAC/c | Required W/c | W/c/core, HT off or sum | HT/thread W/c | Margin 2.7 | Margin 2.9 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MXFP4 R4 GEMV, default PF | GCC F | 1 | 256 | 33.33 | 30.3 | 32.99 | 7.68 | 2.614 | 7.68 | 3.84 | 2.94 | 3.16 |
| MXFP4 R4 GEMV, default PF | GCC F | 4 | 256 | 102.75 | 96.0 | 97.01 | 9.97 | 2.614 | 2.49 | 1.25 | **0.95** | **1.02** |
| Q8_0 R4 GEMV | GCC F (header wrapper) | 1 | 128 | 25.00 | 23.8 | 22.73 | 5.12 | 1.307 | 5.12 | 2.56 | 3.92 | 4.21 |
| Q8_0 R4 GEMV | GCC F (header wrapper) | 4 | 128 | 81.25 | 74.0 | 74.55 | 6.30 | 1.307 | 1.58 | 0.79 | **1.21** | **1.29** |
| Q4_K R4 GEMV | GCC F | 1 | 1024 | 131.00 | 128.0 | 124.99 | 7.82 | 2.469 | 7.82 | 3.91 | 3.17 | 3.40 |
| Q4_K R4 GEMV | GCC F | 4 | 1024 | 459.25 | 430.5 | 370.99 | 8.92 | 2.469 | 2.23 | 1.11 | **0.90** | **0.97** |
| Q4_0 R4 GEMV | GCC F | 1 | 256 | 38.40 | 34.0 | 36.05 | 6.67 | 2.469 | 6.67 | 3.33 | 2.70 | 2.90 |
| Q4_0 R4 GEMV | GCC F | 4 | 256 | 112.50 | 100.0 | 105.99 | 9.10 | 2.469 | 2.28 | 1.14 | **0.92** | **0.99** |
| IQ4_NL R4 GEMV | GCC F | 1 | 256 | 57.25 | 49.8 | 52.52 | 4.47 | 2.469 | 4.47 | 2.24 | 1.81 | 1.95 |
| IQ4_NL R4 GEMV | GCC F | 4 | 256 | 162.75 | 148.0 | 154.98 | 6.29 | 2.469 | 1.57 | 0.79 | **0.64** | **0.68** |
| IQ4_XS R4 GEMV, sub-block only | GCC F | 1 | 128 | 30.83 | 26.3 | 29.00 | 4.15 | 2.614 | 4.15 | 2.08 | 1.59* | 1.71* |
| IQ4_XS R4 GEMV, sub-block only | GCC F | 4 | 128 | 89.25 | 81.3 | 75.01 | 5.74 | 2.614 | 1.43 | 0.72 | **0.55*** | **0.59*** |
| MXFP4 fused gate/up (#17), dots only | GCC F, same two GEMVs | 1 | 512 | 66.66 | 60.6 | 65.98 | 7.68 | 2.614 | 7.68 | 3.84 | 2.94 | 3.16 |
| MXFP4 fused gate/up (#17), dots only | GCC F, same two GEMVs | 4 | 512 | 205.50 | 192.0 | 194.02 | 9.97 | 2.614 | 2.49 | 1.25 | **0.95** | **1.02** |
| all the above (including fused) | MSVC current head | 1/4 | — | — | — | — | — | as above | — | — | **unmeasured** | **unmeasured** |

*IQ4_XS sub-block result is optimistic*: outer super-block has eight sub-blocks, a scale conversion, float reduction and loop bookkeeping. The full trace (manual fixed path in §4) has MCA RThr 219.8 / 664.8 cycles at n=1/4 and 100-iteration average 240.96 / 684.36 cycles respectively; those are **not** interchangeable with uiCA throughput. The single-column budget for 1.5x is 261.12 cycles per 1024 distinct weights, versus 8×30.83=246.64 even before the scale epilogue. Only 14.48 cycles of spare budget; qualify the 1.59x as provisional, not a demonstrated full-loop pass. n=4 already fails even without outer overhead. Reproduced #33's 89.25 (not #39's 102.50): the interval is the actual repeated backedge at `15020..1573a`, with exactly 32 maddubs = 512 MACs and 32 maddwd. The disagreement is extraction, not precision or bytes. A full-loop score must include the separate scale stage.

The MXFP4 no-prefetch runtime variant is 34.40 cycles (MCA 30.0) at n=1 and 103.00 (96.0) at n=4; base margins 2.85 and 0.95. Default prefetch=1024 bytes. Fused gate/up executes the same kernel twice on separate weights, with shared packed activations and a GLU epilogue (no distinct fused dot loop); its weights and dot work both double, hence same margin. GLU and synchronization are outside this dot-only budget.

**Batch-1:** five measured full hot loops pass 1.5x even at base; IQ4_XS is close and does not yet have a full-loop uiCA proof. **Batch-4:** every multi-column weight kernel fails ≥1.5x unique-weight margin, including Q8_0 (1.21x). Most Q4 formats need 14.81–15.69 MAC/cycle just to achieve 1.5x, near the 16 MAC/cycle *unrealistic* maddubs-only ceiling. Q8_0 would need 7.84 MAC/cycle, almost the widening-limited 8 MAC/cycle before scaling. Do not interpret this as a reason to increase stored bytes (6a). It is evidence that batch reuse becomes compute-limited and should be modelled as such. Byte-neutral layouts still make sense for the primary n=1 workload.

### PP n=512 — protocol 6b (inner tile, distinct from DRAM margin)

PP repeats the same tile across columns. For HT=off / HT=on-core-sum use the listed MAC/cycle; each of two HT threads gets half (shown). Frequency changes both same-clock implementation rates proportionately. H indicates prior evidence, L means linearized CFG (fixed subloops, see §4), F exact extracted bytes. Ratio ≥1.0 required. Plain Q8/Q4_0/IQ4_NL are fresh GCC llamafile `tinyBLAS_Q0_AVX::gemm<4,2>`, not plain per-column dots (n=512 can dispatch tinyBLAS). Q4_K comparator is the earlier clang tiled path; MXFP4/IQ4_XS comparator is a historical per-column path. Those two comparisons need same-build dispatch confirmation.

| Format / PP path | Compiler / evidence | MAC/iter | T | MCA | MAC/c/core | HT/thread MAC/c | Plain MAC/c (compiler) | Ratio | 6b status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| MXFP4 8-column GEMM (#21), also fused gate/up dots | GCC H | 2048 | 202.00 | 184.0 | 10.14 | 5.07 | 3.52 (clang H) | 2.88 | indicative only |
| Q8_0 one-column sweep | GCC F (header wrapper) | 128 | 27.71 | 26.3 | 4.62 | 2.31 | 4.83 (GCC F) | **0.96** | **FAIL** |
| Q4_K four-column GEMV chunks | GCC F | 4096 | 459.25 | 430.5 | 8.92 | 4.46 | 6.42 (clang H tiled) | 1.39 | indicative only |
| Q4_0 8-column GEMM | GCC F | 2048 | 180.00 | 172.0 | 11.38 | 5.69 | 4.13 (GCC F) | 2.76 | pass inner-loop proxy |
| IQ4_NL 8-column GEMM | GCC L | 2048 | 308.25 | 286.5 | 6.64 | 3.32 | 4.08 (GCC F) | 1.63 | pass inner-loop proxy |
| IQ4_XS 8-column GEMM, sub-block only | GCC L | 1024 | 158.50 | 139.8 | 6.46* | 3.23* | 3.63 (GCC H) | 1.78* | provisional |
| all above | MSVC current head | — | — | — | — | — | — | — | unmeasured |

*IQ4_XS scale epilogue excluded, so ratio optimistic. Historical #39: 181.25 cyc/1024 MAC (5.65 MAC/c, 1.56× plain), includes its own extraction assumptions. MXFP4 #21's GCC 202 cycles is reused: current object's 8-column loop is not straight-line (conditional odd block and pointer-update subloop); did not model its full CFG. Q8_0 PP loss is confirmed on like-for-like GCC: prefill note's 4.44 vs 4.83 (0.92×) becomes 4.62 vs 4.83 (0.96×). Tails, cache residency, tile unpack/pack, per-row horizontal reduction, and barriers are not modelled; 6b is a throughput screen, not a full PP performance claim.

### Attention decode and indexer — reuse of KV, not weight GEMV

For an illustration of the same roofline normalize *one* distinct K/V element per inner traversal, not head MACs. The actual DRAM stream may be much smaller than this if the row remains cached across groups/tokens. These are not repack gates (6a), nor is n=4 tokens the same as four heads; §026 dispatch groups KQ ≤4 heads and V up to 8. FA's n=512 path is #34 tiled prefill, not a new measurement here.

| Format/path | Compiler / evidence | uses | W | T | MCA | MAC/c | W/c/core | HT/thread | Base margin | Turbo margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FA q8_0 KQ H=4, two 32-element blocks | GCC F wrapper | 4 | 64 | 44.00 | 44.0 | 5.82 | 1.455 | .727 | 1.11 | 1.20 |
| FA q8_0 V MAD H=4, one query, one block (inner query loop) | GCC F wrapper | 4 | 32 | 32.00 | 19.0 | 4.00 | 1.000 | .500 | 0.77 | 0.82 |
| FA q8_0 V MAD H=8 | GCC H #28 | 8 | 32 | 64.00 | 42.8 | 4.00 | .500 | .250 | 0.38 | 0.41 |
| FA q8_0 (current MSVC) | MSVC | — | — | — | — | — | — | — | unmeasured | unmeasured |
| Indexer q8_0, 128-wide row, 32 heads incl. dequant/reduce | MSVC H #16 | 32 | 128 | 747 | — | 5.48 | .171 | .086 | 0.13 | 0.14 |
| Indexer f16, same | MSVC H #16 | 32 | 128 | 907 | — | 4.52 | .141 | .071 | 0.20 | 0.22 |
| Indexer bf16, same | MSVC H #16 (696+48) | 32 | 128 | 744 | — | 5.51 | .172 | .086 | 0.25 | 0.27 |
| Indexer two-head/four-row dot only, 8 elements × 4 rows | GCC F wrapper | 2 | 32 | 10.04 | 9.3 | 6.37 | 3.187 | 1.594 | — | — |
| same dot only | MSVC H #16 | 2 | 32 | 10.00 | — | 6.40 | 3.200 | 1.600 | — | — |

KQ H=4 uses p0 44.0; V MAD H=4 is store-data-port bound (16×32 B stores × 2 cycles/256-bit store in 32 cycles in uiCA; llvm-mca underestimates SNB 256-bit store throughput). This is *not* a p0 bottleneck, do not attempt to cure it by changing quant weight scale representation. KQ H=8 spills in #28 and is not the dispatched kernel; #28 breaks into 4-head passes. Fresh wrapper models hot loops only, excluding scale conversion, V query setup, softmax, and cache scan. Indexer #16 measured MSVC whole rows as 640 dot + 56 reduction + 51/211/48 conversion (q8_0/f16/bf16) cycles; fresh GCC extracted dot is 10.04 vs 10.00, effectively identical, but the whole-row GCC score is not yet verified. Indexer loops over token dimension outside the same dot kernel (TG n=1, n=4, PP n=512 all per-token), no batched GEMM until task 048. #34 FA prefill historical model: KQ 64 MAC/8.69=7.36; PV 64/8=8 MAC/c, dequant 8 values/3 cyc; these are FP32 head/key tiles, not direct TG margin comparisons.

## 2. Compiler deltas and limits

Fresh GCC Q4_K n=4: 459.25 vs earlier clang -O2 384.75 cyc (+19.4% cycles / −16.2% throughput); mca estimates p0 371, **load ports 430.5 each**, p4 stores 260 per iteration. The 8.8 KiB loop is large with spills and no longer simply p0-bound. GCC vs clang is observable; do not extrapolate to MSVC. Q4_K n=1 131 vs 130 is near parity. MXFP4 current n=1/4 vs #8 33.20/103.00 is near parity. Q4_0 n=1/4 exactly reproduced #33. IQ4_NL n=1 57.25 vs 56.00 (+2.2%). IQ4_XS n=4 reproduced #33 (above); #39's 102.50 ≠ same interval. IQ4_XS PP 158.50 vs #39's 181.25 is >10% lower cycles but different linearized body/extraction; not evidence of compiler improvement. Fresh V H=4 inner loop 32 vs #28's 36.6 (−12.6% cycles); extraction/outer setup differs, not a compiler comparison.

**MSVC missing:** live host API returned PCAlina free_cores=0, RAM 0.35 GiB before work and 0.71 GiB on recheck, 100% CPU; both `.dev/build-slots/slot1` and `slot2` existed. The read-only shared `.dev/build-snb/bin/ggml-cpu.dll` was dated 07:05:44 local, before #39 merged 08:41:38; `dumpbin /exports` contains no matching internal kernel labels. It is not the audited source head, and no new MSVC build was launched under that pressure. #16's MSVC `/O2 /arch:AVX` historic dot model is explicitly labelled H above. No apples-to-apples MSVC-vs-GCC >10% claim can be made for the repacks, FA or PP. Rerun this half using `bash scripts/snb-build.sh .dev/build-snb ggml-cpu` (locked) and `dumpbin /disasm` on exact project objects/binary once resources are available, then the extraction below. A current-head full two-compiler audit remains open; no green gate claim.

## 3. Follow-ups (one per shortfall, scoped; no numeric changes here)

1. **MXFP4/fused gate-up n=4**: p0 `pmaddubsw`, `pmaddwd`, `vmulps`, nibble shifts (97 p0 pressure per 102.75 cyc). Retain batch-1 path; investigate integer chaining or eight-column scheduling without changing stored bytes/numerics. Reuse same change in fusion, separately budget the GLU epilogue. Model batch-4 as compute-limited; verify against field kit 8/16 workers.
2. **Q8_0 n=4 and PP (task 043)**: p0 widening on every 16 int8 products, 74.55/81.25 cyc at n=4; scale converter and per-column weight sweep underperform plain tinyBLAS (0.96). Reuse decoded operands across columns; need ≥4.83 MAC/c for 6b, avoid lossy int16 chaining (signed q8 products can overflow). Track n=4 R4 against 7.84 required MAC/c for 1.5 margin, not 1.31.
3. **Q4_K n=4/PP**: p0 madds/scale/shift plus gcc spill-induced load/store bottleneck (load pressure 430.5, p4=260, p0=371). Consider fewer simultaneous live columns or new byte-neutral PP kernel with smaller register live set, compare full GCC tile to plain GCC tiled including unpack. 1.5x n=4 margin would be 14.81 MAC/c, probably not practical; preserve n=1.
4. **Q4_0 n=4**: p0 madd/shift/fp16 conversion = 106 of 112.5 cyc; compare 4-column path with paired-column PP using same weights and strict batch-invariant segments (task 031). Need 14.81 MAC/c for 1.5 margin. Do not trade extra bytes for an n=4-only win.
5. **IQ4_NL n=4**: p0 immediate widening required for full codebook range (155 of 162.75 cycles) and reg spills. Reduce codebook vector live ranges; exact summation required, no offset/clamp lowering quant quality. PP passes plain proxy.
6. **IQ4_XS n=1/n=4/PP**: n=4 p0 widening, six-bit scales and load/store pressure (75 of 89.25 cycles, p4=42). n=1 full super-block margin borderline (14.48 cycles extra budget). Score full scale/epilogue with control-flow-aware model or field kit; for PP reduce spills and compare complete super-blocks. Resolve #39's different loop selection rather than taking best isolated number.
7. **FA q8_0 KQ decode**: p0 int8 madd/widen/scale; 4-head passes 1.11 illustrative unique KV margin; avoid H=8 accumulator spills. Task 041 already addresses cache sharing/split; measure with actual head and token counts.
8. **FA V MAD decode**: p4 256-bit store bandwidth, not p0; task 041/046 should distinguish store and L2/DRAM limits. Keep accumulators across more keys where possible, with KLD if arithmetic order changes.
9. **Indexer**: dot p0/p1 FP32 multiply/add and memory-operand folding (historical MSVC 10 cycles vs eight-mul peak), compute-limited by ~32 reused heads. Task 048 is PP GEMM, not TG layout change. Measure actual GCC full row and MSVC current head; use 6-row blocking only if load and register data support it.
10. **Audit closure**: build current-head MSVC, model same loop backedges / PP CFG, and run same-build plain Q4_K/MXFP4/IQ4_XS PP comparisons. Re-score FA query counts and indexer full-row costs. Q6_K repack absent from base and not scored; include once 034 merges. None of the above is a request to introduce more weight bytes.

## 4. Reproduction / extracted loop addresses

Athlon only, `nice -n 19`, one compile at a time, no whole-tree build or model execution. GCC 14.2.1 20250405, uiCA installed shared read-only at `/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain` (existing `src/uiCA/uiCA.py` and `.venv/bin/python`; version per `docs/toolchain/REPORT.md`: 6ebeeab), llvm-mca installed (21.1.8 per toolchain report). Scratch `~/lavx-scratch/065` only. Transfer `git archive --format=tar.gz -o tmp/065-ggml.tar.gz HEAD ggml/src ggml/include`, the offline wrapper `tools/kernel_margin_wrappers.cpp` and `tools/kernel_margin_extract.py` (`extract.py`) via `.dev/ssh/athlon-cp.sh`. Use `.dev/ssh/athlon.sh 'bash ~/lavx-scratch/065/<script>'` for the scripts. Exact compiler flags for the objects (same SHA, no linking; wrappers not the engine's inlined TU so allocator may differ):

```sh
cd ~/lavx-scratch/065
tar xf ggml.tar.gz
I='-Iggml/src -Iggml/include -Iggml/src/ggml-cpu -Iggml/src/ggml-cpu/arch/x86'
nice -n 19 timeout 150 g++ -O3 -march=sandybridge -mno-f16c -mno-fma -DGGML_USE_CPU_REPACK $I -c ggml/src/ggml-cpu/arch/x86/repack.cpp -o repack.o
nice -n 19 timeout 90 g++ -O3 -march=sandybridge -mno-f16c -mno-fma $I -c wrappers.cpp -o wrappers.o
nice -n 19 timeout 150 g++ -O3 -march=sandybridge -mno-f16c -mno-fma $I -c ggml/src/ggml-cpu/llamafile/sgemm.cpp -o sgemm.o
# Indexer probe: unmodified exact two helpers from ops.cpp, wrapped to keep them emitted.
python3 - <<'PY'
from pathlib import Path
s = Path('ggml/src/ggml-cpu/ops.cpp').read_text()
a = s.index('static inline __m128 ggml_indexer_reduce4(')
b = s.index('static bool ggml_indexer_use_ref', a)
Path('indexer.cpp').write_text('#include <immintrin.h>\n#define GGML_INDEXER_ROWS 4\n'+s[a:b]+'''\nextern "C" void indexer_dot2(const float *k[4],const float*q0,const float*q1,float w0,float w1,int n,__m128 &score){ggml_indexer_dots<2>(k,q0,q1,w0,w1,n,score);}\n''')
PY
nice -n 19 timeout 90 g++ -O3 -march=sandybridge -mno-f16c -mno-fma -c indexer.cpp -o indexer.o
objdump -dw -Mintel -C -j .text repack.o > repack-text.dis
objdump -dw -Mintel wrappers.o > wrappers.dis
objdump -dw -Mintel -C -j .text sgemm.o > sgemm.dis
objdump -dw -Mintel -C -j .text indexer.o > indexer.dis
```

For each straight loop below (hex addresses start and final instruction, inclusive; use exact object section), e.g. `mx_n1_a`:

```sh
python3 extract.py repack-text.dis 11230 11438 mx_n1_a
u=/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain
nice -n 19 timeout 60 "$u/.venv/bin/python" "$u/src/uiCA/uiCA.py" mx_n1_a.bin -raw -arch SNB -alignmentOffset 48 -TPonly
nice -n 19 timeout 30 llvm-mca -mcpu=sandybridge -iterations=100 mx_n1_a.s > mx_n1_a.mca
# output: 526 bytes; uiCA 33.33; MCA Block RThroughput 30.3; p0 32.99
```

`extract.py` insists on contiguous instruction bytes, no call/ret, single final backedge; saves exact raw machine bytes for uiCA (alignment = address % 64) and Intel assembly for llvm-mca. The UIca run is a steady-state loop, not a function with `ret`; MCA's `Block RThroughput` is its resource model, not `Total Cycles / iterations`. Resource row mapping is `[2]` p0, `[3]` p1, `[4]` p4, `[5]` p5, `[6.0/6.1]` load/AGU ports. All listed extracted straight loops returned numbers with both tools.

| Object | path / symbol (demangled where needed) | inclusive addresses | bytes | alignment | uiCA | MCA |
|---|---|---|---:|---:|---:|---:|
| repack.o | `ggml_gemv_mxfp4_r4_snb` n1 PF | 11230..11438 | 526 | 48 | 33.33 | 30.3 |
| repack.o | same n1 no PF | 11600..117fb | 513 | 0 | 34.40 | 30.0 |
| repack.o | `gemv_mxfp4_r4_snb_impl<4,true>` | e880..ede7 | 1389 | 0 | 102.75 | 96.0 |
| repack.o | `gemv_mxfp4_r4_snb_impl<4,false>` | f998..fef5 | 1379 | 24 | 103.00 | 96.0 |
| repack.o | `gemv_q4_K_r4_snb<1>` | 5c10..660c | 2562 | 16 | 131.00 | 128.0 |
| repack.o | `gemv_q4_K_r4_snb<4>` | 7ba0..9deb | 8785 | 32 | 459.25 | 430.5 |
| repack.o | `ggml_gemv_q4_0_r4_snb` n1 | 12a00..12c27 | 557 | 0 | 38.40 | 34.0 |
| repack.o | `gemv_q4_r4_snb<0,4>` | d0f0..d68d | 1443 | 48 | 112.50 | 100.0 |
| repack.o | `ggml_gemm_q4_0_r4_snb` PP tile8 | 17510..180a8 | 2974 | 16 | 180.00 | 172.0 |
| repack.o | `ggml_gemv_iq4_nl_r4_snb` n1 | 138b0..13c9d | 1011 | 48 | 57.25 | 49.8 |
| repack.o | `gemv_q4_r4_snb<1,4>` | aee0..ba09 | 2863 | 32 | 162.75 | 148.0 |
| repack.o | `ggml_gemv_iq4_xs_r4_snb` n1 sub-block | 14bc0..14db4 | 506 | 0 | 30.83 | 26.3 |
| repack.o | same n4 sub-block | 15020..1573a | 1824 | 32 | 89.25 | 81.3 |
| wrappers.o | `q8_n1` | 160..316 | 444 | 32 | 25.00 | 23.8 |
| wrappers.o | `q8_n4` | 620..b99 | 1407 | 32 | 81.25 | 74.0 |
| wrappers.o | `q8_pp` | 10b0..12a9 | 511 | 48 | 27.71 | 26.3 |
| wrappers.o | `fa_kq4` | 1490..1715 | 651 | 16 | 44.00 | 44.0 |
| wrappers.o | `fa_v4` | 1c98..1d99 | 263 | 24 | 32.00 | 19.0 |
| indexer.o | `indexer_dot2` | 48..e2 | 160 | 8 | 10.04 | 9.3 |
| sgemm.o | Q8_0 `tinyBLAS_Q0_AVX::gemm<4,2>` | c20..f38 | 798 | 32 | 53.00 | 48.0 |
| sgemm.o | Q4_0 `tinyBLAS_Q0_AVX::gemm<4,2>` | 3a60..3e57 | 1021 | 32 | 62.00 | 52.0 |
| sgemm.o | IQ4_NL `tinyBLAS_Q0_AVX::gemm<4,2>` | 6dd8..71cc | 1018 | 24 | 62.75 | 52.0 |

The IQ4_NL PP `1be50..1d62a` and IQ4_XS PP sub-block `4d30..5817` include peeled inner loops with a remaining branch: for each inner dot, the preceding peeled four madds plus remaining four in the loop = eight per column/block. Static instruction counts across the selected interval confirm 128 / 64 `vpmaddubsw` and same number `vpmaddwd` (2048 / 1024 MACs, respectively). The linearized interval retains branch bytes and is modelled as one path; uiCA does not replay a CFG. Report these as proxies, not exact pipeline simulation of nested control flow. Use the same Python `LINE` parser and `trace_asm` helper to normalize branch targets for the MCA model. For IQ4_XS TG full super-block, the inner loop actually repeats 8x; do not feed just the static outer bytes to uiCA as a complete block.

```sh
python3 - <<'PY'
from extract import LINE, trace_asm
from pathlib import Path
s = Path('repack-text.dis').read_text()
plans = {
 'iqxs_n1_full': [(0x14b98,0x14bb9,1),(0x14bc0,0x14db4,8),(0x14dba,0x14e33,1)],
 'iqxs_n4_full': [(0x14fe0,0x1501c,1),(0x15020,0x1573a,8),(0x15740,0x157f7,1)],
 'iqnl_pp': [(0x1be50,0x1d62a,1)],
 'iqxs_pp': [(0x4d30,0x5817,1)],
}
for name, ranges in plans.items():
    asm = trace_asm(s, ranges)
    Path(name+'.s').write_text(asm)
    print(name, asm.count('vpmaddubsw'), asm.count('vpmaddwd'))
    if name.endswith('_pp'):
        a,b,_ = ranges[0]
        raw = b''.join(bytes.fromhex(m[2]) for l in s.splitlines() if (m:=LINE.match(l)) and a<=int(m[1],16)<=b)
        Path(name+'.bin').write_bytes(raw)
PY
for x in iqxs_n1_full iqxs_n4_full iqnl_pp iqxs_pp; do
  nice -n 19 timeout 45 llvm-mca -mcpu=sandybridge -iterations=100 "$x.s" > "$x.mca"
done
nice -n 19 timeout 60 "$u/.venv/bin/python" "$u/src/uiCA/uiCA.py" iqnl_pp.bin -raw -arch SNB -alignmentOffset 16 -TPonly
nice -n 19 timeout 90 "$u/.venv/bin/python" "$u/src/uiCA/uiCA.py" iqxs_pp.bin -raw -arch SNB -alignmentOffset 48 -TPonly
# output 308.25 / 158.50; MCA 286.5 / 139.8; full IQ4_XS TG traces 219.8 / 664.8
```

Existing evidence used: `kernel-mxfp4-tg.md`, `kernel-mxfp4-pp.md`, `kernel-q4_K-tg.md`, `kernel-q8_0-tg.md`, `kernel-iq4-q4_0-tg.md`, `kernel-iq4-q4_0-pp.md`, `prefill-snb.md`; original merged PR bodies #16 (MSVC indexer), #17 (fused MXFP4 same dot), #28 (FA). No source instructions were modified; no SDE/QEMU, scan, KLD, full gate or target timing run here (docs/tools-only). Historical evidence is not a replacement for missing current-head MSVC results.

## 5. Round 2 — 2026-12-11

Audited source `2ba7d5b7be57cd31a1fd5812604571d5db7ff1bf`. This round covers Q6_K R4 (#31), Q4_K PP (#58), Q8_0 PP and batched `wo_a` (#69, #73), indexer decode and prefill tiles (#55, #50), and FA KV split (#66). It also fills in the MSVC repack rows and includes the IQ4_XS super-block scale and accumulation in TG and PP.

**TG at 2.7 GHz.** All GCC batch-1 rows clear 1.5×, with IQ4_XS at 1.54×. The MSVC models put IQ4_NL and IQ4_XS below at 1.40× and 1.24×. Q6_K clears 1.5× at batch 1 on both compilers. It needs all-core turbo to cross 1.5× at batch 2 and falls short at batches 3 and 4. Every batch-4 repack row falls short even at 2.9 GHz.

**PP at n=512.** Q6_K R4 is the clearest regression in the local compute model at 0.87× GCC and 0.84× MSVC versus the plain tiled path. Both Q8_0 GEMM and Q4_K GEMM clear the plain-path screen. IQ4_XS on GCC and IQ4_NL on MSVC are within about 2% of their plain comparators, which is too close to resolve with these traces.

### 5.1 Method

Use the normalization in §1. Q6_K stores 210 B per 256 weights. Its DRAM requirement at 30 GB/s per socket is 1.693 W/c/core at 2.7 GHz and 1.576 at 2.9 GHz. Count unique weights once even when the kernel uses them for multiple columns. For Q6_K at n=3/4, time both two-row passes over each block, counting 1024 distinct weights across the pair. The passes share the packed high-bit plane. Page/cache reuse of the plane is implicit in the L1 model.

`C` is the number of activation columns, `W` is the number of distinct weights in the modeled interval, and `RThr` is LLVM-MCA Block RThroughput. **E** uses an exact-byte loop with an L1 hit assumption and alignment `start % 64`. This alignment is section-relative for MSVC COFF objects. **L** uses the actual instructions of a fixed execution path through a block, including dynamic loop repeats, scales, and the block's float update. The branch targets are retargeted and the sequence reassembled as in #58. The instruction mix and dependencies are representative, while code alignment, branch prediction and front-end footprint are approximate. MCA resource throughput and simulated cycles per iteration are separate metrics. The paths model a steady block, excluding packing, row setup/final reduction unless performed inside that block, barriers, and cache misses.

Per-core rates apply to one worker or the sum of two identical HT siblings. A sibling gets half the core's modeled throughput and half the DRAM budget, so the margin is the same. For PP, divide both R4 and plain rates by two to get per-sibling rates, which preserves the ratio. These are L1 compute models and a socket bandwidth budget. They do not measure HT scaling or inference throughput.

### 5.2 TG weight kernels

| Format | C | W | Compiler / extraction | uiCA cycles | MCA RThr | MAC/c/core | W/c/core | W/c/HT thread | Margin 2.7 / 2.9 GHz |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| MXFP4 R4 | 1 | 256 | GCC E | 33.20 | 30.3 | 7.71 | 7.71 | 3.86 | 2.95 / 3.17 |
| MXFP4 R4 | 1 | 256 | MSVC L | 44.75 | 39.5 | 5.72 | 5.72 | 2.86 | 2.19 / 2.35 |
| MXFP4 R4 | 4 | 256 | GCC E | 102.50 | 96.0 | 9.99 | 2.50 | 1.25 | **0.96** / **1.03** |
| MXFP4 R4 | 4 | 256 | MSVC L | 135.00 | 120.3 | 7.59 | 1.90 | 0.95 | **0.73** / **0.78** |
| Q8_0 R4 | 1 | 128 | GCC E | 25.00 | 23.8 | 5.12 | 5.12 | 2.56 | 3.92 / 4.21 |
| Q8_0 R4 | 1 | 128 | MSVC L | 32.67 | 31.5 | 3.92 | 3.92 | 1.96 | 3.00 / 3.22 |
| Q8_0 R4 | 4 | 128 | GCC E | 81.25 | 74.0 | 6.30 | 1.58 | 0.79 | **1.21** / **1.29** |
| Q8_0 R4 | 4 | 128 | MSVC L | 110.25 | 103.3 | 4.64 | 1.16 | 0.58 | **0.89** / **0.95** |
| Q4_K R4 | 1 | 1024 | GCC E | 131.00 | 128.0 | 7.82 | 7.82 | 3.91 | 3.17 / 3.40 |
| Q4_K R4 | 1 | 1024 | MSVC L | 171.50 | 159.8 | 5.97 | 5.97 | 2.99 | 2.42 / 2.60 |
| Q4_K R4 | 4 | 1024 | GCC E | 459.25 | 430.5 | 8.92 | 2.23 | 1.11 | **0.90** / **0.97** |
| Q4_K R4 | 4 | 1024 | MSVC L | 429.00 | 384.3 | 9.55 | 2.39 | 1.19 | **0.97** / **1.04** |
| Q6_K R4 | 1 | 1024 | GCC L | 357.75 | 341.8 | 2.86 | 2.86 | 1.43 | 1.69 / 1.82 |
| Q6_K R4 | 1 | 1024 | MSVC L | 292.75 | 280.5 | 3.50 | 3.50 | 1.75 | 2.07 / 2.22 |
| Q6_K R4 | 2 | 1024 | GCC L | 418.00 | 395.0 | 4.90 | 2.45 | 1.22 | **1.45** / 1.55 |
| Q6_K R4 | 2 | 1024 | MSVC L | 430.50 | 378.3 | 4.76 | 2.38 | 1.19 | **1.40** / 1.51 |
| Q6_K R4 | 3 | 1024 | GCC L | 664.75 | 513.5 | 4.62 | 1.54 | 0.77 | **0.91** / **0.98** |
| Q6_K R4 | 3 | 1024 | MSVC L | 735.00 | 613.0 | 4.18 | 1.39 | 0.70 | **0.82** / **0.88** |
| Q6_K R4 | 4 | 1024 | GCC L | 824.25 | 631.3 | 4.97 | 1.24 | 0.62 | **0.73** / **0.79** |
| Q6_K R4 | 4 | 1024 | MSVC L | 803.50 | 725.0 | 5.10 | 1.27 | 0.64 | **0.75** / **0.81** |
| Q4_0 R4 | 1 | 256 | GCC E | 39.25 | 34.0 | 6.52 | 6.52 | 3.26 | 2.64 / 2.84 |
| Q4_0 R4 | 1 | 256 | MSVC L | 50.25 | 46.0 | 5.09 | 5.09 | 2.55 | 2.06 / 2.22 |
| Q4_0 R4 | 4 | 256 | GCC E | 112.50 | 100.0 | 9.10 | 2.28 | 1.14 | **0.92** / **0.99** |
| Q4_0 R4 | 4 | 256 | MSVC L | 137.00 | 127.5 | 7.47 | 1.87 | 0.93 | **0.76** / **0.81** |
| IQ4_NL R4 | 1 | 256 | GCC E | 56.00 | 49.8 | 4.57 | 4.57 | 2.29 | 1.85 / 1.99 |
| IQ4_NL R4 | 1 | 256 | MSVC L | 74.25 | 60.5 | 3.45 | 3.45 | 1.72 | **1.40** / **1.50** |
| IQ4_NL R4 | 4 | 256 | GCC E | 165.00 | 148.0 | 6.21 | 1.55 | 0.78 | **0.63** / **0.67** |
| IQ4_NL R4 | 4 | 256 | MSVC L | 184.00 | 158.3 | 5.57 | 1.39 | 0.70 | **0.56** / **0.61** |
| IQ4_XS R4 | 1 | 1024 | GCC L | 253.75 | 219.8 | 4.04 | 4.04 | 2.02 | 1.54 / 1.66 |
| IQ4_XS R4 | 1 | 1024 | MSVC L | 316.75 | 238.3 | 3.23 | 3.23 | 1.62 | **1.24** / **1.33** |
| IQ4_XS R4 | 4 | 1024 | GCC L | 731.75 | 664.8 | 5.60 | 1.40 | 0.70 | **0.54** / **0.57** |
| IQ4_XS R4 | 4 | 1024 | MSVC L | 765.00 | 676.3 | 5.35 | 1.34 | 0.67 | **0.51** / **0.55** |

MXFP4 uses the default prefetch path. Fused gate/up (#17) doubles the distinct weights and the dot cycles, giving the same dot-only margin and MAC rate from the same functions. It also incurs the GLU epilogue and any synchronization. Q8_0's #73 batched `wo_a` calls the same GEMV/GEMM with slice-specific pointers. The row counts are group aligned. Broadcast, permuted-activation packing, and NUMA placement are dispatch costs outside these rows.

IQ4_XS at n=1 needs 261.12 cycles or less per 1024 weights for 1.5× at base. GCC's full-path proxy takes 253.75 cycles, leaving 7.37 cycles of modeled headroom. The MSVC n=4 trace takes the `__isa_available < 6` branch present on Sandy Bridge. For IQ4_NL n=1 on MSVC, the unrounded turbo margin is about 1.4998×.

### 5.3 PP weight kernels (n=512)

For the aligned full-width tiles, plain MXFP4 falls back to its quantized vector dot. Plain Q8_0, Q4_0 and IQ4_NL use the AVX tinyBLAS `gemm<4,2>` path. Plain Q4_K, Q6_K and IQ4_XS dispatch to the standard AVX tiled microkernel, scored through the 256-element block's reduction, scaling and result update. Fold the inner MAC rate across complete tiles, excluding packing and driver costs for both paths. The ratio applies to shapes that take those dispatches.

| Format and paths | C | MAC/iter | Compiler / extraction | R4 uiCA cycles | R4 MCA RThr | R4 MAC/c/core | R4 MAC/c/HT thread | Plain MAC/c/core | R4/plain |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| MXFP4 R4 GEMM / plain dot | 8 | 2048 | GCC L | 228.75 | 190.8 | 8.95 | 4.48 | 3.62 | 2.47× |
| MXFP4 R4 GEMM / plain dot | 8 | 2048 | MSVC L | 228.00 | 184.0 | 8.98 | 4.49 | 4.06 | 2.21× |
| Q8_0 R4 GEMM / tinyBLAS | 4 | 512 | GCC E | 75.75 | 68.0 | 6.76 | 3.38 | 4.83 | 1.40× |
| Q8_0 R4 GEMM / tinyBLAS | 4 | 512 | MSVC L | 70.25 | 68.0 | 7.29 | 3.64 | 4.65 | 1.57× |
| Q4_K R4 GEMM / tiled | 8 | 8192 | GCC E | 717.00 | 661.0 | 11.43 | 5.71 | 6.18 | 1.85× |
| Q4_K R4 GEMM / tiled | 8 | 8192 | MSVC L | 875.00 | 750.8 | 9.36 | 4.68 | 5.94 | 1.58× |
| Q6_K R4 two pairs / tiled | 4 | 4096 | GCC L | 824.25 | 631.3 | 4.97 | 2.48 | 5.68 | **0.87×** |
| Q6_K R4 two pairs / tiled | 4 | 4096 | MSVC L | 803.50 | 725.0 | 5.10 | 2.55 | 6.05 | **0.84×** |
| Q4_0 R4 GEMM / tinyBLAS | 8 | 2048 | GCC E | 180.00 | 172.0 | 11.38 | 5.69 | 4.13 | 2.76× |
| Q4_0 R4 GEMM / tinyBLAS | 8 | 2048 | MSVC L | 191.00 | 172.0 | 10.72 | 5.36 | 4.23 | 2.53× |
| IQ4_NL R4 GEMM / tinyBLAS | 8 | 2048 | GCC L | 308.25 | 286.5 | 6.64 | 3.32 | 4.08 | 1.63× |
| IQ4_NL R4 GEMM / tinyBLAS | 8 | 2048 | MSVC L† | 473.25 | 385.0 | 4.33 | 2.16 | 4.25 | 1.02× |
| IQ4_XS R4 GEMM / tiled | 8 | 8192 | GCC L | 1279.50 | 1143.0 | 6.40 | 3.20 | 6.32 | 1.01× |
| IQ4_XS R4 GEMM / tiled | 8 | 8192 | MSVC L | 1237.50 | 1090.0 | 6.62 | 3.31 | 5.99 | 1.11× |

† MSVC IQ4_NL issues 16 calls to `iq4_r4_snb_dot_lut` per modeled block pair. The fixed path includes the call/return instructions and all 16 callee bodies. uiCA sees a linearized instruction stream. LLVM-MCA reports a 100-cycle assumed call latency, so its total-cycle estimate is unsuitable for corroborating the 1.02× ratio. Real call/return front-end cost remains open.

Q8_0's former GCC one-column PP sweep was 4.62 MAC/c against 4.83 (§1). The current MSVC one-column fallback is 128/27.57 = 4.64 MAC/c, within 0.5% of the MSVC plain model. With #69's default on, PP uses the four-column GEMM, including when #73 dispatches it over 3-D slices. The 5–16 column dense path keeps the old sweep for batch invariance. The full GCC Q4_K 8-column tile is 1.28× the GCC four-column GEMV rate (11.43/8.92). The MSVC 8-column proxy is 0.98× its four-column GEMV (9.36/9.55).

Q6_K PP includes both row-pair passes plus each pass's scale and offset correction. The GCC passes take 378.25 and 446.00 cycles per 2048 MAC. The MSVC passes take 429.00 and 374.50. Even the MCA block resource estimates sum to 631.3/725.0 against 599.2/585.2 cycles for the same 4096 MAC in tiled, so the disadvantage is present in both models. #31 compared an 81.5-cycle, four-sub-block clang fragment against a plain dot fragment. A whole PP comparison also needs the cost of the different packing paths, so the current result identifies a compute shortfall and a field-measurement target.

### 5.4 KV and indexer paths

The rates here are for compute on cached elements. KV layouts and query/head reuse do not use the 1.5× weight-repack threshold. FA #66 changes how KV rows are assigned to workers. Its workers use the same KQ and V loops, and the reducer adds an FP32 vector update per nonempty partial state. `M/S` scalar work, two exponentials per merged state, scratch initialization, and synchronization are outside that update.

| Path | Compiler | Work per modeled iteration | uiCA cycles | MCA RThr | Work/c/core | Work/c/HT thread |
|---|---|---|---:|---:|---:|---:|
| FA Q8_0 KQ, H=4 | GCC E wrapper | 256 MAC, 64 distinct K | 44.00 | 44.0 | 5.82 | 2.91 |
| FA Q8_0 KQ, H=4 | MSVC E | 128 MAC, 32 distinct K | 22.00 | 22.0 | 5.82 | 2.91 |
| FA Q8_0 V MAD, H=4 | GCC E wrapper | 128 MAC, 32 distinct V | 32.00 | 19.0 | 4.00 | 2.00 |
| FA Q8_0 V MAD, H=4 | MSVC E | 128 MAC, 32 distinct V | 32.00 | 19.0 | 4.00 | 2.00 |
| FA Q8_0 V MAD, H=8 | GCC E wrapper | 256 MAC, 32 distinct V | 64.00 | 36.3 | 4.00 | 2.00 |
| FA Q8_0 V MAD, H=8 | MSVC E | 256 MAC, 32 distinct V | 64.00 | 37.0 | 4.00 | 2.00 |
| FA KV split, FP32 partial merge | GCC E wrapper | 8 values | 3.00 | 2.3 | 2.67 | 1.33 |
| FA KV split, FP32 partial merge | MSVC E | 8 values | 3.09 | 2.3 | 2.59 | 1.29 |
| Indexer old TG, 4 rows × 2 heads | GCC E wrapper | 64 MAC | 10.04 | 9.3 | 6.37 | 3.19 |
| Indexer old TG, 4 rows × 2 heads | MSVC E | 64 MAC | 10.00 | 8.0 | 6.40 | 3.20 |
| Indexer #55 TG, 6 rows × 2 heads, width 128 | GCC E | 96 MAC | 12.00 | 12.0 | 8.00 | 4.00 |
| Indexer #55 TG, 6 rows × 2 heads, width 128 | MSVC E | 192 MAC | 26.00 | 24.0 | 7.38 | 3.69 |
| Indexer #50 PP, 4 rows × 2 queries × 1 head | GCC E wrapper | 64 MAC | 8.00 | 8.0 | 8.00 | 4.00 |
| Indexer #50 PP, 4 rows × 2 queries × 1 head | MSVC E | 64 MAC | 10.00 | 8.0 | 6.40 | 3.20 |

The PP indexer also spends a modeled 16 cycles per head and query pair on the score-reduction block for both compilers. For width 128 this gives 1024 MAC per `16*8 + 16` GCC cycles or `16*10 + 16` MSVC cycles, giving 7.11 and 5.82 MAC/c before K conversion and mask handling. The full 8-query PP tile amortizes conversion over four such query pairs per head. The older conversion-inclusive estimate from #50 is ~7 MAC/c on GCC. For TG, #55's conversion-inclusive 128-wide, 32-head model found Q8_0 improvements of 1.20× GCC and 1.11× MSVC, F16 of 1.27× and 1.21×, and BF16 of 1.19× and 1.10×. This round reproduces its exact dot rates. Those conversion-inclusive ratios still use #55's conversion and reduction blocks.

For intuition, if KQ streamed every counted Q8_0 K element from DRAM, the H=4 loop's 1.455 unique K/c implies a 1.11× base margin. The V path at H=4 and H=8 has 1.00 and 0.50 unique V/c, giving 0.77× and 0.38×. H counts heads, and KV cache hits can change the DRAM demand. FA V MAD writes 16 or 32 256-bit vectors respectively per 32 distinct elements, accounting for the 32 or 64 cycles on the SNB store-data port. At DV=512, a contributing split state needs 64 reducer vector steps (192 cycles GCC or about 198 MSVC) plus the excluded scalar/reduction overhead.

### 5.5 Follow-ups

- **Q6_K shared-column TG and PP.** GCC's batch-1 block still passes, but the two-row passes at n=3/4 and the n=512 repeat lose to the tiled comparator. Audit spill and load pressure in the 16-step byte-neutral loop, and try a separate PP tile that shares the high-bit unpack across four rows. Compare block compute and both packing paths together before changing dispatch. At n=2 both compilers need the 2.9 GHz budget to pass.
- **MXFP4 n=4 and fused gate/up.** Revisit the live accumulators and temporaries under several columns, reusing task 096's GCC work where the machine code overlaps. Keep the GLU epilogue separate in the performance budget. The batch-1 dot passes on both compilers.
- **Q8_0 n=4.** Investigate GEMM's safe eight-chunk schedule at small n while preserving the n=1 accumulation order. Treat #73 slice packing as a separate cost. Keep the 5–16 column bit-invariance requirement when comparing a replacement.
- **Q4_K and Q4_0 n=4.** Q4_K GCC remains load-pressure dominated (430.5 resource cycles on each load port in its 459.25-cycle trace). Q4_0 GCC spends about 106 of 112.5 cycles on p0. Try smaller live column sets or a per-column-compatible pair schedule as appropriate. For Q4_K PP revisit the MSVC layout or register schedule only if the slight loss against its own 4-column path matters in the field.
- **IQ4_NL n=1/4 and MSVC PP.** Reduce spill and widening costs while keeping the full codebook. Verify the MSVC hot-loop call overhead or eliminate the calls in a follow-up before clearing the close PP score. Recheck the base-clock n=1 branch on MSVC.
- **IQ4_XS n=1/4 and PP.** Reduce six-bit scale unpacking and the MSVC address setup. Evaluate full super-blocks on the target, with emphasis on GCC n=1 and PP near the thresholds. For n=4, avoid extra stored bytes for a compute-limited shape.
- **Indexer and FA.** Verify #55's conversion/reduction-inclusive cost on the current operators and check #50 with masking and short tiles. For FA, test the register-resident V accumulation direction from task 082. Compare #66's extra partial-buffer/merge cost against load balancing under real KV lengths and thread counts.

### 5.6 Reproduction

The case manifest records section or function ordinal, inclusive addresses and branch decisions. The driver prints uiCA cycles, MCA RThr, MCA p0 pressure, MCA 100-iteration average and the two widening-instruction counts. Multiply `vpmaddubsw` by 16 for the quantized dot MAC count in these intervals. The indexer dot loops use eight floats per packed multiply. Case suffixes `a` and `b` are the two Q6_K row-pair passes.

1. On PCAlina, in Git Bash, build `timeout -k 15 2400 bash scripts/snb-build.sh .dev/build-snb ggml-cpu` at the audited SHA. MSVC 19.44 from the VS 2022 Build Tools 14.44.35207 toolset, gate Release flags with `/arch:AVX`. The GCC comparisons below use GCC 14.2.1 20250405. Both use uiCA `6ebeeab` and llvm-mca 21.1.8 on Athlon.
2. Copy the following objects from `.dev/build-snb/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu` to scratch, retaining the basename and changing `.cpp.obj` and `.c.obj` to `.obj`. Run `dumpbin -nologo -disasm tmp/msvc/<basename>.obj` on each. `dumpbin -nologo -relocations tmp/msvc/repack.obj` identifies the calls in the IQ4_NL interval and the SNB branch in IQ4_XS. Transfer the objects with `athlon-cp.sh` from the main checkout's read-only `.dev/ssh`.

   ```text
   arch/x86/repack.cpp.obj
   arch/x86/snb-q8_0.cpp.obj
   llamafile/sgemm.cpp.obj
   tiled/tiled-kernel.cpp.obj
   arch/x86/quants.c.obj
   ops.cpp.obj
   ```

3. Use `git archive --format=tar.gz -o tmp/source.tar.gz 2ba7d5b7be57cd31a1fd5812604571d5db7ff1bf ggml/src ggml/include tools/kernel_margin_wrappers.cpp tools/kernel_margin_extract.py`. Transfer it and the current [model driver](../../tools/kernel_margin_round2.py) and [case manifest](../../tools/kernel_margin_round2_cases.txt) to `~/lavx-scratch/097/` (put the last two under `tools/`). Run the following in that scratch directory through `athlon.sh`. Exact blocks use `objdump` to obtain bytes. COFF uses the file offsets and section sizes from `objdump -ht`, which avoids disassembling across MSVC debug/local labels.

   ```bash
   cd ~/lavx-scratch/097
   tar xf source.tar.gz
   cpu=ggml/src/ggml-cpu
   inc=(-Iggml/src -Iggml/include -I"$cpu" -I"$cpu/arch/x86")
   isa=(-O3 -march=sandybridge -mno-f16c -mno-fma)
   compile() {
       local cc=$1 name=$2 path=$3
       shift 3
       nice -n 19 timeout -k 5 180 "$cc" "${isa[@]}" "${inc[@]}" "$@" -c "$path" -o "$name.o"
       objdump -dw -Mintel -C "$name.o" > "$name.dis"
   }
   compile g++ gcc-repack "$cpu/arch/x86/repack.cpp" -DGGML_USE_CPU_REPACK
   compile g++ gcc-q8 "$cpu/arch/x86/snb-q8_0.cpp"
   compile g++ gcc-sgemm "$cpu/llamafile/sgemm.cpp"
   compile g++ gcc-tiled "$cpu/tiled/tiled-kernel.cpp"
   compile gcc gcc-quants "$cpu/arch/x86/quants.c"
   compile g++ gcc-ops "$cpu/ops.cpp"
   compile g++ gcc-wrappers tools/kernel_margin_wrappers.cpp
   python3 - <<'PY'
   from pathlib import Path
   src = Path('ggml/src/ggml-cpu/ops.cpp').read_text()
   a = src.index('static inline __m128 ggml_indexer_reduce4(')
   b = src.index('// K row of the prefill tile:', a)
   Path('extra.cpp').write_text('#include "fa-q8_0-hc.h"\n#define GGML_INDEXER_ROWS 4\n' + src[a:b] + '''
   extern "C" void index_old(const float *k[4],const float*q0,const float*q1,float w0,float w1,int n,__m128 &score){ggml_indexer_dots<2>(k,q0,q1,w0,w1,n,score);}
   extern "C" void index_pp(const float *k[4],const float*q0,const float*q1,float w0,float w1,int n,__m128 &s0,__m128 &s1){ggml_indexer_dots2(k,q0,q1,w0,w1,n,s0,s1);}
   extern "C" void fa_merge(int64_t nb,int64_t nc,const float*p,int64_t st,float*v,float*m,float*s){ggml_fa_q8_0_hc_merge_state(nb,nc,p,st,v,m,s);}
   extern "C" void fa_v8(int64_t nb,int nq,int nh,int64_t stride,const block_q8_0*v,const float*dv,const __m256*wv,float*y){ggml_fa_q8_0_vmad_hc<8>(nb,nq,nh,stride,v,dv,wv,y);}
   ''')
   PY
   compile g++ gcc-extra extra.cpp
   for file in *.obj; do objdump -ht "$file" > "ms-${file%.obj}.sym"; done
   u=/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain
   nice -n 19 python3 -B tools/kernel_margin_round2.py "$u" tools/kernel_margin_round2_cases.txt gcc-*.dis ms-*.sym
   ```

Compiler options, fixed branch decisions and code layout affect the extraction. Reselect intervals when moving to a different source SHA or compiler. #55 supplies the historical conversion-inclusive figures, and §1 and #45 supply the old GCC Q8_0 one-column model.
