# Task 106 — stop below the 1% GLM prefill threshold

The measured KQ schedule and ideal decoded-tile reuse give **+0.48% GLM-5.3 PP** at 128K/U512 in the M1 cost model. Reuse alone gives **+0.56%** with the existing KQ rate. Both are modelled, unconfirmed until the field kit runs on the box. The PR records the prototype as a sensitivity and leaves the kernel unchanged.

## Sandy Bridge loop measurements

GCC 14.2.1 used `-O3 -march=sandybridge`. MSVC used Release `/O2 /arch:AVX` on PCAlina. The probe compiled the actual `ggml_fa_pf_kq_block<2>` body with runtime depth and head stride. Each extracted loop includes the vector instructions, address generation, loop counter and backedge. The two-depth schedule preserves each accumulator's addition order and gives each accumulator two consecutive updates per iteration.

| Compiler and KQ schedule | MAC/iteration | uiCA SNB cycles/iteration | uiCA cycles/64 MAC | llvm-mca SNB block throughput, cycles/iteration | llvm-mca cycles over 100 iterations |
|---|---:|---:|---:|---:|---:|
| GCC baseline | 64 | 8.69 | 8.69 | 8.0 | 869 |
| GCC two depths | 128 | 17.50 | 8.75 | 16.0 | 1,631 |
| MSVC baseline | 64 | 11.35 | 11.35 | 8.0 | 968 |
| MSVC two depths | 128 | 21.00 | 10.50 | 16.8 | 1,789 |

The table uses the object-relative loop alignment. At alignment zero GCC reports 17.67 cycles for the two-depth loop. The GCC baseline reproduces #34. A GCC fixed-depth and fixed-head-stride specialization for GLM (576 and 32) gives 9.00 cycles per 64 MAC at its emitted alignment. Combining that specialization with two-depth unrolling gives 9.125. Eight independent accumulator chains already cover add latency in the baseline. Unrolling reduces branch frequency but adds instructions and load pressure. The MSVC gain uses the same schedule and is outside the Linux target budget.

The GCC producer's complete steady block loop gives 10.00 cycles per 32 decoded values in uiCA and 9.8 cycles block throughput in llvm-mca. It includes the scale broadcast, eight `vpmovsxbd` instructions, four `vinsertf128` shuffles, four conversions, four multiplies, four stores and the backedge. llvm-mca assigns about 10 cycles of pressure to port 5 and 13 combined address uops to ports 2 and 3, including the store addresses. Each KQ depth reads 64 bytes of Q and broadcasts four K floats across two vectors. Pairing removes one producer and keeps the two KQ and PV passes. The model keeps its 0.375 cycles/value producer estimate to allow for scale collection, fp16 conversion and the outer row loop, which the extracted block does not cover.

## Tile and cache budget

The prototype reused #90's ascending column list and paired head blocks already assigned to the same worker. It decoded one 32-key K tile per pair. V was a view of K for both target shapes. Each block retained its own Q transpose, scores and online softmax state. Both KQ passes preceded the two softmax/PV passes. Split tail work kept single-block dispatch. No barrier or inter-thread handoff was added.

| Target shape | Decoded tile | Active KQ scratch | Active PV scratch | Total active scratch across phases | Duplicate tile stores avoided |
|---|---:|---:|---:|---:|---:|
| GLM 576/512 | 72 KiB | 233 KiB | 217 KiB | 361 KiB | 72 KiB |
| DSV4.1 512/512 | 64 KiB | 209 KiB | 209 KiB | 337 KiB | 64 KiB |

These footprints count both blocks' scores, mask entries and a 2,048-entry column list. A phase fits in the 256 KiB L2. Q and output state together exceed L2 across phases, so reuse between phases and the extra L2/L3 traffic are uncertain. The static model grants perfect producer reuse and charges zero extra cache misses, loop bookkeeping, or partial-pair overhead. It leaves the packed-K traffic, PV, softmax and existing mask-list assumptions as in the v3 budget.

## Prefill model at 128K/U512

All gains are modelled, unconfirmed until the field kit runs on the box.

| Configuration | GLM q4k ms/token | GLM PP gain | DSV4.1 d26 ms/token | DSV4.1 PP gain |
|---|---:|---:|---:|---:|
| Main | 66.109 | — | 13.331 | — |
| Two-depth GCC KQ and ideal reuse | 65.793 | +0.48% | 13.309 | +0.16% |
| Main KQ and ideal reuse | 65.740 | +0.56% | 13.305 | +0.19% |
| Theoretical 8-cycle KQ and ideal reuse | 65.055 | +1.62% | 13.257 | +0.55% |

With perfect reuse, the model needs KQ at approximately 8.41 cycles/64 MAC to reach +1% GLM PP. The measured candidate is above that limit before cache and dispatch overhead. The model records the measured prototype and the reuse-only sensitivity without substituting either into the production estimates.
