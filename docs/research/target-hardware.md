# Target hardware model: Cisco UCS C420 M3, 4x Xeon E5-4650 (SNB-EP)

Marks: **[V]** = checked against a source fetched for this doc · **[K]** = well documented, not re-fetched · **[I]** = inferred/estimate, verify on box.
Source keys (S1..S20) at bottom.

## 0. TL;DR (what changes vs CONTEXT.md)

- **Memory is very likely DDR3-1333, not 1600** → 170.7 GB/s theoretical, not 204.8. 1 TB in 48 slots is only possible as 32x 32 GB LRDIMM (2 DPC), and Sandy Bridge-EP (v1) runs 4R LRDIMM at 2 DPC at max 1333 (1.5 V) / 1066 (1.35 V). [V S2,S4] Confirm with `dmidecode -t 17` → "Configured Clock Speed".
- **Realistic all-socket bandwidth ≈ 85-95 GB/s STREAM-triad** (one measured 4x E5-4650 / 32 DIMM / 1333 box: 94.8 GB/s; McCalpin on a 4x E5-4650 1 TB TACC node: 83-85 GB/s). Read-only with a good kernel: ~110-125 GB/s total, ~28-31 GB/s per socket. [V S5 + I]
- **Remote memory is a cliff, not a slope**: 8 threads on socket 0 reading socket 1 memory ≈ 4.4 GB/s (STREAM), 2 hops ≈ 3.8 GB/s; all 32 cores hammering one node ≈ 12-13 GB/s. [V S5] → weights must be 100% node-local; cross-socket traffic = activations only.
- **Port 0 is the integer-SIMD bottleneck**: pmaddubsw, pmaddwd, pmulhrsw, pmullw, psrlw/psllw, AND vmulps all execute only on p0. [V S8]

## 1. Socket interconnect (QPI)

| Item | Value | Mark/src |
|---|---|---|
| QPI links per E5-4650 | 2 x 8.0 GT/s | V S3,S6 |
| Raw BW per link | 16 GB/s per direction (32 GB/s bidir) | V S6 ("up to 16 GB/s direction peak bandwidth per port") |
| Payload ceiling | ~14 GB/s/dir (64 B line = 8 data flits + 1 header flit; 80-bit flits incl. CRC) | I |
| 4S topology | ring/square: each socket links to 2 neighbours; the diagonal socket is 2 hops away (1 of 3 remote nodes) | V S9,S10 |
| Links per socket pair | 1 (E5-2600 2S uses 2 links between the same pair) | V S5 (McCalpin) |
| Coherence | home-snoop based; E5-4600 adds Directory Mode + Route Through to cut QPI snoop traffic (directory only on 4S parts) | V S6 ("Home snoop based coherency", "E5-4600 ... supports Directory Mode, Route Through") + K S11 |
| Which physical pair is 2-hop | board-wiring dependent → read `numactl --hardware` distances (SLIT) and measure; don't hardcode | I |
| BIOS knob | "QPI Link Frequency Select" (Auto/6.4/7.2/8.0); keep 8.0 | V S12 |

Measured / estimated latency + BW (no 4S SNB-EP MLC matrix found online; best available):

| Path | Latency | Read BW | Source |
|---|---|---|---|
| L1 / L2 / L3 hit | 4 cyc (1.5 ns) / ~11-12 cyc (4.6 ns) / ~15 ns (~40 cyc @2.6 GHz) | — | V S13 (E5-2670), S7 |
| local DRAM | 81.5 ns on 2S E5-2670 DDR3-1600 RDIMM; target (LRDIMM +4%, 1333, directory) ≈ 85-95 ns | ~28-31 GB/s/socket read | V S13; I; Dell: LRDIMM +4% local, +12% remote [V S14] |
| 1-hop remote DRAM | 134 ns on 2S; Dell R820 4P: remote >50% worse than local | STREAM 4.4 GB/s (8 thr), ≤12-13 GB/s (32 thr) | V S13,S14,S5 |
| 2-hop remote DRAM | ≈ 175-200 ns | STREAM ~3.8 GB/s (8 thr) | I (latency), V S5 (BW) |
| remote L3, line in E state | 84.6 ns (2S) | — | V S13 |
| remote L3, line in M state | 127-141 ns (2S); 4S 2-hop + directory ≈ 200+ ns | — | V S13; I |
| same-socket other core (snoop) | 33.5 ns read; M-line handoff ≈ 40-60 ns | — | V S13; I |

Cache-line ping-pong / barriers [I, derived from the rows above]:
- 1 contended line handoff: ~50 ns in-socket, ~130-150 ns 1-hop, ~200 ns 2-hop.
- Flat atomic-counter barrier over 32-64 threads on 4 sockets ≈ 3-10 µs. Hierarchical (per-socket counter → 4 socket leaders → release flag per socket) ≈ 1-1.5 µs.
- Order of magnitude: 60 layers x 3-4 syncs/token x 5 µs ≈ 1 ms/token, which is noticeable when one token takes 50-100 ms. Keep syncs hierarchical and few.
- Adjacent-line prefetch pulls 128 B pairs → **pad/align all sync vars and per-thread counters to 128 B**, not 64 B.
- SNB-EP uncore (ring + L3) runs at **core clock** [V S10]. Deep C-states/low P-states on idle cores slow L3 and snoop responses; keep ≥1 core per socket active (spin, don't sleep) during a token [I; Intel MLC docs give the same advice for idle-latency runs].

## 2. Memory

### 2.1 Population → speed (C420 M3, E5-4650 = "1600-capable" v1 CPU)

| Config | DIMMs | Capacity | Speed | Mark |
|---|---|---|---|---|
| 32 GB 4R LRDIMM x 32 (2 DPC) | 32 | **1 TB** | **1333 @1.5 V**, 1066 @1.35 V | V S4 (Supermicro Intel SNB table: LRDIMM QR 1-2 DPC = 1333/1066 LV); Cisco C420 lists only 32 GB LRDIMM ≥ 32 GB [V S1] |
| 32 GB LRDIMM x 48 (3 DPC) | 48 | 1.5 TB | 1066 | V S1,S2 ("3DPC ... quad-rank ... 1066 even if rated higher") |
| 16 GB 2R RDIMM x 48 (3 DPC) | 48 | 768 GB | 1333 (1.5 V) | V S1 |
| 16 GB RDIMM x 32 (2 DPC) | 32 | 512 GB | 1600 (1.5 V) / 1333 (1.35 V) | V S2 table (v2 table; v1 same for RDIMM) |
| 64 GB LRDIMM x 16 (1 DPC) | 16 | 1 TB | would be best, but not on Cisco C420 M3 list (max 32 GB) | V S1 |

Note: Cisco's v2 table lists LRDIMM 2 DPC at 1600 for "1600-capable v2" CPUs; that applies to Ivy Bridge E5-4600 **v2**, not v1. [V S2]
- 4 ch x 8 B x 1333 MT/s = **42.7 GB/s/socket theoretical, 170.7 GB/s total** (1066 → 34.1 / 136.4).
- Capacity: 8 DIMMs/socket → 256 GB/node, balanced. [I, matches CONTEXT]
- Cisco BIOS "Low Voltage DDR Mode": Power_Saving_Mode can drop the speed to keep 1.35 V → **set Performance_Mode**. [V S12]

### 2.2 Bandwidth reality

| Measurement | Value | Src |
|---|---|---|
| 4x E5-4650, 32 DIMM @1333, STREAM triad 32 thr | 94.8 GB/s (copy 87.2); PCM shows 85 GB/s read + 35 GB/s write DRAM traffic | V S5 |
| 4x E5-4650 TACC largemem (1 TB), STREAM add/triad | 83-85 GB/s | V S5 (McCalpin) |
| 4x E5-4640 (DDR3-1600), local per socket | ~30 GB/s; triad 105 GB/s with 64 thr | V S5 |
| single core, read-only, E5-2680 2S | 8.3 GB/s LFB-limited without prefetch; 16-17.5 GB/s with L2 HW prefetch | V S15 |
| L1 load per core | 2x128-bit loads/clk, or 1x256-bit load/clk (a 256-bit load holds its port for 2 cycles); 1x128-bit store/clk, 256-bit store = 2 cycles → max 2x256-bit load + 1x256-bit store per 2 clk | V S7,S8 |
| L3-resident STREAM, 4 sockets | ~160 GB/s reported (in-cache) | V S5 |

Plan number: **read-only weight streaming ≈ 28-31 GB/s/socket, ≈ 115-125 GB/s total** (≈ 70% of 170.7) [I]. Single core ≈ 8-12 GB/s on this 4S box (higher latency + LRDIMM vs 2S) [I] → ~4-5 cores/socket saturate read BW, so the other cores can spend their time on dequant compute.

### 2.3 Pages / TLB / prefetch

| Item | Value | Src |
|---|---|---|
| L1 DTLB | 64x4K, **32x2M**, **4x1G** (4-way) | V S16 |
| STLB (L2 TLB) | 512x4K only; **no 2M/1G entries** (added in Haswell) | V S16 |
| 2M miss penalty | ~16 cycles (7-cpu) | V S16 |
| 1 GB pages | supported (pdpe1gb) | V S6 |
| HW prefetchers | L1: DCU streamer + IP-stride; L2: streamer + adjacent-line (128 B pairs). **L1/L2 prefetch never crosses a 4 KiB boundary**; latency x BW ≈ 4 KiB, so each new 4K page starts cold | V S15 (McCalpin), S12 |
| SW prefetch | SNB: 2 prefetches/clk (IVB had a prefetch bug, SNB didn't) | V S7 |

→ 2M pages: 32 entries = 64 MB reach, plenty for streaming. 1G pages mostly help random access into big tables (KV cache, embeddings). Weights: anonymous memory + MADV_HUGEPAGE, or hugetlbfs. Use SW prefetch ~1-2 KB ahead to cover 4K page restarts [I].

### 2.4 BIOS knobs (Cisco CIMC names, C220/C240 M3 = same SNB-EP BIOS family) [V S12]

| Knob | Set to | Why |
|---|---|---|
| NUMA (NUMAOptimize) | **Enabled** | else node interleave; E5-4600 4P node interleave is unsupported/bad anyway [V S14] |
| Select Memory RAS | **Maximum_Performance** | Mirroring = half capacity (1 TB → 512 GB) [V S1]; Lockstep pairs channels (A+B, C+D) → fewer independent channels, BW loss (~tens of %) [I] |
| Low Voltage DDR Mode | **Performance_Mode** | keep 1.5 V → 1333 instead of 1066 |
| DRAM Clock Throttling | Performance | |
| Channel / Rank Interleaving | Auto (= max 4-way / 8-way) | |
| Patrol Scrub | Disabled (optional) | background reads cost BW [V S12] |
| CPU Performance profile | Enterprise/HPC (all 4 prefetchers on); test High_Throughput only as an experiment | |
| Intel Turbo Boost | Enabled; Energy Performance = Performance; Frequency Floor Override = Enabled | |
| C-states (C6/C1E) | Disabled for benchmarking | uncore at core clock |
| QPI Link Frequency | 8.0 GT/s | |
| Hyper-Threading | Enabled (decide per kernel at runtime via affinity) | |

## 3. Core microarchitecture (Sandy Bridge) for GEMV/GEMM kernels

Ports: p0/p1/p5 ALU/vector, p2/p3 load+AGU, p4 store data. Fixed latencies by port: lat-5 ops → p0, lat-3 → p1, lat-1 → p0/1/5 [V S7].

| Instr (SNB, uops.info measured) | Lat | Thr (cyc/instr) | Port | Note |
|---|---|---|---|---|
| vmulps ymm | 5 | 1 | **p0** | no FMA |
| vaddps ymm | 3 | 1 | p1 | |
| vcvtdq2ps ymm / vcvtps2dq ymm | 3 | 1 | p1 | competes with vaddps |
| pmaddubsw xmm | 5 | 1 | **p0** | 16 u8xs8 MAC → 8 sat-int16 |
| pmaddwd xmm | 5 | 1 | **p0** | |
| pmulhrsw / pmullw xmm | 5 | 1 | **p0** | |
| psrlw / psllw xmm, imm | 1 | 1 | **p0** | nibble unpack shift is on p0! |
| pshufb xmm | 1 | 0.5 | p15 | LUT dequant (16-entry) is cheap |
| pand/por/pxor xmm | 1 | 0.33 | p015 | |
| paddw/paddd/psubb/psignb/pabsb xmm | 1 | 0.5 | p15 | |
| punpck*/packuswb/pshufd xmm | 1 | 0.5 | p15 | |
| pmovsx/zx bw (reg) | 1 | 0.5 | p15 | memory form 0.5 |
| vandps/vxorps ymm | 1 | 1 | p5 | 256-bit logic only p5 |
| vshufps/vpermilps/vunpcklps ymm | 1 | 1 | p5 | |
| vinsertf128 / vperm2f128 / vextractf128 | 2 | 1 | p5 | +1 cycle lane-crossing [V S7] |
| vbroadcastss ymm, m32 | load ≤8 | 1 | p23+p5 | 2 uops for ymm |
| vhaddps ymm | 5 | 2 | 3 uops | avoid in inner loop |
| phaddd xmm | 2 | 1.5 | 3 uops | avoid |
| vmovaps ymm load | ~6-8 | 1 | p23 | |
| vmovaps ymm store | — | 2 | p4 | |
| vmovntps m256 | — | 2 | p4 | |
(all [V S8], cross-checked with Agner tables [S17])

Other SNB facts that matter:
- **No integer AVX**: all int SIMD is 128-bit; only FP ops are 256-bit. [K]
- Peak per core: FP32 16 FLOP/clk (8 mul p0 + 8 add p1); int8 16 MAC/clk (pmaddubsw, p0 only); int16 8 MAC/clk (pmaddwd). [V S8, derived]
- **The p0 problem**: a Q4/Q8 dot product needs pmaddubsw + pmaddwd (widening) + psrlw (high nibble) + vmulps (block scale), and **all of these run on p0**. Cut p0 uops: (a) for 4-bit weights, accumulate several pmaddubsw results in int16 with paddw (p15) before one pmaddwd. A Q4 x Q8 product sums to ≤ 2x15x127 = 3810, so about 8 can be summed safely; (b) get the high nibble with pand plus an offline-repacked layout or a pshufb LUT instead of psrlw; (c) apply scales once per superblock. [I]
- No F16C: fp16→fp32 conversion is a 64K-entry LUT (256 KB = whole L2) or bit tricks. **Repack fp16 scales to fp32 / int at load time.** [I]
- VEX↔legacy-SSE transition penalty ≈ 70 cycles (saved state). Compile all with VEX (-mavx), vzeroupper at boundaries. [V S7]
- Denormals: ~140-150 cycle penalty on mul/normal→subnormal results → **set FTZ+DAZ in MXCSR on every worker thread**. [V S7]
- 4K aliasing: load after a store at distance multiple of 4 KiB → false dependence [V S7]. Offset output/activation buffers by a non-4K multiple (e.g. +64·k B).
- L1 bank conflicts: 8 banks x 16 B; two loads with the same address bits 4-6 in one cycle conflict [V S7]. Hits interleaved multi-stream loads with 4K/power-of-2 strides.
- uop cache: 1536 uops (32 sets x 8 ways x 6 uops); a 32 B code window may use ≤ 3 lines (18 uops) or it is not cached; LSD/loopback buffer 28 uops (helps tiny loops only). Keep hot loops ≤ ~1 KB and avoid long instructions (imm32+disp32 take 2 slots). [V S7]
- Store forwarding works for same-size aligned 128/256-bit stores [V S7].
- 10 L1 line-fill buffers per core, shared by the 2 HT threads [V S15].
- **AVX frequency**: SNB has no AVX frequency offset (that arrived with Haswell) [K]. Turbo bins for E5-4650 are 2/2/3/3/3/5/6/6 (x100 MHz, from 8 active cores down to 1) → **all-core ≈ 2.9 GHz**, 1-2 cores 3.3 GHz; 130 W TDP may cap sustained all-core AVX below 2.9 [V S18; I].
- HT: memory-bound streaming gains little (the 10 LFBs are shared). HT can help dequant-heavy kernels hide latency and p0/p1/p5 mix. Benchmark 8 vs 16 threads per socket. [I]

Caches: L1D 32 KB 8-way (4 cyc), L2 256 KB 8-way (~11-12 cyc), L3 20 MB/socket inclusive, 20-way, 2.5 MB slice/core, ring 32 B/clk at core clock. [V S6,S7,S10]

## 4. Roofline (DDR3-1333, all-core 2.9 GHz; base 2.7 in parentheses)

| | per socket | total (4S) |
|---|---|---|
| FP32 peak (mul+add, no FMA) | 371 GFLOPS (345.6) | 1.48 TFLOPS (1.38) |
| int8 peak, pmaddubsw only (16 MAC/clk) | 371 GMAC/s = 742 GOPS | 1.48 TMAC/s |
| int8 realistic (+pmaddwd on p0 → 8 MAC/clk) | ~186 GMAC/s | ~742 GMAC/s |
| DRAM theoretical | 42.7 GB/s | 170.7 GB/s |
| DRAM realistic read | ~30 GB/s | ~120 GB/s |
| L3 | 20 MB | 80 MB |
| Ridge FP32 (peak/realistic BW) | ~12 FLOP/B | same |
| Ridge int8 | ~12 MAC/B peak, ~6 MAC/B realistic | same |

- TG (GEMV): ~1 MAC per weight → Q4 (~0.56 B/w) needs ~1.8 MAC/B, far below the ridge → **memory-bound**. Upper bound: tok/s ≤ 120 GB/s ÷ (active weight bytes per token). Example: 12 GB of active weights/token → ≤ 10 tok/s. [I]
- But compute margin is thin: at 30 GB/s and Q4, each core must consume ~2.5 weights/cycle. A naive Q4_0 SSSE3 path costs ~5-6 p0 uops per 32 weights (~5-6 weights/cycle) → only ~2x headroom. Complex k-/i-quants can become **compute-bound on p0**. [I]
- PP (GEMM): compute-bound. Ceiling ≈ 0.7-1.5 TMAC/s total int8; FP32 path ≈ 0.7 TMAC/s (8 MAC/clk). [I]

## 5. Linux side

| Item | Guidance | Mark |
|---|---|---|
| Policy APIs | `numactl --cpunodebind=N --membind=N`, `mbind(MPOL_BIND)` per tensor/expert shard, `set_mempolicy`, `move_pages` to verify, `get_mempolicy(MPOL_F_NODE|MPOL_F_ADDR)` | K |
| First touch | default local policy = first touch → allocate + fill each shard from a thread pinned on its node (or mbind before touching) | K |
| `kernel.numa_balancing` | **0**. It unmaps pages for hinting faults and migrates them, which adds jitter and fights explicit placement | K |
| `vm.zone_reclaim_mode` | 0 (≥256 GB/node is plenty) | K |
| THP | `madvise` mode + MADV_HUGEPAGE on weight buffers; read weights into anonymous memory, don't page-cache mmap (file THP is limited/FS-dependent) | K/I |
| 1G hugetlbfs | boot `default_hugepagesz=1G hugepagesz=1G hugepages=N` or per-node `/sys/devices/system/node/nodeX/hugepages/hugepages-1048576kB/nr_hugepages` | K |
| Perf counters | core PMU (SNB: 4 GP + 3 fixed per thread, 8 GP with HT off); uncore `uncore_imc_0..3` (CAS_COUNT.RD/WR → BW), `uncore_qpi_*`, `uncore_ha`, `uncore_cbox_*` (Linux snbep uncore driver since ~3.6); Intel PCM supports "Jaketown" | K |
| Intel MLC | prints latency/BW matrix; run on the box first (idle latency, loaded latency, per-node BW matrix); note: idle latency needs ≥1 active core per socket | K, S5-era MLC note |
| Distro/kernel | Any x86-64-v2 distro OK (SNB = v2 + AVX). **RHEL 10 / CentOS Stream 10 require x86-64-v3 → won't boot on SNB**; Debian 12/13, Ubuntu 22.04/24.04, RHEL/Alma/Rocky 9 OK → kernel 5.14-6.12, glibc 2.34-2.41 | K |
| Prebuilt deps | many wheels/binaries assume AVX2 (or at least FMA) → build from source with -march=sandybridge | K |

## 6. Dev/test tooling without the target

| Tool | What it gives | Facts | Mark |
|---|---|---|---|
| Intel SDE (`sde64 -snb -- ./bin`) | functional ISA check: **aborts** with `SDE-ERROR: Executed instruction not valid for specified chip (SANDYBRIDGE)` on AVX2/FMA/F16C etc.; `-chip_check_die 0` = report and continue; `-mix` = instruction histogram (ISA-set report) | v10.13.1 (Jul 2026), Windows + Linux; host needs ≥ P4; free (Intel Simplified SW License). Runs on PCAlina natively. Slow (Pin JIT), no timing model | V S19,S20 |
| QEMU user `qemu-x86_64 -cpu SandyBridge` | TCG decoder **raises #UD (SIGILL)** if the instruction's CPUID feature is absent (`has_cpuid_feature` → `illegal_op`; VEX.L=1 integer ops gated on AVX2; FMA/F16C/AVX2 feature cases) | AVX/AVX2 in TCG since QEMU 7.2; pure software → **runs on athlonx4 too** (host lacks SSSE3/AVX); ~10-50x slow; no perf fidelity | V S21 (source), I (speed) |
| QEMU system, NUMA | `-cpu SandyBridge -smp 32,sockets=4,cores=8,threads=1 -m 64G -object memory-backend-ram,id=m0,size=16G ... -numa node,nodeid=0,cpus=0-7,memdev=m0 ... -numa dist,src=0,dst=1,val=20 ... (2-hop val=30)` → tests mbind/first-touch/affinity code paths on 4 nodes | K |
| `numa=fake=4` boot param | fake nodes on a real kernel (needs CONFIG_NUMA_EMU) | K |
| WSL2 | single NUMA node, Hyper-V hides topology; use QEMU (TCG) inside for NUMA tests | K/I |
| uiCA (`-arch SNB`) | best static throughput model for SNB basic blocks (port pressure, uop cache, LSD) | V S22 |
| llvm-mca `-mcpu=sandybridge` | quick static port/throughput model, CI-friendly | K |
| OSACA (`--arch SNB`) | static analysis, critical-path / loop-carried deps | V S22 |
| Compiler flags | `-march=sandybridge -mtune=sandybridge` (implies AVX, no AVX2/FMA/F16C/BMI/MOVBE/RDRAND); belt-and-braces `-mno-avx2 -mno-fma -mno-f16c -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe`; llama.cpp: `GGML_NATIVE=OFF GGML_AVX=ON GGML_AVX2=OFF GGML_FMA=OFF GGML_F16C=OFF` | K |
| CI "no forbidden insn" | static: `objdump -d --no-show-raw-insn` on **own** objects/binaries; reject: any `ymm` integer op (`vp*` with ymm), `vfmadd/vfmsub/vfnmadd*`, `vcvtph2ps/vcvtps2ph`, `vpbroadcast*`, `vperm[dq]/vpermps/vperm2i128/vinserti128/vextracti128`, `vpgather/vgather`, `vpmaskmov`, `vpsllv/vpsrlv/vpsrav`, `zmm`/`k[0-7]`/EVEX, BMI1/2 (`andn bextr blsi blsr bzhi pdep pext shlx shrx sarx rorx mulx`), `lzcnt`, `movbe`, `rdrand/rdseed`, `adcx/adox`, `sha*`, `vaes*/vpclmul* ymm`. Or use `elfx86exts` (lists ISA extensions per binary) / XED. Dynamic: run test suite under `sde64 -snb` + `qemu-x86_64 -cpu SandyBridge` (catches JIT/ifunc paths). Don't scan libc (ifunc AVX2 variants are fine). Caveat: `tzcnt` decodes as `bsf` on SNB (same result for nonzero input; GCC emits it for ctz on purpose); `lzcnt` silently runs as `bsr` → wrong result, must reject | K/I |

## Design rules for the engine

1. Shard every expert/tensor **by NUMA node**, bind memory with mbind/first-touch on that node, and compute it only with that node's cores. Weight bytes must never cross QPI.
2. Treat the 4 sockets as 4 cooperating engines. Exchange only activations/partials; budget ≤ a few MB/token across QPI and treat the 2-hop pair as more expensive.
3. Expert placement: balance **bytes streamed per token** per node (expected routed load x expert size), not expert count. Replicate hot shared experts / attention / embeddings on every node (1 TB allows it).
4. TG design target = memory BW: ~30 GB/s/socket, ~120 GB/s total. Every kernel must reach ≥ 85% of the node's measured read BW (MLC/own STREAM-read) on 8 cores.
5. Budget kernels by **p0 uops per weight**: pmaddubsw, pmaddwd, pmulhrsw, psrlw and vmulps all share p0. Prefer p15 ops (pshufb LUT, pand, paddw, punpck), and int16-accumulate several pmaddubsw results before widening.
6. Use 128-bit int SIMD for dot products plus 256-bit FP only for scale/accumulate. Avoid hadd in inner loops; reduce once at the end.
7. Repack weights at load time into an engine-native, cache-line-aligned layout: interleave rows for multi-row GEMV, fp32/int scales (no fp16 → no F16C need), nibbles pre-arranged to avoid shifts.
8. Weights in 2M THP (madvise) or 1G hugetlbfs, anonymous memory; SW prefetch ~1-2 KB ahead to cover 4K prefetch-boundary restarts.
9. Threads pinned 1 per core (HT optional per kernel, decided by benchmark); FTZ+DAZ set per thread; VEX-only code + vzeroupper.
10. Sync: hierarchical barrier (per-socket then cross-socket), spin-wait (no futex sleep in the token loop), sync variables padded to 128 B; minimize syncs per layer (fuse ops).
11. Keep cores out of deep C-states during generation (uncore = core clock); BIOS Performance settings; `numa_balancing=0`.
12. PP is compute-bound: tile GEMM for 256 KB L2 / 2.5 MB L3-slice; FP32 path tops at 8 MAC/clk/core and int8 at 16, so prefer int8 (pmaddubsw) activations for PP.
13. Offset buffers to dodge 4K aliasing and L1 bank conflicts in multi-stream kernels (stagger stream base addresses by 64·k B, not powers of two).
14. Every binary passes: static forbidden-ISA scan + full tests under `sde64 -snb` and `qemu-x86_64 -cpu SandyBridge`; kernels pre-scored with uiCA `-arch SNB` / llvm-mca before any target run.
15. First thing on the real box: `dmidecode -t 17`, `numactl -H`, MLC latency/BW matrix, own read-BW test per node and per hop count. Then refresh this doc's [I] numbers.

## Numbers the plan should use

| Quantity | Value | Basis |
|---|---|---|
| DRAM speed | DDR3-1333 (assume; 1066 if BIOS power-saving) | V S1,S4 |
| Theoretical BW | 42.7 GB/s/socket · 170.7 GB/s total | calc |
| Realistic read BW (good kernel) | **30 GB/s/socket · 120 GB/s total** | V S5 + I |
| STREAM triad measured (4x E5-4650, 1333) | 83-95 GB/s total | V S5 |
| Remote BW (8 thr, 1 hop / 2 hop) | ~4.4 / ~3.8 GB/s (STREAM) | V S5 |
| Single-core read BW | ~8-12 GB/s (~4-5 cores saturate a socket) | V S15 + I |
| Latency local / 1-hop / 2-hop | ~90 / ~140 / ~190 ns | V S13 (2S) + I |
| Line handoff in-socket / 1-hop / 2-hop | ~50 / ~140 / ~200 ns | I from S13 |
| Hierarchical barrier (32-64 thr) | ~1-1.5 µs | I |
| Clock | 2.9 GHz all-core turbo (2.7 base) | V S18 |
| FP32 peak | 371 GFLOPS/socket · 1.48 TFLOPS total | calc |
| int8 MAC peak / realistic | 371 / ~186 GMAC/s/socket · 1.48 / ~0.74 TMAC/s total | calc |
| L2 / L3 | 256 KB/core · 20 MB/socket | V S6 |
| DTLB large pages | 32x2M (64 MB reach), 4x1G | V S16 |
| QPI | 16 GB/s/dir/link raw, 1 link per socket pair | V S6,S5 |

## Sources
- S1 Cisco UCS C420 M3 spec sheet: https://www.cisco.com/c/dam/en/us/products/collateral/servers-unified-computing/ucs-c-series-rack-servers/c420m3-specsheet-v16.pdf
- S2 Cisco UCS B420 M3 spec sheet (E5-4600 v1/v2 DIMM speed rules): https://www.cisco.com/c/dam/en/us/products/collateral/servers-unified-computing/ucs-b-series-blade-servers/b420m3_specsheet.pdf
- S3 Intel ARK E5-4650: https://ark.intel.com/content/www/us/en/ark/products/64622/intel-xeon-processor-e5-4650-20m-cache-2-70-ghz-8-00-gt-s-intel-qpi.html
- S4 Supermicro X9 (Intel SNB/IVB) memory config guide, Table 3 quad-rank LRDIMM (Sandy Bridge): http://theor.jinr.ru/guide/theor2/X9_DP_memory_config.pdf
- S5 Intel forum "Memory bandwidth on Sandy Bridge E5 4640" (McCalpin + 4x E5-4650 STREAM): https://community.intel.com/t5/Software-Tuning-Performance/Memory-bandwidth-on-Sandy-Bridge-E5-4640/td-p/985557 (read via web.archive.org)
- S6 Intel Xeon E5-1600/2600/4600 Datasheet Vol 1 (326508): https://www.intel.com/content/dam/www/public/us/en/documents/datasheets/xeon-e5-1600-2600-vol-1-datasheet.pdf
- S7 Agner Fog, microarchitecture.pdf ch. 9 (Sandy Bridge): https://www.agner.org/optimize/microarchitecture.pdf
- S8 uops.info per-instruction pages (SNB measurements), e.g. https://uops.info/html-instr/PMADDUBSW_XMM_XMM.html
- S9 The Register / The Next Platform coverage of the E5-4600 launch (4S ring, diagonal socket 2 hops), found via web search, May 2012; exact URL not kept
- S10 RealWorldTech, Sandy Bridge-EP launch: https://www.realworldtech.com/sandy-bridge-ep/ and https://www.realworldtech.com/sandy-bridge-servers/3/
- S11 RWT forum / web-search summaries: the snoop directory exists only on 4S SNB-EP variants (not re-fetched → treat as [K])
- S12 Cisco CIMC 2.0 CLI guide, BIOS parameters by server model: https://www.cisco.com/c/en/us/td/docs/unified_computing/ucs/c/sw/cli/config/guide/2-0/b_Cisco_UCS_C-Series_CLI_Configuration_Guide_201/b_Cisco_UCS_C-Series_CLI_Configuration_Guide_201_appendix_010000.html (via web.archive.org)
- S13 Molka et al., Main memory and cache performance of Intel Sandy Bridge and AMD Bulldozer (MSPC 2014): https://tu-dresden.de/zih/forschung/ressourcen/dateien/abgeschlossene-projekte/benchit/2014_MSPC_authors_version.pdf
- S14 Dell 12G BIOS tuning / NUMA whitepapers (R820 4P: node interleave unsupported, remote latency >50% higher, remote BW ~50% lower, LRDIMM +4%/+12% latency); numbers taken from a web-search summary: https://downloads.dell.com/solutions/general-solution-resources/White%20Papers/12g_bios_tuning_for_performance_power.pdf
- S15 Intel forum "Single Threaded Memory Bandwidth on Sandy Bridge" (McCalpin): https://community.intel.com/t5/Software-Tuning-Performance/Single-Threaded-Memory-Bandwidth-on-Sandy-Bridge/td-p/959584 (via web.archive.org)
- S16 7-cpu Sandy Bridge: https://www.7-cpu.com/cpu/SandyBridge.html
- S17 Agner Fog instruction tables: https://www.agner.org/optimize/instruction_tables.pdf
- S18 Wikipedia, List of Intel Xeon (Sandy Bridge-based) turbo bins: https://en.wikipedia.org/wiki/List_of_Intel_Xeon_processors_(Sandy_Bridge-based)
- S19 Intel SDE: https://www.intel.com/content/www/us/en/developer/articles/tool/software-development-emulator.html
- S20 libxsmm issue #1126 (`sde64 -snb` chip-check error, 2026): https://github.com/libxsmm/libxsmm/issues/1126
- S21 QEMU x86 TCG decoder source: https://gitlab.com/qemu-project/qemu/-/raw/master/target/i386/tcg/decode-new.c.inc
- S22 uiCA paper (SNB..RKL): https://arxiv.org/abs/2107.14210 ; OSACA: https://github.com/RRZE-HPC/OSACA
