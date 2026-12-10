# SNB (Sandy Bridge) test toolchain — verification on this host

Date: 2026-12-10. Host: AMD Athlon II X4 640 (K10), Void Linux, glibc, 4 cores, ~7.7 GiB RAM.
Target under test: Intel Xeon E5-4650 (Sandy Bridge-EP): AVX (256-bit FP only),
SSE4.2/SSSE3, **no** AVX2, FMA, F16C, AVX-512, BMI.
Everything below was executed here; exit codes and messages are copied from the runs.
This host itself has only SSE3/SSE4a, so *any* AVX binary dies natively with SIGILL (132):
that is what makes an emulator mandatory for this project.

Working dir: `/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain/`

## 1. Tool summary

| tool | works on this host? | version | what it catches / predicts | command |
|---|---|---|---|---|
| Intel SDE | **no** (Pin runtime SIGILL) | 10.13.1 external (2026-07-28) | ISA emulation + chip-check for the selected CPU | `bin/sde-external-10.13.1-2026-07-28-lin/sde64 -snb -- PROG` |
| QEMU user | **yes** | 11.1.3 | real ISA enforcement: unsupported insn → `#UD` → SIGILL 132 | `qemu-x86_64 -cpu SandyBridge PROG` |
| QEMU system | yes (version checked only) | 11.1.3 | full-system machine, 4-NUMA-node model later | `qemu-system-x86_64 --version` |
| llvm-mca | **yes** | 21.1.8 | SNB scheduling model: port pressure, uops, cycle estimate | `llvm-mca -mcpu=sandybridge loop.s` |
| OSACA | **yes** | 0.7.1 (pip in `.venv`) | port pressure, critical path, loop-carried deps | `.venv/bin/osaca --arch SNB --ignore-unknown loop.s` |
| uiCA | **yes** (after building XED) | commit 6ebeeab (2024-01-14), XED 13.0.0 | cycle-level SNB simulation of a basic block | `.venv/bin/python src/uiCA/uiCA.py loop.o -arch SNB` |
| uops.info data | yes (downloaded) | instructions.xml, 142,716,664 B, sha256 `e5e702caaf04c4fc…` | measured SNB latency / reciprocal TP / ports | `python3 snb_table.py dl/instructions.xml snb-instructions.csv` |
| `snb_scan.py` (written here) | yes | — | static denylist scan of a binary for non-SNB mnemonics | `python3 snb_scan.py BIN` |

Compiler used for the test programs: gcc 14.2.1, and clang 21.1.8 as a second front end.

## 2. Intel SDE — does not run here

Downloaded the current Linux kit from Intel's download page (article 684897), mirror
`https://downloadmirror.intel.com/924984/sde-external-10.13.1-2026-07-28-lin.tar.xz`
(38,529,716 B). SHA256 `94e97d623fec54385686e1e7ba65ebc9941748c05ee451423948334892bf2b50`,
which matches the SHA256 printed on Intel's page.

`--version` works (the launcher is a normal ELF), but **any actual emulation run dies**:

```
$ bin/sde-external-10.13.1-2026-07-28-lin/sde64 -snb -- ./bin/t_avx
Illegal instruction        (exit 132)      # no output from the program
$ bin/sde-external-10.13.1-2026-07-28-lin/sde64 -snb -- /bin/true
Illegal instruction        (exit 132)
```

Diagnosis (kernel trap + disassembly of the Pin runtime):

```
$ sudo dmesg | grep 'invalid opcode' | tail -1
traps: pin[21109] trap invalid opcode ip:4b529f sp:... error:0 in pin[b529f,401000+e0000]

$ objdump -d --start-address=0x4b529d --stop-address=0x4b52a6 pin
  4b529d: 31 ff                 xor    %edi,%edi
  4b529f: 66 49 0f 3a 22 cc 01  pinsrq $0x1,%r12,%xmm1     # SSE4.1
```

So SDE 10.13.1's Pin runtime itself requires **SSE4.1**, which this K10 host lacks.
`pin` is exec'd by `sde64`, hence every run (even `/bin/true`) dies before the emulated
program starts. Booting SDE inside `qemu-x86_64 -cpu SandyBridge|Haswell|Skylake-Client`
also SIGILLs — Pin needs real host support (SSE4.1+, ptrace-based injection), nested
emulation does not rescue it. Intel only offers 10.13.1 on its page, so an older
SSE2-only Pin/SDE could not be obtained here (no web search available in this session).

**Consequence: no SDE results exist. The (a)–(d) checks were run under QEMU instead**
(section 3), plus natively on the K10 host as a negative control.

## 3. QEMU user mode — works as the ISA oracle

`qemu-x86_64 version 11.1.3`. Test programs in `src/`, binaries in `bin/`:

| program | instruction exercised | native (K10) | `qemu-x86_64 -cpu SandyBridge` | other CPU models |
|---|---|---|---|---|
| `t_avx` | `_mm256_add_ps` / `_mm256_mul_ps` | exit 132 SIGILL | **exit 0**, `avx result = 43680.000000` | IvyBridge 0, Haswell 0 |
| `t_avx2` | `_mm256_mullo_epi32`/`_mm256_add_epi32` | exit 132 | **exit 132**, `qemu: uncaught target signal 4 (Illegal instruction) - core dumped` | IvyBridge 132, Haswell 0 (needs `-cpu`; default = `max` runs it) |
| `t_fma` | `_mm256_fmadd_ps` | exit 132 | **exit 132**, same message | Haswell 0 (`fma result = 4730.517578`) |
| `t_f16c` | `_mm256_cvtph_ps` | exit 132 | **exit 132**, same message | **IvyBridge 0** (`f16c result = 360442.500000`) |
| `t_sse2_timing` | SSE2 control | exit 0 | exit 0, same result | — |

Key facts:

* QEMU user mode raises a real `#UD` for instructions outside the selected CPU model:
  AVX2, FMA and F16C all become SIGILL under `-cpu SandyBridge`. F16C is correctly
  accepted under `-cpu IvyBridge`, and AVX2 still rejected there — the model is precise
  at exactly the Ivy Bridge boundary we care about (F16C yes, AVX2 no).
* Without `-cpu` the default model is `max`, so AVX2/FMA run: **`-cpu SandyBridge` is
  mandatory**, otherwise the oracle silently passes everything.
* No `-L`/sysroot needed; the guest loader uses the host glibc.
* QEMU also prints its own diagnostic on stderr and reports a core dump; scripts must
  check the exit code (132), not stderr text.

Slowdown on a small loop (`t_sse2_timing`, 2,000,000 elements, `_mm_mul_ps`+`_mm_add_ps`),
load average ≈ 11 during the run:

| run | time |
|---|---|
| native (3×) | 2.5 ms / 4.9 ms / 11.9 ms |
| QEMU `-cpu SandyBridge` (3×) | 36.8 ms / 75.2 ms / 58.8 ms |

≈ **6–15× slower**, and highly load-dependent (an earlier, quieter sample was 7.7 ms →
43.0 ms ≈ 5.6×). Timing under QEMU is for functional runs only, never for performance
claims: TCG has no cycle model.

`qemu-system-x86_64` exists, version 11.1.3 (only the version was recorded; no
full-system/4-NUMA-node boot was attempted).

## 4. Static throughput models

Loops (`src/`): `loop_fp*` = `vmulps %ymm` + `vaddps %ymm`; `loop_int` =
`pmaddubsw %xmm` + `pmaddwd %xmm`; `loop_fp4` = the same FP pair in 4 independent
chains. All are `dec %ecx; jne` loops. `*_nr` variants have the trailing `ret` removed
(see caveat below).

| loop | llvm-mca 21.1.8 `-mcpu=sandybridge` | | OSACA 0.7.1 `--arch SNB` | | uiCA (SNB) |
|---|---|---|---|---|---|
| | Total cycles / iter (100 iters) | Block RThroughput | port pressure | CP / LCD | TP (cyc/iter) |
| `loop_fp_nr` | 1.57 | 1.00 | p0 1.00, p1 1.00, p5 1.00 | 8.0 / 1.0 | **1.00** |
| `loop_fp4_nr` | 4.10 | 4.00 | p0 4.00, p1 4.00, p5 1.00 | 8.0 / 1.0 | **4.00** |
| `loop_int_nr` | 10.03 | 2.00 | p0 2.00, p1 0.50, p5 0.50 | 10.0 / 10.0 | **10.00** |

Reading: SNB does 256-bit FP mul on p0 and add on p1, one per cycle each, so the
single-chain loop is resource-bound at 1 cyc/iter; with 4 chains it is bound at
4 cyc/iter (4 muls on p0). `pmaddubsw` and `pmaddwd` both go to p0 and have latency 5,
so the serial `xmm0` chain costs 10 cycles/iter. uiCA matches all three numbers exactly;
OSACA matches the port bound and the 10-cycle dependency chain; the uops.info rows in
section 5 are the underlying measured facts.

Caveats found by testing, all worth knowing before trusting a number:

* **uiCA without `-TPonly` framing**: including the trailing `ret` in the analyzed
  block inflates the FP loop from 1.00 to **7.00** cyc/iter (uiCA gives `ret` 20
  execution cycles on SNB). Give uiCA only the loop body (bare `dec/jne`, or IACA
  markers / `-lines` in OSACA).
* **llvm-mca does not gate the ISA.** `llvm-mca -mcpu=sandybridge` happily analyzes
  `vpmulld %ymm`, `vfmadd213ps`, `vcvtph2ps` and `andn` (exit 0) — it only applies the
  scheduling model. It cannot be used as a correctness oracle.
* **llvm-mca "Total Cycles" ≠ throughput**: it models the block with per-iteration
  renaming, so `loop_fp_nr` shows 1.57 cyc/iter while its `Block RThroughput` is 1.0.
  The extra 0.57 is the loop tail: llvm-mca puts `jne` on p5 (1.00) and splits `dec`
  as 0.48 p0 / 0.04 p1 / 0.48 p5, for p5 pressure 1.48 and total 1.57. Use
  `Block RThroughput` for resource bounds and add the dependency chain yourself.
* **OSACA 0.7.1** has no SNB data for `jne`/`ret` (it prints "performance data for 2
  instructions is missing"); `--ignore-unknown` is required to get the final table.
  Its LCD report correctly finds the 10-cycle `pmaddubsw → pmaddwd` chain and the
  1-cycle `dec` chain.
* **OSACA's SNB data is coarser than uiCA's**: it assigns `vmulps %ymm` 1.00 of p0
  pressure (matching uops.info's 1 uop / TP 1.0 for SNB reg-reg ops) and reports no
  front-end, macro-fusion or store-buffer effects at all. uiCA is the only tool here
  that simulates the actual SNB pipeline cycle by cycle; OSACA is a fast port-pressure
  + dependency calculator.

Build notes: uiCA required XED built from source (`XED-to-XML`, submodule commit
c71679e, `mfile.py --opt=2 --no-encoder pymodule`) and a Python C header set. The
system Python 3.14 has no `/usr/include/python3.14`, so the CPython 3.14.10 headers
were generated locally (`dl/Python-3.14.10`, `./configure` only) and passed via
`CPATH`. `setuptools` was installed into the venv. Build was run with
`nice -n 19`/`ionice -c3`; XED build took ~3 min on this loaded host. XED's
`convertXML.py` (uiCA setup, full `ET.parse`) used 19 s and 878 MB RSS.

## 5. uops.info SNB table

`dl/instructions.xml` (143 MB) downloaded from `https://uops.info/instructions.xml`.
`snb_table.py` streams it with `ElementTree.iterparse` + `elem.clear()`, keeps only
`<architecture name="SNB">` rows for the requested mnemonics, and writes
`snb-instructions.csv` (228 forms, **60/60 requested mnemonics covered**; 8.7 s and
14.7 MB RSS peak thanks to streaming; re-running reproduces the CSV byte-identically).

CSV columns: `asm, iform, form, extension, uops, ports, tp_loop, tp_unrolled, tp_ports,
lat_reg, lat_mem, mem_operand, source`. Memory forms are included because uops.info
lists each `iform` separately; `lat_mem` is `cycles_mem`/`cycles_addr` when measured.

Spot checks used for the loops:

| form | uops | ports | TP_loop | lat_reg |
|---|---|---|---|---|
| `VMULPS (YMM, YMM, YMM)` | 1 | `1*p0` | 1.0 | 5 |
| `VADDPS (YMM, YMM, YMM)` | 1 | `1*p1` | 1.0 | 3 |
| `VMULPS (YMM, YMM, M256)` | 2 | `1*p0+1*p23` | 1.02 | 5 (lat_mem 13) |
| `VMOVAPS (YMM, M256)` load | 1 | `1*p23` | 1.0 | lat_mem 8 |
| `VMOVAPS (M256, YMM)` store | 2 | `1*p23+1*p4` | 2.0 | — |
| `PMADDUBSW (XMM, XMM)` | 1 | `1*p0` | 1.0 | 5 |
| `PMADDWD (XMM, XMM)` | 1 | `1*p0` | 1.0 | 5 |
| `VDIVPS (YMM, YMM, YMM)` | 3 | — | 20.0 | — |

These numbers are the ones to calibrate an engine's own cost model against. uiCA's
model is generated from this same uops.info data; OSACA keeps its own independent SNB
database, and the two agree on every loop tested here.

## 6. Recommendation

**(1) Correctness oracle — QEMU user mode, `-cpu SandyBridge`.**
It is the only tool tested here that actually faults on non-SNB instructions with a
precise model (AVX2/FMA/F16C → SIGILL 132; AVX → runs; IvyBridge boundary verified).
Use it in CI on every produced binary, always with an explicit exit-code check.
Add `snb_scan.py` as a fast static pre-gate: it flags FMA/F16C/AVX2-256-bit
integer/BMI/AVX-512 mnemonics from `objdump -d` without running anything
(it caught 6/4/1 hits in `t_avx2`/`t_fma`/`t_f16c` and none in `t_avx`/`t_sse2_timing`),
but it is heuristic — QEMU remains the authority. Do not rely on llvm-mca for ISA
checks; it accepts AVX2/FMA under `-mcpu=sandybridge`.

**(2) Performance proxy — uiCA `-arch SNB` first, OSACA second, llvm-mca for spot checks.**
uiCA is the only cycle-level SNB pipeline simulator available here and its numbers
(1.00 / 4.00 / 10.00) match uops.info and hand analysis; feed it a bare loop body
without trailing `ret`. OSACA gives the same throughput picture plus an explicit
loop-carried-dependency report in ~2 s and is the better fast iteration tool, but it
lacks branch data and has no front-end model. llvm-mca is useful for a quick
port-pressure/uop sanity check (`Block RThroughput`), but its `Total Cycles` mixes
front-end/dependency effects and it is not ISA-aware. All three assume L1 cache hits —
memory-bound behaviour still has to come from measurement or from the uops.info
lat/TP table.

**SDE is not usable on this host** and cannot be fixed without an SSE4.1+ machine (or a
much older SDE/Pin build that Intel no longer distributes). Do not design the test plan
around it.

**Engineering implication for the engine** that fell out of this work: SNB has AVX for
256-bit *float* only; every 256-bit integer op (`vpaddd %ymm`, `vpmulld`, `vpbroadcastd
%ymm`) is AVX2 and must fault. Quantized/integer kernels must stay on 128-bit
SSE2/SSSE3/SSE4.1, while FP kernels can use 256-bit AVX — mixed 256-bit FP + 128-bit
integer is the correct SNB shape and is exactly what `-cpu SandyBridge` enforces.

## 7. Reproduction

```bash
TC=/home/opsec/Projects/temp-project/runs/2026-12-10_2109_agent-swarm-project-ideas/toolchain
cd "$TC"

# build the ISA probes (any C compiler works; gcc shown)
gcc -O2 -mavx        -o bin/t_avx   src/t_avx.c
gcc -O2 -mavx2       -o bin/t_avx2  src/t_avx2.c
gcc -O2 -mavx2 -mfma -o bin/t_fma   src/t_fma.c
gcc -O2 -mavx -mf16c -o bin/t_f16c  src/t_f16c.c

# correctness oracle
for p in t_avx t_avx2 t_fma t_f16c; do qemu-x86_64 -cpu SandyBridge ./bin/$p; echo "$p -> $?"; done
python3 snb_scan.py bin/t_avx bin/t_avx2 bin/t_fma bin/t_f16c

# performance proxies on the same loop body
llvm-mca -mcpu=sandybridge -iterations=100 src/loop_fp_nr.s
.venv/bin/osaca --arch SNB --ignore-unknown src/loop_fp_nr.s
as src/loop_fp_nr.s -o tmp/loop_fp_nr.o
.venv/bin/python src/uiCA/uiCA.py tmp/loop_fp_nr.o -arch SNB -TPonly

# instruction data
python3 snb_table.py dl/instructions.xml snb-instructions.csv
```

Not verified here: SDE under a capable host, QEMU full-system/4-NUMA boot, and any
comparison against real SNB silicon (no such hardware available). llvm-mca/OSACA/uiCA
accuracy is therefore only cross-checked against each other and against uops.info,
not against a physical Xeon E5-4650.
