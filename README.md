# legacy-avx-llama

CPU-only inference engine for **large MoE LLMs on legacy multi-socket AVX servers**, based on
llama.cpp, using ik_llama.cpp's CPU optimizations as a reference.

> **Status:** setup. Code = mainline llama.cpp snapshot (see [UPSTREAM.md](UPSTREAM.md)), GPU backends removed.
> Research: [docs/research/](docs/research/) · decisions: [docs/DECISIONS.md](docs/DECISIONS.md) · plan: [docs/PLAN.md](docs/PLAN.md).

## Target

| | |
|---|---|
| Server | Cisco UCS C420 M3 (2012) |
| CPUs | 4 × Intel Xeon E5-4650 (Sandy Bridge-EP), 32 cores / 64 threads, 2.7 GHz (3.3 turbo, ~2.9 all-core) |
| ISA | AVX (256-bit float), SSE4.2, SSSE3. **No** AVX2, FMA, F16C or AVX-512 |
| Memory | 1 TB DDR3 ECC, 16 channels, 4 NUMA nodes × 256 GB, DDR3-1333 → 170.6 GB/s theoretical, ~120 GB/s realistic |
| OS | Linux, CPU only |

Priority models: DeepSeek V4.1 Flash and GLM-5.3.

## Goals

- Fast token generation and prompt processing on the target.
- Design around the quad-socket NUMA topology, the inter-socket links and memory bandwidth.
- Kernels built for AVX1 with 128-bit integer SIMD, not AVX2 code with fallbacks.
- Preserve model quality as much as possible.

## Development constraint

The target server is not available. Code is built and tested on modern machines using
instruction-set restricted emulation (Intel SDE `-snb`), static throughput models (uiCA,
llvm-mca) and theoretical analysis. Speed measured on modern hardware is **not** representative
of the target.

## Build (target-equivalent ISA)

```bash
cmake -B build -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
      -DGGML_OPENMP=OFF \
      -DCMAKE_C_FLAGS=-march=sandybridge -DCMAKE_CXX_FLAGS=-march=sandybridge
cmake --build build -j 4
```

`GGML_OPENMP=OFF` is required: with OpenMP, `ggml_barrier` is `#pragma omp barrier` and the engine's own
threadpool (NUMA-aware hierarchical barrier, per-node thread pinning, `--numa replicate`) never runs.

On the target, follow the [owner's first-run guide](docs/OWNER-RUN.md) to build, test, tune,
and serve a model with the field kit.

## Gate (is this tree mergeable from the ISA side?)

```bash
bash scripts/gate.sh                 # full: build + scan + tests under the ISA oracle
bash scripts/gate.sh --quick         # kernel lanes: scan + test-quantize-fns only
bash scripts/gate.sh --skip-build    # reuse <build-dir>/bin
bash scripts/gate-linux-remote.sh   # Git Bash on PCAlina: run the GCC gate on the Athlon
powershell -ExecutionPolicy Bypass -File scripts/gate.ps1   # same, from PowerShell
```

The remote wrapper sends the committed tree at `HEAD` (or an optional commit argument) to
`~/lavx-scratch/gate/`. It builds every gate target with GCC at nice 19 and up to two jobs,
scans the ELF images, and runs a bounded Sandy Bridge QEMU subset. The report lists each
omitted test. The wrapper keeps logs in `tmp/gate-linux-remote.*/` and removes the remote tree.

It runs four stages and prints one table (also written to `tmp/gate/<timestamp>/summary.md`,
with one log per step):

1. **build** — SNB flags. Windows: `scripts/snb-build.sh` (MSVC, build-slot lock); the top-level
   `CMakeLists.txt` puts `/arch:AVX` on every target, so no TU is compiled for the x64 default
   `/arch:SSE2` (which lets the compiler auto-vectorize with dispatched AVX2).
   Linux: `cmake -march=sandybridge` with `GGML_AVX2=FMA=F16C=BMI2=AVX512=OPENMP=OFF`, `-j2`, `nice`.
2. **scan-objects** (Windows, `--scan-objects` to force elsewhere) — every project `.obj` under
   the build dir (ggml, ggml-base, ggml-cpu, llama, common, tools, tests) is disassembled on its
   own: forbidden mnemonics, 256-bit integer (AVX2) forms, AVX-512 masks, attributed to the
   object and the function symbol. **A hit here is our own code and fails the gate.** Reviewed
   exceptions (runtime-guarded compiler/STL/library blocks) live in
   `docs/toolchain/scan-allow.txt` as `object:function:mnemonic # reason`; hits covered there are
   counted and reported but do not fail. This is what makes merge-gate item 2 enforceable on
   MSVC, where the linked DLL/EXE always carries AVX2 from the CRT/STL.
3. **scan** — `docs/toolchain/snb_scan.py` over every `bin/*.exe`, `bin/*.dll` (Windows) or
   executable/`.so` (Linux), same rules, reported per binary. On Linux hits fail the gate. On
   Windows hits that only appear here (and not in any project object) come from `msvcprt.lib` /
   the C runtime and are WARN; `--strict-scan` fails on them anyway.
4. **tests** — each test binary under the ISA oracle (Intel SDE `-snb` on Windows,
   `qemu-x86_64 -cpu SandyBridge` on Linux), with a timeout per test; exit codes decide,
   not log text. `test-backend-ops` runs as `scripts/tbo.sh --sde-subset` on Windows (CPU vs the
   CPU `use_ref` reference path; plain `test-backend-ops` without `-b CPU` skips the CPU backend
   and would "pass" without testing anything).
   Tools get a `--version` smoke test.

Exit 0 only when build, both scan stages and every test pass. The scanner alone:
`python docs/toolchain/snb_scan.py --self-test` (denylist + allow-list regression cases),
`python docs/toolchain/snb_scan.py --objs .dev/build-snb` (project objects) and
`python docs/toolchain/snb_scan.py bin/*.exe` (linked binaries).

Runtime: ~20 min on PCAlina with a warm build dir (object scan ~50 s for ~230 objects, binary
scan ~15 s, SDE `test-backend-ops` subset ~5 min, `graph-ref-check` ~6 min,
`linux-syntax-check` ~1.5 min; a cold build adds several minutes). ~13 min on the Athlon
(2 min build, the qemu run of `test-quantize-fns` is ~10 min there).

## License

Private repository. Code derived from llama.cpp and ik_llama.cpp keeps their MIT licenses.
