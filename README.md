<div align="center">

# 🦙 legacy-avx-llama

### llama.cpp, rebuilt for 2012-era quad-socket Xeon servers with a terabyte of DDR3

![CPU](https://img.shields.io/badge/CPU-4%C3%97%20Xeon%20E5--4650-0071C5)
![ISA](https://img.shields.io/badge/ISA-AVX1%20only-555555)
![RAM](https://img.shields.io/badge/RAM-1%20TB%20DDR3-2E7D32)
![NUMA](https://img.shields.io/badge/NUMA-4%20nodes-6A1B9A)
![GPU](https://img.shields.io/badge/GPU-not%20needed-lightgrey)
![Real hardware](https://img.shields.io/badge/real%20hardware-not%20tested%20yet-orange)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

> [!IMPORTANT]
> Everything here was built and tested **in emulation**. It has never run on the real server.
> If you own a Sandy Bridge-EP box, [one read-only command](#-try-it) already helps a lot.

## 🤔 Why

A used 4-socket server with 1 TB of DDR3 can hold frontier MoE models like **DeepSeek V4.1 Flash**
and **GLM-5.3** entirely in RAM. But today's inference code is written for newer CPUs: it assumes
AVX2 and FMA (ik_llama.cpp doesn't even build on these CPUs), and it doesn't care which socket a
weight lives on, although every read from another socket's RAM is much slower than a local one.

This fork is written for exactly one machine class:

| | |
|---|---|
| 🖥️ **Server** | Cisco UCS C420 M3 (2012) or any similar 4-socket Sandy Bridge-EP box |
| 🧠 **CPUs** | 4 × Xeon E5-4650: 32 cores / 64 threads, AVX1 (**no** AVX2, FMA, F16C, AVX-512) |
| 💾 **Memory** | 1 TB DDR3-1333 ECC, 16 channels, 4 NUMA nodes × 256 GB (~120 GB/s in practice) |
| 🐧 **OS** | Linux, CPU only |

## 🧩 What's inside

| | |
|---|---|
| 🧮 **AVX1 kernels** | Hand-scheduled for Sandy Bridge (128-bit integer, 256-bit float, no FMA) for MXFP4, Q8_0, Q4_K, Q6_K, Q4_0, IQ4_NL and IQ4_XS, for both token generation and prompt processing |
| 🗺️ **NUMA placement** | `--numa replicate`: dense weights copied to every socket, routed experts split by rows, KV cache per socket. Almost every read stays local |
| 🔁 **Hierarchical sync** | Threads synchronize inside their socket first, then across sockets |
| 🎯 **Sparse attention** | DeepSeek/GLM sparse (DSA) attention with a fused indexer, and Q8 KV flash attention for decode and prefill |
| ⚡ **Speculative decoding** | DSpark drafts (DeepSeek) and MTP drafts (GLM); the output is bit-identical to normal decoding |
| 🧰 **Field kit** | One script: probe → build → instruction scan → tests → tune → benchmark → server config → report |

```mermaid
flowchart LR
    subgraph A["Typical: weights spread over all sockets"]
        direction TB
        C0["CPU 0"] --> M0[("RAM 0")]
        C0 -.->|QPI| M1[("RAM 1")]
        C0 -.->|QPI| M2[("RAM 2")]
        C0 -.->|QPI| M3[("RAM 3")]
    end
    subgraph B["legacy-avx-llama --numa replicate"]
        direction TB
        D0["CPU 0"] --> N0[("RAM 0")]
        D1["CPU 1"] --> N1[("RAM 1")]
        D2["CPU 2"] --> N2[("RAM 2")]
        D3["CPU 3"] --> N3[("RAM 3")]
    end
    A ~~~ B
```

## ✅ Status

| | Status | How we know |
|---|:---:|---|
| Runs on Sandy Bridge instructions | ✅ | 620+ kernel tests under Intel SDE `-snb` emulation on every merge |
| No AVX2/FMA in any binary | ✅ | Every binary is scanned instruction by instruction |
| Same results as the reference | ✅ | Model graphs checked node by node against the publishers' code; speculative decoding bit-exact |
| NUMA logic | ✅ | Tested with 2 and 4 emulated NUMA nodes |
| Real-world speed | ❓ | **Not measured yet.** Modelled estimates only: see [the theoretical speed note](AGENTS.md#theoretical-speed-modelled-not-measured) |
| Full-size models | ❓ | Only tiny test versions have run so far |

## 🚀 Try it

```bash
git clone https://github.com/levi-cm/legacy-avx-llama
cd legacy-avx-llama

# 1 minute, read-only: CPU, NUMA and full RAM layout as one JSON file (--redact = no serials/host name)
sudo bash kit/sysinfo.sh --redact

# build, instruction scan, tests, benchmark -> report/REPORT.md (30-60 min)
bash kit/run.sh --yes
bash kit/run.sh --yes --model /path/to/model.gguf    # include a real model in the benchmark
```

The step-by-step guide is [docs/OWNER-RUN.md](docs/OWNER-RUN.md). Please open an issue with
`report/REPORT.md` and the `sysinfo-*.json` file. Both are redacted by default.

**Models:** DeepSeek V4.1 Flash and GLM-5.3 are the priorities. GGUF tensor types without a tuned
kernel yet (for example Q5_K, which some `Q4_K_XL` mixes use) run on the regular llama.cpp code path.

## 🤖 How it was built

This fork was written by many AI coding agents (Claude, GPT and DeepSeek) working in parallel.
Every change passes the emulation gate below and a review before it is merged. None of them had
access to the real hardware, which is why a run on a real box is so valuable.

---

## 🛠️ For developers

The target server is not available. Code is built and tested on modern machines using
instruction-set restricted emulation (Intel SDE `-snb`), static throughput models (uiCA,
llvm-mca) and theoretical analysis. Speed measured on modern hardware is **not** representative
of the target. Research: [docs/research/](docs/research/) · decisions: [docs/DECISIONS.md](docs/DECISIONS.md) ·
plan: [docs/PLAN.md](docs/PLAN.md) · status: [docs/STATUS.md](docs/STATUS.md) · upstream: [UPSTREAM.md](UPSTREAM.md).

### Build (target-equivalent ISA)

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

### Gate (is this tree mergeable from the ISA side?)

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

## 📄 License

MIT, see [LICENSE](LICENSE). Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and
ideas from [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), both MIT.
