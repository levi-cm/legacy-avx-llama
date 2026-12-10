# legacy-avx-llama

CPU-only inference engine for **large MoE LLMs on legacy multi-socket AVX servers**, based on
llama.cpp, using ik_llama.cpp's CPU optimizations as a reference.

> **Status:** planning. Research is in [docs/research/](docs/research/). The plan comes next.

## Target

| | |
|---|---|
| Server | Cisco UCS C420 M3 (2012) |
| CPUs | 4 × Intel Xeon E5-4650 (Sandy Bridge-EP), 32 cores / 64 threads, 2.7 GHz (3.3 turbo) |
| ISA | AVX (256-bit float), SSE4.2, SSSE3. **No** AVX2, FMA, F16C or AVX-512 |
| Memory | 1 TB DDR3 ECC, 16 channels, 4 NUMA nodes × 256 GB, up to 204.8 GB/s theoretical |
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

## License

Private repository. Code derived from llama.cpp and ik_llama.cpp keeps their MIT licenses.
