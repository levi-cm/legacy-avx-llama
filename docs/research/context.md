# Project context (shared by all research agents)

Goal: plan a highly optimized fork of llama.cpp (or a new engine) for LARGE MoE LLM inference,
CPU-only, on a legacy enterprise server. Max token generation (TG) + prompt processing (PP) speed,
quality preserved as much as possible. Unconventional approaches welcome.

Target (NOT available for testing):
- Cisco UCS C420 M3 (2012), 4x Intel Xeon E5-4650 (Sandy Bridge-EP), 8C/16T each, 32C/64T total
- 2.7 GHz base / 3.3 turbo, 20 MB L3 per socket (80 MB total)
- ISA: AVX (256-bit FP only), SSE4.2, SSSE3, PCLMUL, AES. NO AVX2, NO FMA, NO AVX-512, NO F16C, NO BMI
- 1 TB DDR3 ECC, 16 channels (4/socket), 204.8 GB/s theoretical, 4 NUMA nodes x 256 GB
- Linux
Priority models: DeepSeek V4.1 Flash ("1017") and GLM-5.3 (large MoE).
References: llama.cpp (ggml-org), ik_llama.cpp (ikawrakow) — ik's optimized CPU code needs AVX2, did not compile on target.

Dev hardware (perf there is NOT representative of target):
- PCAlina: i5-12400F (Alder Lake, AVX2, no AVX-512), 16 GB, Windows 11, no WSL, 1 TB NVMe
- DESKTOP-PBJLEUE: i5-4590 Haswell, 16 GB host, WSL2 Debian 12 (gcc 12)
- athlonx4 (this box): AMD Athlon II X4 640, no SSSE3/SSE4.1/AVX, 16 GB, Void Linux
Testing must use ISA-restricted emulation (Intel SDE -snb, QEMU -cpu SandyBridge), static
throughput models (uiCA, llvm-mca -mcpu=sandybridge, OSACA), and theoretical/roofline analysis.

The owner also has a LOT of cheap DeepSeek V4.1 Flash / opencode agent capacity: good for many
small trial-and-error tasks with an automatic pass/fail oracle (e.g. kernel variant search).
