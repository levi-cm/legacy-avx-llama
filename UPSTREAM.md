# Upstream policy

- Base: ggml-org/llama.cpp mainline commit `39e0748` (2026-12-10, "hexagon: vectorize scale loads…"),
  imported as a snapshot (no upstream history).
- Removed: all GPU/accelerator backends (CUDA, HIP, MUSA, Metal, Vulkan, SYCL, OpenCL, CANN,
  Hexagon, WebGPU, zDNN, ZenDNN, OpenVINO, virtgpu, ET, HRX), `.github`, `.devops`, upstream
  agent configs, upstream docs media. Upstream docs → `docs/upstream/`.
- **No regular sync.** This engine targets one CPU family (Sandy Bridge-EP, 4 sockets).
  Cherry-pick an upstream change only when it helps here:
  - new or fixed model architectures / GGUF loading (we support every GGUF arch mainline does);
  - CPU-backend correctness fixes;
  - server/OpenAI API fixes.
  Never pull in AVX2/AVX-512/AMX/ARM-only work for its own sake.
- Cherry-pick method (no shared history): `git -C <mainline clone> format-patch -1 <sha>` →
  `git am -3 --directory=` as needed → resolve → note the upstream sha in the commit message
  (`upstream: <sha>`).
- Known upstream issue to watch: DeepSeek V4.1 Flash external Engram tables in MXFP8 are
  misread as F8_E4M3 since b12233 (see docs/research/models.md). Verify/fix before M1.
