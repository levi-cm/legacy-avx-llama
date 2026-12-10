# AGENTS.md

Rules for coding agents working on this repo.

- **Private repo.** Never change its visibility.
- **Target ISA is Sandy Bridge:** AVX (256-bit float only), SSE4.2, SSSE3. Never emit AVX2, FMA,
  F16C, AVX-512 or BMI1/2 instructions in target builds (`-march=sandybridge`). Every target
  binary must pass the forbidden-instruction scan before merge.
- **No performance claims from modern hardware.** Benchmarks on dev machines are only for
  relative comparisons of the same kernel. Target performance comes from the cost models
  (uiCA/llvm-mca for Sandy Bridge) and the roofline analysis in `docs/`.
- **Correctness first:** every kernel has a reference implementation and a test that runs
  under Intel SDE `-snb`.
- Keep changes small and scoped to one task; report what you ran and its output.
