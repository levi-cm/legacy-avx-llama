# 066 — RMSNorm(+MUL) → activation pack fusion: quantize straight out of the norm into the matmul's src1 pack

M2 · branch `task/066-rmsnorm-quant-fusion` · builds on #23 (task 018: src1 pack reuse, shared activation pack + its barrier),
#15 (AVX1 src1 quantizers: q8_0 / q8_K / the SNB R4 activation formats), the `RMS_NORM+MUL` CPU fusion (`ggml_cpu_try_fuse_ops`,
`ggml_compute_forward_rms_norm_mul_fused`).

## Why
`docs/research/op-inventory.md` §8.1 #5: every attention and FFN input goes RMS_NORM(+MUL) → F32 tensor → (barrier) → each consumer
matmul packs/quantizes it again (or once with #23's reuse) → (pack barrier) → GEMV. Fusing the norm with the pack removes ≈ 200 nodes
and barriers per token on DSV4.1 (more on GLM-5.3), and the F32 write + read of the normed vector (≈ 4 MB/token). On 4 sockets
every barrier is ≈ 1.25 µs + imbalance (#3, #19).

## Work
1. Find every RMS_NORM(+MUL) whose consumers are matmuls that pack src1 (q8_0 / q8_K / SNB R4 activation formats) on DSV4.1 and
   GLM-5.3 (op dump on the tiny models, `LLAMA_OP_DUMP`). Note the ones whose output has other consumers (residual, mHC) — the F32
   output may still be needed there.
2. In the CPU backend, compute the norm and write the packed activation in the same node, so the consumer matmuls find src1 already
   packed (#23's reuse key / buffer) and skip their pack and its barrier. Keep the F32 output only if something else reads it.
3. **Bit-exact** vs unfused: the normed F32 values must be identical before quantization (same RMS sum order as `RMS_NORM` incl. #13's
   8-double accumulation, same `x*scale*w` order), and the pack identical to the separate quantizer.
4. Switch `GGML_CPU_DISABLE_NORM_PACK_FUSION=1`; `use_ref` never fuses. Must compose with `--numa replicate` (#18/#42: per-node
   packs?) — read `numa-repl.cpp` and #23 first; if NUMA needs more, do the single-node part and list the rest.

## Oracle / proof
- Unit test: fused vs unfused pack bytes identical for each activation format, rows 1/2/7/64, under SDE via
  `bash scripts/oracle-run.sh --sde -- ...`, 1 and 2 threads; `GGML_NUMA_FAKE_NODES=2 --numa replicate` case.
- `bash scripts/kld.sh --mode bitexact` fused vs disabled on tiny `deepseek41`, `glm-dsa`, `qwen3moe`, `llama` (q8_0, q4_k, iq4_nl,
  mxfp4-moe models), same build.
- Nodes/barriers per token before/after (op dump), costmodel delta (D30: no PCAlina timing as a target claim).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).
  Lane 063 (router fusion) and 059 (mHC fusion) also edit `ggml_cpu_try_fuse_ops`: keep your hunk self-contained, rebase before the PR.

## Done when
Norm + pack in one node for every eligible matmul input on both target models, bit-exact, barrier drop measured, gate green.
