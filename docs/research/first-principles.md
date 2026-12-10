# First-principles model (Opus, before research results; verify vs research/*.md)

## Machine (nominal; research/target-hardware.md overrides)
- 32C × 2.7 GHz (all-core turbo maybe ~2.9–3.1)
- FP32 AVX, no FMA: 8 mul + 8 add / cycle / core → 16 flop/c → 32C × 2.7G × 16 ≈ 1.38 TFLOP/s peak
- int8 via 128-bit pmaddubsw: 16 MAC/instr; if ~1–2/cycle → 16–32 MAC/c/core → 0.7–1.4 TMAC/s
  (int16 accum saturation needs care: u8×s8 pairs sum ≤ 2·255·127 → ok only w/ limited ranges)
- BW: 16 ch DDR3. If 1 TB forces 3 DIMMs/channel → maybe DDR3-1066/1333, not 1600:
  1066 → 136 GB/s nominal, 1333 → 170, 1600 → 205. Realistic read ≈ 65–75% → ~90–150 GB/s total, ~22–38 GB/s/socket
- QPI: 2 links/socket on E5-46xx → 4S probably ring: 1 socket is 2 hops away. Remote BW ≪ local. ∴ weights must be node-local

## Token generation = bandwidth problem
bytes/token = active_weights × bpw/8 (+ KV reads). Ideal TG = BW_eff / bytes_per_token.
Example (placeholder until models.md): 13B active, 4.5 bpw → 7.3 GB/token
- @ 100 GB/s → 13.7 t/s ideal; @ 140 GB/s → 19 t/s
Per core needed decode rate: BW_socket / 8 cores ≈ 3–4.5 GB/s/core ≈ 1.1–1.7 bytes/cycle
→ at 4.5 bpw ≈ 2–3 weights/cycle/core to dequant+dot. Feasible on 128-bit int, but only for formats w/ cheap decode
(nibble unpack + pshufb LUT + pmaddubsw). Complex quants (trellis, big grids) → compute-bound on AVX1 → slower than BW.
∴ quant format choice = decode cost × bytes, jointly. Pick per tensor.

## Prompt processing = compute problem
flops/token ≈ 2 × active params → 13B active → 26 GFLOP/token → at ~0.8 TFLOP/s effective → ~30 t/s PP ideal.
MoE PP: tokens spread over experts → per-expert batch small unless big ubatch. Need large ubatch (≥512) + expert-grouped GEMM.
int8 GEMM (activations quantized to 8-bit) likely beats FP32 path on SNB (no FMA) → verify with uiCA.

## NUMA strategy candidates (to evaluate)
A. Row-shard every matmul (incl. each expert) across 4 nodes; each node reads only local rows;
   activations (KB) broadcast; partial outputs gathered. Perfect balance, ~4 barriers × #layers per token.
B. Expert-parallel: whole experts per node. Less sync, imbalance per token (top-k of N experts land unevenly).
C. Hybrid: attention/shared expert replicated per node (small, RAM is plentiful), routed experts row-sharded.
D. 1 TB RAM → replicate hot experts or whole model per node (if quantized model ≤ ~200 GB) → freedom to schedule.
Barrier cost over QPI (~µs) × ~250–400 barriers/token → ~0.5–2 ms/token: acceptable vs 50–150 ms tokens, but use
node-local spinning + one cross-node flag per phase, never a global atomic counter hammered by 64 threads.

## Big levers (to rank after research)
1. node-local weights + perfect bandwidth balance (A/C) → approach ~80% of STREAM-read
2. decode-cheap quant formats sized to make TG BW-bound, not ALU-bound, on AVX1
3. MTP / speculative decoding: TG on CPU has idle ALU → verify k draft tokens for ≈ cost of 1 weight read
4. no F16C → fp16 scales/KV are expensive; use bf16 (shift) or fp32 scales, int8 KV/latent
5. hugepages (1G/2M) for weights; DTLB pressure at 200+ GB working set
6. HT: 2 threads/core may hide latency on GEMV; test assumptions only in model, decide by flag on target
