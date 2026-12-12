# 106 — FA prefill: reuse the Q8_0 K/V dequantization across head units and shorten KQ (v3 lever 5)

M3 · kernel · branch `task/106-fa-prefill-dequant-reuse` · Sol lane (owner Q-20261212-10: "keep going, 1 worker") · from #93
(`docs/research/perf-budget-v3.md`, lever 5)

## Why
GLM-5.3 pays 16.64 ms/prompt token for FA at 128K/U512. The SNB prefill path (`ggml/src/ggml-cpu/fa-prefill-snb.h`, #34/#51) runs two
32-head units per query block that dequantize the same Q8_0 K/V rows independently. Its KQ dot runs at 8.69 cycles per 64 MAC.
Sharing a bounded decoded K/V tile across the head units and getting KQ to 8.0 cycles/64 MAC has a modelled ceiling of **+1.62 % GLM
PP** and +0.55 % DSV4.1 PP. Confidence is low and so is effort. The 1 % stop rule applies to the measured static result, not the ceiling.
**All gains stay "modelled, unconfirmed" until the field kit runs on the box.**

## Work
1. Share one decoded K/V tile per query block across both 32-head units, with a bounded scratch footprint that stays in L2. Keep
   per-head output and reduction order, so logits are bit-identical to main. If the order must change, show quality with KLD.
2. Schedule independent KQ accumulators for p0/p1. Model the producer's p5 shuffles, load ports, scratch bytes and synchronization.
   Reuse #90's shared mask lists.
3. Measure before → after on the complete GCC loop with uiCA / llvm-mca `-mcpu=sandybridge`, and give MSVC numbers. Update
   `tools/costmodel.py` with the measured rates. If the net is < +1 % GLM PP, stop: open the PR with the analysis as a valid stop and leave
   the kernel unchanged.

## Oracle / proof
- SDE: `test-fa-prefill-snb` (head counts 1…33, tile lengths, MLA prefix, view offsets); the filtered FLASH_ATTN_EXT edge cases (#97),
  including sparse MLA and GQA; `test-spec-batch-invariance` (the n ≤ 16 path is unchanged).
- Logits byte-identical to main on tiny `glm-dsa` and `deepseek41` prefill (`-t 2`), or a KLD truth check if the order changed.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. D35:
- build only what you need, via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots), at 1–2 threads;
- no full `scripts/gate.sh`.

Python with numpy is in `.dev/pyenv`.
