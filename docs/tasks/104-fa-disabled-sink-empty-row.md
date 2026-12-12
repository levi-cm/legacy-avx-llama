# 104 — FA: a disabled sink (−inf) on a row with no visible keys gives NaN

Correctness · branch `task/104-fa-disabled-sink-empty-row` · follow-up of #97 (task 074)

## Why
#97 added three opt-in expected-fail cases (`GGML_TEST_FA_EDGE_XFAIL=1`; `xfail_disabled_sink_row/hc/pf` in `tests/test-backend-ops.cpp`).
When the attention sink of a head is `-inf` (disabled) and the row has no visible key, the online softmax evaluates `exp(-inf - -inf)`
and the output is NaN. Three FA paths are affected:
- the per-row path;
- Q8_0 heads-as-columns decode (`fa-q8_0-hc.h`, the #66 split-KV driver);
- Q8_0 prefill (`fa-prefill-snb.h`).

A fully masked row happens with padded or empty ubatch rows. A finite sink and no sink already give exact zeros.

## Work
1. Define the empty-row result with a disabled sink to match the no-sink case: an all-zero output. Use the CPU reference path
   (`use_ref`) as the spec and fix it first if it also produces NaN.
2. Guard the max/rescale step in each of the three paths, including the split-KV merge of chunk partials (#66) and the four-key V flush
   (#75). Rows with visible keys must not change, so logits stay bit-identical to main.
3. Turn the three xfail cases into normal cases in the SDE subset (`scripts/tbo.sh`), and update `docs/research/gate-coverage.md`.

## Oracle / proof
- SDE: the three cases PASS; `test-fa-q8_0-hc`, `test-fa-prefill-snb` and the filtered FLASH_ATTN_EXT edge cases PASS.
- Tiny `deepseek41` / `glm-dsa` logits byte-identical to main (`-t 2`).

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. Under D35:
- build only what you need, via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots);
- no full `scripts/gate.sh` (the orchestrator gates).
