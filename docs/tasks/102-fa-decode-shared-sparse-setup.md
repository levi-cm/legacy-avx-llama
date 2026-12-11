# 102 — FA decode: share the sparse-mask scan and Q packing across head blocks (GLM TG lever 3 of perf budget v3)

M2 · kernel · branch `task/102-fa-decode-shared-sparse-setup` · Sol lane (D36 medium) · from #93 (`docs/research/perf-budget-v3.md`, lever 3)

## Why
In GLM-5.3's sparse decode at 128K (#66 KV-range split, #35 sparse column walk, #75 four-key V accumulate), each of the eight head
blocks scans the same mask chunk to find the visible columns, and Q is re-quantized/packed for every KV chunk. v3 models sharing this
setup as a **+2.42 % GLM TG** ceiling (≈ 6.26 ms/token). The mask visits per GLM layer at 128K drop from 1 048 576 to 131 072.
DSV4.1 is unaffected.

## Work
1. In `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_flash_attn_ext_q8_0_hc` and its KV-chunk driver):
   - build the ascending visible-column list once per (query row, 512-row chunk) and share it across the head blocks of that chunk;
   - pack Q once per head before the walk rather than once per chunk.
2. Keep the #66 chunk grid and merge order and the #75 V flush order, so logits are bit-identical where the arithmetic order is
   unchanged.
3. Account for the cost: scratch bytes (`ggml_fa_q8_0_hc_thread_size` in `common.h`), the publication/synchronization of the shared list
   (barrier or per-chunk ownership), and the source node of the list on 4 nodes. The net gain must stay ≥ 1 % TG in the cost model after
   these.

## Oracle / proof
- SDE `test-fa-q8_0-hc`, plus filtered `test-backend-ops -o FLASH_ATTN_EXT` cases covering:
  - chunk boundaries 511 / 512 / 513;
  - empty chunks;
  - sparse and disjoint spans;
  - GQA views;
  - 2- and 4-fake-node placement.
- Logits bit-identical to main on tiny `glm-dsa` and `deepseek41` (NUMA off and 2 fake nodes, `-t 2`).
- `tools/costmodel.py` updated, with uiCA / llvm-mca `-mcpu=sandybridge` for the new list-build loop. Report ms/token saved net of
  list construction, publication and barriers.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. Under **D35**:
- build only what you need via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots) at 1–2 threads with tiny models;
- **no full `scripts/gate.sh`**.
