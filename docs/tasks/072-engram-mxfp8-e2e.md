# 072 — DSV4.1 Engram table in MXFP8: end-to-end proof on a tiny `deepseek41`, incl. NUMA placement

M1 correctness · branch `task/072-engram-mxfp8-e2e` · builds on #7 (task 005: `GGML_TYPE_MXFP8`, loader re-typing of mislabeled
F8_E4M3, `validate_engram_table`), #37 (tiny models), 33b16bf (F32 Engram table accepted), #42 (NUMA placement), 055 (KV/single-copy
placement, running).

## Why
The target file carries a 203 GB MXFP8 Engram table (D26). #7 proved MXFP8 dequant bit-exact and fixed the mislabeled-type bug, but its
end-to-end check used gemma4; no test runs the **deepseek41** Engram path (`src/models/deepseek41.cpp`: `per_layer_token_embd`,
`TENSOR_READ_LAZY`, `llama_prefetch_rows`, the GET_ROWS gather) with an MXFP8 table — nor with the table placed under `--numa replicate`
(it is single-copy: 203 GB can't be replicated).

## Work
1. Make tiny `deepseek41` variants whose `per_layer_token_embd` is MXFP8, both correctly typed (44) and **mislabeled as F8_E4M3 (43)
   with 33-byte blocks** like the Unsloth file (gguf-py / a small script in `scripts/tiny-models/`; no downloads).
2. End-to-end: MXFP8-table model vs the same model with the table dequantized to F32 (exact values) → logits identical (the gather is
   exact). Mislabeled file → loader re-types and logs, same logits. Truncated/odd-size table → clean hard error, no crash.
3. Same with `GGML_NUMA_FAKE_NODES=2 --numa replicate`: the table stays single-copy (where does it land? `GGML_NUMA_TRACE=1`), logits
   identical; lazy read + prefetch path exercised (`can_prefetch`).
4. Add the models' generation to `scripts/tiny-models/` (MANIFEST) and a gate MODEL_TEST (≤ 30 s under SDE).

## Oracle / proof
- Runs under SDE via `bash scripts/oracle-run.sh --sde -- ...`, 1–2 threads; one QEMU run on the Athlon (`~/lavx-scratch/072/`).
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).
  Lane 055 (KV/single-copy placement) touches placement of single-copy tensors: read its PR/branch if open, don't duplicate.

## Done when
The deepseek41 Engram path is proven exact with MXFP8 (typed and mislabeled) tables, NUMA on and off, as a gate test.
