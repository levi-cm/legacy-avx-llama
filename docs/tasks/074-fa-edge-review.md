# 074 — Independent review of the CPU flash-attention paths for edge-case correctness, with tests for every gap

Review + tests (+ small fixes) · branch `task/074-fa-edge-review` · covers #28 (q8_0 heads-as-columns decode, `fa-q8_0-hc.h`), #34/#51
(SNB prefill path, `fa-prefill-snb.h`, **now default ON**), #35 (sparse mask column list from `ggml_flash_attn_ext_set_n_kv_max`), the
per-row path in `ggml/src/ggml-cpu/ops.cpp`, and the work-size accounting in `ggml-cpu.c`. Lane 041 (FA decode KV split) is changing
the decode path in parallel: review its PR/branch too if it is open, but do not edit its files.

## Why
Several lanes changed FA within days, each with its own tests. The target serves DSV4.1 (CSA: shared K=V latent, sinks, SWA window +
compressed rows, `n_kv_max` hints) and GLM-5.3 (MLA + DSA top-2048) at up to 128K–256K context with q8_0 KV. A wrong edge case here
corrupts long-context output silently. Fresh eyes, not the authors', should look for: dispatch conditions that let an unsupported shape
through, masks with all `-inf` rows (empty softmax), `n_kv_max` hints smaller/larger than the real finite count, rows straddling the
65 536-entry column-list cap, GQA ratios not dividing, sinks with/without mask, `ne[3] > 1` (streams), V-is-K views with offsets,
odd DK/DV (not multiples of 32/64), scratch sizes for the largest heads × threads, thread counts that don't divide units, the
`GGML_FA_PF_MIN_Q` / batch-invariance boundary (16 vs 17 rows), and use_ref vs fast-path selection.

## Work
1. Read the three fast paths and their dispatch; list every assumption and whether a test covers it (table in the PR).
2. For each uncovered assumption: add a `test-backend-ops` FLASH_ATTN_EXT case (eval list, small shapes) or a unit test; run it.
3. Fix real bugs only if the fix is small and clearly correct (else: failing test + report, mark the case expected-fail with a TODO and
   tell the orchestrator in the PR summary).

## Oracle / proof
- New cases under SDE via `bash scripts/oracle-run.sh --sde -- ...` (single worker), plus native full FA set (`test-backend-ops -b CPU -o
  FLASH_ATTN_EXT`, 2 threads). Add the cheap ones to `scripts/tbo.sh` SUBSET (budget ≤ 30 s under SDE).
- If a fix changes numerics: `scripts/kld-truth.sh` on a real model (SmolLM2-135M Q8_0 in `.dev/models/real/`) and bitexact on tiny
  `deepseek41` / `glm-dsa` where the shape is unaffected.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Assumption table with test coverage for all FA fast paths; every gap has a test; bugs fixed or reported with a failing test; gate green.
