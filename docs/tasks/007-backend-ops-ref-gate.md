# 007 — `test-backend-ops` CPU-vs-reference as a gate oracle

Wave A+ · branch `task/007-backend-ops-ref-gate` · merge-gate item 3 (D22).

## Facts (orchestrator, 2026-12-10)
- `test-backend-ops` without `-b` prints "Skipping CPU backend" (only backend = CPU) → tests nothing.
- `test-backend-ops -b CPU` **does** test: it runs the CPU backend against a second CPU backend with
  `ggml_backend_cpu_set_use_ref(true)` (reference path: no fusion, no repack/tiling, generic vec_dot
  path; see `tests/test-backend-ops.cpp` ~:17905-17925, `ggml/src/ggml-cpu/ggml-cpu.cpp` :280,
  `ggml-cpu.c` :1349/:1398/:1476/:3230, `ops.cpp` :9632).
- Under SDE `-snb`, `-b CPU -o MUL_MAT` passed 1969 cases and was still running after 10 min (timeout).
  The full suite under SDE is far too slow for a gate.

## Goal
`scripts/tbo.sh` gives a two-level CPU kernel oracle:
1. **SDE subset** (ISA-true, ≤ 10 min on PCAlina, single worker): ops × types that matter for M1:
   ops `MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS`, `RMS_NORM`, `MUL`, `ADD`, `SOFT_MAX`, `ROPE`, `FLASH_ATTN_EXT`,
   `CPY`, `SET_ROWS`, `GLU`/`SWIGLU`, `ARGSORT`/`TOP_K`, `SCALE`, `CONT`; types `f32`, `bf16`, `f16`,
   `q8_0`, `q4_0`, `mxfp4`, `iq4_nl`, `q4_K`, `q6_K`, `f8_e4m3`. Use `-o` and `-p <regex>` params filters
   (read how `params_filter` matches) to keep the case count down but cover every type × {n=1 (TG),
   n>1 (PP)} for MUL_MAT/MUL_MAT_ID, and the FA cases with q8_0/bf16/f16 KV.
2. **Native full** (`-b CPU -j 2`, no SDE): every op, every type, as a numerics check. This runs the SNB
   build natively on the dev CPU (superset ISA), so it proves numerics, not ISA; the scan + SDE subset
   cover ISA.
- Report: pass/fail counts per op, wall time, failing case names; non-zero exit on any FAIL. Record
  "not supported" counts separately (that is not a failure, but list types/ops that are unsupported).
- Fix nothing in kernels here. If the baseline already has FAILs, list them in the PR as findings
  (with the exact case string) — that's valuable.
- If task 001's `scripts/gate.sh` is on `main` when you finish, hook `tbo.sh --sde-subset` into it
  (replace its "SKIPPED" line); otherwise leave a clear note and the orchestrator wires it.

## Oracle / proof
Run both levels against the baseline build (build your own via `scripts/snb-build.sh .dev/build-snb
test-backend-ops`); PR shows the summary tables, wall times, the subset definition, and any FAIL.

## Done when
`tbo.sh --sde-subset` ≤ 10 min under SDE and exit 0 on baseline (or documented baseline FAILs),
`tbo.sh --native-full` finishes with `-j 2` and its summary is in the PR.
