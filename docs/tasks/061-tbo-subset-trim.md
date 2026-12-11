# 061 — Trim the gate's SDE `test-backend-ops` subset to representative shapes, without losing a kernel path

Infra · branch `task/061-tbo-subset-trim` · builds on #11 (`scripts/tbo.sh`), #24 (`--repack` mode).

## Why
Every PR gate runs `bash scripts/tbo.sh --sde-subset` under Intel SDE `-snb`, single worker. On the last main gate it took **897 s of
the gate's ≈ 25 min**, and the per-format `--repack` groups are most of it: `mul_mat_repack_iq4` 158 s (308 cases),
`mul_mat_repack_q4k` 118 s (183), `mul_mat_id_repack_iq4` 108 s (171), `mul_mat_id_repack_q4k` 64 s (141), `mul_mat_id_repack`
(MXFP4) 58 s (103). The IQ4/Q4_K groups select *every* `type_a=` shape of the op. Each new repack format (Q6_K 034, Q8_0 PP 043,
IQ4 PP 045) adds more; the budget was already raised 600 → 1800 s once (#25). PCAlina is at 100 % CPU with many lanes; gate time is
lane time.

## Work
1. For each repack group (MXFP4, Q8_0, Q4_0/IQ4_NL/IQ4_XS, Q4_K; Q6_K if 034 has landed) replace the "all shapes" filter with
   representative shapes that still hit **every dispatch branch** of that format's kernels: TG n = 1 and n = 4 (GEMV), 5 ≤ n ≤ 16
   (per-column chunks, #27 batch-invariance bound), n = 17 and one odd n > 16 (PP GEMM + odd tail column, #21/#39), one
   PP-sized n (≥ 64), k with a tail block, m not a multiple of the row tile; MUL_MAT_ID broadcast (n11 = 1) and per-slot src1,
   duplicate expert ids (hotfix 3da0ce3), and the fused gate/up+SwiGLU path for MXFP4 (#17).
2. Prove no branch is lost: run the old and new filters once with the repack decision log (`GGML_TEST_REPACK_VERBOSE=1`) and a
   temporary counter build (or the existing per-format test binaries' coverage notes) and list, per format, which kernel entry points
   and column-count branches each covers. Old ⊆ new coverage at the branch level is the acceptance, not the case count.
3. Keep the full, untrimmed set reachable: `--native-full` (native, multi-worker, not part of the gate) must still run every shape,
   and add `--sde-full-repack` (or an env switch) that runs the old all-shapes repack filters under SDE for kernel PRs that want it.
4. Update the comments in `tbo.sh` and the gate note in `docs/tasks/README.md` (protocol item 3/7 area) on when a kernel lane should
   run the full set.

## Oracle / proof
- Old vs new subset on the same main build: wall time per group under SDE (`bash scripts/oracle-run.sh --sde ...` via tbo.sh), case
  counts, the branch-coverage table from step 2. Target: SDE subset ≤ 450 s total on an idle-ish machine (state the load you saw).
- Planted-bug check: temporarily break one branch per format (e.g. the odd-tail GEMV call, the dup-id row map size) and show the
  trimmed subset still fails; revert before committing.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), single worker.

## Done when
The gate's SDE subset is at least 2× faster with branch-level coverage unchanged (table in the PR), the full set is one flag away,
gate green.
