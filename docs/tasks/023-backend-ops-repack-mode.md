# 023 — `test-backend-ops`: test the repacked (extra buffer type) kernels too

Wave B · branch `task/023-backend-ops-repack-mode` · from #8 review (task 008 follow-up).

## Why
`test-backend-ops -b CPU` compares the CPU backend against its `use_ref` reference, but it allocates every
weight in the plain CPU buffer, so **no repacked kernel is ever exercised** (008 had to write its own
`tests/test-mxfp4-repack.cpp`). Every upcoming SNB kernel goes through the repack extra buffer type (008 MXFP4
merged, 020 Q8_0 in progress, 022 fused MoE): the generic oracle must see them.

## Work
1. Add a mode to `tests/test-backend-ops.cpp` (e.g. `--repack` / env `GGML_TEST_REPACK=1`) that allocates
   `src0` weights of `MUL_MAT` / `MUL_MAT_ID` test cases in the CPU backend's extra buffer types
   (`ggml_backend_dev_get_extra_bufts` / the CPU repack buffer type), exactly like `llama-model-loader` does
   for weights, while the reference side keeps the plain buffer + `use_ref`. Only cases where the extra buffer
   type `supports_op` the node use it; report how many cases actually ran repacked (so a silently
   non-repacked run is visible), fail if `--repack` is set and zero cases were repacked for a type that has a
   repack path.
2. Make sure `set_tensor` → repack happens (weights are uploaded after allocation) and that views/offsets
   used by some test cases don't break the repack buffer (skip them with a counted reason if unsupported).
3. Wire into `scripts/tbo.sh` if task 007 has merged (add a `--repack` subset), else document the command.

## Oracle / proof
- Under SDE via `bash scripts/oracle-run.sh --sde -- <build>/bin/test-backend-ops.exe -b CPU --repack -o MUL_MAT -p "type_a=mxfp4"`
  and `-o MUL_MAT_ID -p "type_a=mxfp4"`: all OK and the repacked-case count > 0 (proves 008's kernel is covered).
- Plant a bug check: temporarily flip one sign in a copy of the MXFP4 R4 kernel locally (not committed) and
  show the new mode catches it while the old mode doesn't; paste both outputs in the PR.
- Without `--repack` the tool behaves exactly as before (same case list and counts).
- Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), single worker.

## Done when
`--repack` mode merged-ready, MXFP4 repacked cases covered under SDE, planted-bug demonstration in the PR.
