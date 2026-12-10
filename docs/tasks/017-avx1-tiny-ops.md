# 017 — AVX1 versions of the scalar "tiny ops" in the TG graph

Wave B · branch `task/017-avx1-tiny-ops` · from `docs/research/op-inventory.md` §2, §4, §7 (corrected).

## Why
≈ 78 % of DSV4.1's computed nodes per token run scalar/reference code on the AVX1 build (op-inventory
§0, §4): binary `ADD/MUL/SUB/DIV` (`ggml/src/ggml-cpu/binary-ops.cpp` ~:28), unary (sigmoid etc.,
`vec.h` ~:965), `GLU`/SwiGLU, `RMS_NORM` sum of squares (`ops.cpp` ~:4266, `// TODO: optimize`), `ROPE`,
`DSV4_HC_COMB/PRE/POST` (`ops.cpp` ~:11560, :11701, :11859), `TOP_K`/`ARGSORT` (`std::sort`),
`TOP_K_MASK`. Each is small, but each sits between two barriers on 32–64 threads (§7: per-node cost
matters on the 4-socket box), and some (HC_PRE/POST on [5120,4], RMS_NORM on [20480]) touch real data.

## Work (one PR, ordered by node count × cost; stop after the top items if the PR grows > ~800 lines)
1. Confirm which of these really run scalar on the AVX1 build (the inventory may have missed an existing
   `GGML_F32_VEC` path; check `simd-mappings.h` `GGML_F32_VEC*` for `__AVX__`). List them with file:line.
2. **Element-wise (bit-exact)**: binary ops f32×f32 contiguous and broadcast-row cases, unary
   sigmoid/silu/gelu paths that are scalar, GLU/SwiGLU, `DSV4_HC_PRE/POST`, `SCALE` with bias: AVX1
   256-bit float, same per-element formula → bit-identical results (for transcendental functions use the
   same scalar formula per lane only if you can keep it bit-exact; otherwise leave them and say so).
3. **Reductions (numerics change)**: `RMS_NORM` sum of squares with 4–8 AVX accumulators (fp32 or ggml_float
   as today — keep the accumulator precision), `DSV4_HC_COMB` Sinkhorn if it is worth it. KLD-checked.
4. **Top-k**: `TOP_K`/`ARGSORT` for the router (k = 6 of 384, 8 of 256): replace a full `std::sort` by a
   partial selection (`std::partial_sort`/`nth_element` + stable tie-break identical to today's ordering)
   → must give exactly the same indices including ties.
5. No new barriers, no threading changes, no graph changes.

## Oracle / proof
- `test-backend-ops -b CPU -o <OP>` for every op you touch (ADD, MUL, SUB, DIV, UNARY, GLU, RMS_NORM,
  SCALE, TOP_K, ARGSORT, DSV4_HC_*, ROPE if touched) under SDE via `bash scripts/oracle-run.sh --sde -- ...`,
  single worker; filter with `-p` if a suite is huge.
- Bit-exact items: `llama-perplexity` (or `scripts/kld.sh` in bit-exact mode if task 003 is on `main`) on
  tiny `deepseek41` and `glm-dsa` models (`.dev/models/tiny/`) gives identical output vs main's build when
  only bit-exact items are enabled; then the reductions on top: KLD within the 003 noise floor.
- uiCA/llvm-mca (Athlon) not required for element-wise; do give old/new instruction counts per element for
  RMS_NORM and HC_PRE/POST.
- Builds via `scripts/snb-build.sh` (lock); all runs via `scripts/oracle-run.sh` (lock), 1–2 threads.
- Task 014 (bf16) and 004 (fp16) edit `vec.cpp`/`vec.h`/`simd-mappings.h` in parallel: stay in the f32
  paths and the op files, avoid touching their fp16/bf16 code.

## Done when
The confirmed-scalar ops are vectorized (or listed with a reason why not), tests green under SDE,
bit-exactness/KLD shown, node-cost before/after table in the PR.
