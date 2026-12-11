# 028 — Tiny ops round 2 (follow-ups of #13)

Wave B · branch `task/028-tiny-ops-round2` · follow-ups listed in PR #13 (task 017).

## Why
#13 vectorized binary ops, IEEE-exact unary ops, DSV4_HC_PRE/POST, RMS_NORM sum of squares and ARGSORT. Still scalar
or wasteful on the AVX1 build, all in the per-token TG graph of DSV4.1 / GLM-5.3 (`docs/research/op-inventory.md` §2/§4;
§7: every node sits between two cross-socket barriers):
- `SUM_ROWS`, `NORM` (scalar; op-inventory §4 was wrong about SUM_ROWS)
- `ROPE` (scalar per element, YaRN; DSV4.1 64-d rope part, GLM MLA rope)
- `SWIGLU_CLAMP` / `sigmoid` / `softplus` (DSV4.1 swiglu_limit 10; router `sqrtsoftplus` scoring)
- `DSV4_HC_COMB` (Sinkhorn, 20 iterations on [4,4])
- `TOP_K_MASK`, ARGSORT per-row `std::vector` allocation, fused router top-k (`topk_moe`-style: scores → bias →
  top-k → normalize → scale in one op, if mainline has a CPU fusion hook for it)

## Work
1. Confirm each item's current AVX1 path (file:line). Order by node count × per-node cost on DSV4.1 (op-inventory).
2. Element-wise exact ops: AVX1 float, bit-identical (prove with `GGML_CPU_DISABLE_SNB_VEC=1` from #13 and model md5).
3. Transcendentals (`expf` in sigmoid/softplus/swiglu, `sinf/cosf` in ROPE): only vectorize if you can keep results
   bit-identical to the scalar libm path, **or** behind a numerics change with KLD; for ROPE, precompute the cos/sin cache
   per position once (mainline may already do this — check) and vectorize the rotation (exact).
4. ARGSORT: reuse a per-thread scratch instead of allocating per row; TOP_K_MASK vectorized.
5. Router fusion only if it is a graph-level change of < ~200 lines with a CPU-only fused op; otherwise list it.
6. No graph semantics changes, no threading changes; ≤ ~800 changed lines.

## Oracle / proof
`test-backend-ops -b CPU` for every touched op under SDE via `bash scripts/oracle-run.sh --sde -- ...` (single worker,
filtered) + `tests/test-snb-tiny-ops.cpp` extended; model md5 identical on tiny `deepseek41`/`glm-dsa`/`qwen3moe`/`llama`
(`.dev/models/tiny/`) for exact items, KLD within noise for the rest (same flags both sides; KV default q8_0);
`bash scripts/gate.sh --skip-build` (or full) PASS. Builds via `scripts/snb-build.sh` (lock), runs via
`scripts/oracle-run.sh` (lock), 1–2 threads.

## Done when
Items done or listed with reasons, oracles green, node-cost before/after table in the PR.
