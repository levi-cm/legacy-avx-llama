# 024 — NUMA planner v2: expert replication ×2 with least-loaded routing

Wave B · branch `task/024-numa-planner-v2` · extends #12 (`src/llama-numa-plan.{h,cpp}`) with the target
configuration recommended by cost model v2 (#10).

## Why
Cost model v2 (`tools/costmodel.py --scenarios`, `tools/costmodel/README.md`): dense replicated + routed experts
×2 with least-loaded routing + hierarchical barrier + fp32 scales is the best configuration that fits
(DSV4.1 d26 ≈ 7.8 t/s at 205 GB/node vs ≈ 6.8 t/s at ×1; GLM q4k ≈ 4.2 vs 3.5). The merged planner (#12)
only does experts ×1 (132 GB/node, 109 GB/node free on the target).

## Work
1. Plan model: per expert a **set of holder nodes** (size r = 1, 2 or N), chosen so that every node holds the
   same expected bytes/token and every pair of nodes shares experts evenly (e.g. expert e on nodes
   {e mod N, (e+1+⌊e/N⌋) mod N} or a balanced design — justify; must be deterministic). r chosen automatically:
   the largest r ≤ `--expert-replicas` (default 2) that fits the per-node budget after dense replication and the
   Engram table; degrade r=2 → r=1 per layer (largest layers first) if it doesn't fit everywhere.
2. Routing policy in the plan output (`owner`, `least-loaded`, `local-first`), default `least-loaded`; the plan
   carries what the executor (task 015) needs: holder list per expert, per-node byte totals, expected
   E[max node load] per layer under uniform routing (use the same math as `tools/costmodel.py` v2; cite it).
3. Keep v1 behaviour reachable (`--expert-replicas 1` gives exactly the #12 plan; prove with the existing tests).
4. Update `llama-numa-plan` output + `--json`, `docs/research/numa-plan.md` (new section with the target
   summaries for DSV4.1 native/D26 and GLM-5.3 at r=1 and r=2), and the unit tests: budget respected, every expert
   on exactly r distinct nodes, byte balance within 2 %, pair balance, determinism, degrade path on the 4×64 GB
   fixture, r=1 equals v1.
5. Cross-check: the planner's E[max] for r=2 least-loaded matches `tools/costmodel.py` within MC error
   (DSV4.1 ≈ 2.09, GLM ≈ 2.65 of top-6/top-8).

## Oracle / proof
`test-numa-plan` under SDE via `bash scripts/oracle-run.sh --sde -- ...`; `llama-numa-plan` on the three fixtures
and a tiny model (`.dev/models/tiny/`); builds via `scripts/snb-build.sh` (lock). Pure planning: no mbind, no
execution changes (task 015 owns execution; coordinate through the plan struct only).

## Done when
r=2 plans with least-loaded routing, tests green under SDE, target summaries in the doc and PR.
