# 010 — NUMA placement planner (replicate vs shard), pure logic + plan JSON

Wave B · branch `task/010-numa-placement-planner` · PLAN §2.1 "smart routing" (D15, D20), M1.

## Goal
Given (a) the model's tensor list (name, type, shape, bytes; from a GGUF header or the loaded model) and
(b) the machine profile (nodes, per-node RAM, BW matrix; `llama-snb-tune` profile JSON schema v1, see
`docs/tasks/006-topology-autotune-skeleton.md`), decide **per tensor** where it lives:
- `replicate` on all nodes: attention, shared expert, router/gate, norms, embeddings, head, mHC, indexer,
  Engram wkv — everything every token touches;
- `shard`: routed experts split across nodes, balanced by **expected bytes per token** (top-k uniform
  routing prior for now; hook for measured expert frequencies later), not by count; each expert lives
  entirely on one node (no split of one expert's rows in M1);
- `interleave` fallback when it doesn't fit;
- Engram table (DSV4.1, ~200 GB MXFP8): replicate if it fits under the budget, else shard by rows with a
  note on the remote-read cost (48 random 256 B rows/token).
Budget: total RAM × 95 % (D20) minus KV cache reservation for `--ctx` (use the KV-per-token numbers from
`docs/research/models.md`) minus a configurable headroom. Prefer "everything replicated" (DSV4.1 D26 file
~150 GB × 4 fits in 1 TB), degrade to sharding experts, then interleave.

## Deliverables
- C++ module `src/llama-numa-plan.{h,cpp}` (pure: inputs → plan struct, no syscalls, no allocation of
  weights) + JSON dump of the plan (`--numa-plan-dump FILE` hook can come later; provide a function).
- Tool `tools/numa-plan/` → `llama-numa-plan --model X.gguf --profile p.json [--ctx N] [--json]` that
  reads **only the GGUF header** (`gguf_init_from_file` with `no_alloc`) and prints the plan + per-node
  bytes + modelled TG bytes/token per node (local) and cross-node bytes/token. Works on a header-only
  GGUF and on tiny models.
- Unit test `tests/test-numa-plan.cpp` with synthetic tensor lists: DSV4.1-shaped (from
  `docs/research/models.md` §1.3; 40 layers, 384 experts top-6) and GLM-5.3-shaped (§2.3; 75 MoE layers,
  256 experts top-8) on a fake 4 × 256 GB profile and a 4 × 64 GB profile (forces sharding), 1-node
  profile (everything local). Asserts: budget respected, every tensor placed once (shard) or 4× (replicate),
  expert byte balance across nodes within 2 %, deterministic output.
- `docs/research/numa-plan.md`: rules, budget math, and the plan summary for DSV4.1 (D26 profile) and
  GLM-5.3 (Q4_K-ish) on the target.

## Not in scope
Actually binding memory (mbind loader) and per-node execution — later tasks consume this plan.

## Oracle / proof
Unit test under SDE `-snb` exit 0; `llama-numa-plan` on a tiny model from `.dev/models/` and (optional)
on a header-only GGUF of the real DSV4.1 file (HTTP range request ≤ 64 MB, tmp/, never tensor data, D30).
Builds via `scripts/snb-build.sh` (lock); runs single-threaded.

## Done when
Planner + tool + tests + doc in the PR; plan summaries for both target models shown.
