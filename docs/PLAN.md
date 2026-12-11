# PLAN — legacy-avx-llama

Status: v1, 2026-12-10. Inputs: `docs/research/*`, `docs/DECISIONS.md` (D1–D24).
Owner of this plan: orchestrator (Claude Opus). Workers: DeepSeek V4.1 Flash (max) lanes.

## 1. Target in numbers (design budget)

| | Value |
|---|---|
| Box | 4 × E5-4650 SNB-EP, 32C/64T, 2.9 GHz all-core, 4 NUMA nodes × 256 GB, QPI ring (one node pair 2 hops) |
| Memory BW | DDR3-1333 → **30 GB/s/socket, 120 GB/s total** realistic read; remote only ~4 GB/s per 8 threads |
| Compute | FP32 1.48 TFLOP/s peak; int8 ~0.74 TMAC/s realistic; **port 0** is the shared bottleneck (pmaddubsw, pmaddwd, shifts, vmulps) |
| ISA | AVX1 float 256-bit, int SIMD 128-bit only, no FMA/F16C/BMI/LZCNT |
| Workload | batch-1 TG first (80%), 1–3 streams, 128K–256K context, OpenAI server |
| Models | DeepSeek V4.1 Flash first (~9.5 GB/token at Q4 → ceiling ≈11–16 t/s), GLM-5.3 (23 GB/token → ≈5–7 t/s), all GGUF archs must run |

TG is bandwidth + NUMA + sync bound. PP is compute bound. Quality: lossless by default, KV Q8 allowed, quant floor Q4.

## 2. Architecture (what we build on mainline ggml-cpu)

1. **NUMA engine ("smart routing")** — the biggest lever (2–3× TG).
   - Topology probe at start: nodes, cores, hop distances (measured, not hardcoded).
   - Placement planner: per tensor choose *replicate on all 4 nodes* (attention, shared expert, router, norms, embeddings, hot experts) vs *shard by node* (routed experts split by expected bytes/token, not count; TP column split for GLM-5.3). **Correction (costmodel #2):** DSV4.1 Flash at the D26 profile is ≈ 298 GB weights + 203 GB Engram (MXFP8) ≈ 501 GB → full ×4 replication does **not** fit (2.0 TB vs 973 GB usable). Feasible: dense parts ×4 (~7 GB each), routed experts ×2 (each expert on 2 nodes, ≈ 2 × 290 GB) + Engram ×1 ≈ 0.8 TB, or experts ×1 sharded. Modelled TG: replicate 9.3 t/s vs shard-×1 7.3 t/s (expert imbalance: worst node holds E[max] 2.6 of 6 active experts) → ~~expert ×2 + routing to the less-loaded owner~~ **M2 decision (2026-12-11, after #10/#12/#18):** execution design B
     (one CPU backend, per-node replicas of dense weights, `--numa replicate`, #18) + **routed experts row-sharded by node**:
     node i holds rows R_i of every expert (gate/up on the same rows, so the fused SwiGLU #17 stays node-local; `down` split
     by output rows, reading the ≈ 55 KB/layer SwiGLU activation across nodes after the existing barrier) and its threads
     compute exactly those rows. Perfect balance by construction, ×1 RAM, no added barriers → modelled ≈ 9.2 t/s DSV4.1 d26
     vs ≈ 7.8 for ×2 least-loaded (cost model v2). Task 032. ×2 least-loaded (task 024) stays as the fallback plan.
   - **Owner input 2026-12-11 (router on all CPUs; no 4× redundant bandwidth for attention/shared):** router/gate (+ biases),
     norms, mHC, attention, shared expert are replicated on every node (#18). Under design B a replicated dense tensor is
     *row-split across threads* — each node reads only its 1/4 of the rows from its local copy, so bandwidth per node is
     dense/4 (cost model: `(dense + KV)/4`), the same as TP row-sharding; replication costs only RAM (DSV4.1 dense ×4 ≈ 28 GB).
     Redundant per-node router compute saves no sync in a shared-memory threadpool (one hier barrier per node either way).
     Options kept open: row-shard dense weights (×1 RAM, same bandwidth; needs the static node-aligned split of #29's hook for
     every dense op) if GLM-5.3 RAM gets tight; prefetch each node's expert row-shards right after top-k (follow-up).
   - Memory bound with `mbind`/first-touch by pinned per-node threads, THP/1 GB hugetlbfs, software prefetch.
   - Execution: 4 per-node worker groups; token routed to the expert's owner node; only activations/partials cross QPI (≤ a few MB/token); one reduce per layer, NT stores.
2. **Threadpool + barrier** — hierarchical (per-socket then 4-way root), sense-reversing, 128 B-padded, spin only; HT on/off per op from autotune. Op fusion to cut barriers 3–5× (RMSNorm+matmul, fused MoE up/gate+SwiGLU, routing top-k+norm, attn-out reduce merged with MoE input reduce).
3. **Repack-at-load (D4)** into SNB-native layouts: row-interleaved R4 blocks, fp32 scales (no fp16 anywhere), nibbles pre-arranged; optional on-disk repack cache.
4. **Kernels (AVX1 + SSSE3)**
   - TG GEMV: pshufb-LUT 4-bit formats (MXFP4 native for DSV4 experts = exact int8, IQ4_NL/XS, Q4_0/K) with unsigned-offset LUT + bsum correction; Q5/Q6/Q8 paths; multi-row, hadd-free.
   - PP GEMM: dequant into unsigned U4S/U6S intermediate with int16 scales, chained `paddw`, `pmaddwd` scales (12.7 MAC/cycle vs 7.1 for Q8×Q8); multi-column A reuse (ik `mul_mat_NxM` idea).
   - Attention: MLA/CSA as heads-as-columns GEMM, flash-style online softmax in fp32, KV bf16/Q8_0, sparse indexer kernel (DSV4 top-512, GLM DSA).
   - fp16 eliminated from hot paths (no F16C): convert at load.
5. **Autotune (D6)** — quick (~5 min) on first start, `--tune deep` (30–60 min); measures per-node read BW, hop latency matrix, barrier cost, kernel variants (rows/cols blocking, HT, prefetch distance, threads/node), writes a profile JSON that the engine loads.
6. **Decoding tricks (lossless)** — native MTP / DSpark drafter shallow (n=1–2, adaptive), prompt-lookup / suffix drafting, prefix KV cache persistence in RAM.
7. **Field kit (D12/D18/D19)** — `kit/run.sh` on Debian/Ubuntu: preflight (`lscpu`, `numactl -H`, `dmidecode -t 17`, BIOS/kernel checks: numa_balancing, THP, governor, C-states) → apt deps → build `-march=sandybridge` → ISA scan → correctness tests → quick tune → bench (tiny model + real model if present) → `report/` folder + `REPORT.md` ready to paste into a GitHub issue/PR.

## 3. Milestones

| M | Content | Exit criteria (all checkable without the box) |
|---|---|---|
| **M0 Setup** (now) | repo = mainline 39e0748 minus GPU; toolchains on PCAlina (MSVC+SDE), PBJLEUE WSL (gcc/clang + qemu, fake NUMA), Athlon (QEMU oracle, uiCA); CI-less gate scripts | `scripts/gate.sh` runs build + snb_scan + tests under oracle on PCAlina & WSL |
| **M1 Runs correctly on target** (D13) | AVX1-clean build; baseline perf model; NUMA-aware load (replicate + shard, mbind); hierarchical barrier; first TG kernels (MXFP4, Q4_0/IQ4, Q8_0) + fp16-free paths; quick autotune; field kit v1; Engram MXFP8 bug fixed; DSV4.1 Flash + GLM-5.3 + Llama/Qwen tiny models pass KLD gate | gate green; KLD ≤ ref tolerance; uiCA/mca budgets met; kit dry-run in WSL (fake 4 nodes) and QEMU SNB |
| **M2 Fast TG** | per-node expert execution, fused MoE, fusion pass, reduce optimization, K-quant/Q5/Q6 kernels, attention kernel, deep autotune | modelled ≥70% of BW roofline per node; barrier count/token ↓3× |
| **M3 Fast PP + context** | U4S/U6S GEMM, multi-col reuse, MLA/CSA flash attention at 128–256K, sparse indexer kernel | modelled PP ≥2× M1 |
| **M4 Decoding wins** | MTP/DSpark spec, prompt lookup, prefix cache, 1–3 stream batching | lossless verified (bit-identical greedy) |
| **M5 Field loop** | server-owner runs, issues filed → retune budgets from real numbers | first real report ingested |

## 4. Testing without the box

- **ISA oracle:** SDE `-snb` (PCAlina, Intel i5-12400F) and `qemu-x86_64 -cpu SandyBridge` (Athlon, WSL). `-cpu` mandatory. Plus static scan `docs/toolchain/snb_scan.py` (rejects AVX2/FMA/F16C/BMI/LZCNT…).
- **Correctness:** each kernel vs scalar reference (bit-exact where integer, ulp bound where float); `test-backend-ops` CPU; end-to-end KLD + top-1 agreement vs mainline reference path on tiny models (<1–4B; same-arch random-weight tiny DSV4.1/GLM-5.3 GGUFs generated by script).
- **Performance (modelled):** uiCA `-arch SNB` (primary), llvm-mca `-mcpu=sandybridge`; p0-uops/weight budget; roofline per op from bytes/token. Dev-HW timing only for A/B of the same kernel.
- **NUMA paths:** WSL/Linux `numa=fake=4` or QEMU `-numa` with 4 nodes for placement/binding logic; correctness only.

## 5. Work breakdown for DeepSeek lanes (each = spec + oracle)

Wave A (M0/M1, ~6 lanes):
1. Gate scripts: `scripts/gate.{sh,ps1}` (build SNB flags, scan, tests under SDE/QEMU).
2. Baseline perf model: per-op bytes/flops/token for DSV4.1 Flash + GLM-5.3 from GGUF metadata (`tools/costmodel.py`).
3. Tiny same-arch model generator (random weights, DSV4.1 / GLM-5.3 / MLA) + KLD harness.
4. fp16-free audit: find every fp16 conversion in CPU hot paths; replace by load-time convert (oracle: tests + scan + mca).
5. Engram MXFP8 misread fix (oracle: dequant equality vs reference decoder).
6. Topology probe + autotune skeleton (profile JSON schema, BW/latency microbench).

Wave B (M1/M2, ramp to 15–20 lanes): hierarchical barrier · NUMA placement planner · mbind loader · repack layouts (one lane per format) · TG kernels (MXFP4, IQ4_NL/XS, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 — one lane each) · fused MoE up/gate · fusion passes · field kit · server tweaks (OpenAI, KV Q8 default).

Wave C (M3/M4): GEMM U4S/U6S · attention/MLA/CSA · sparse indexer · MTP · prompt lookup · prefix cache · quant recipe solver (bytes/token vs KLD).

Each task file lives in `docs/tasks/NNN-<slug>.md`: goal, files, oracle commands, budget (uiCA cycles or bytes), done-definition. Lanes work in their own worktree/branch, open a PR; gate + Opus review → auto-merge (D22).

## 6. Orchestration

- Orchestrator: Claude Opus 5.5 (high) — writes task specs, reviews PRs, keeps PLAN/STATUS current.
- Workers: Pi / DeepSeek V4.1 Flash, thinking max, on PCAlina (T3), worktrees under the repo.
- PCAlina limits: 12 threads / 16 GB → ≤2 concurrent builds `-j4`; other lanes do analysis/code/review; nobody restarts PCAlina.
- Linux-only steps → PBJLEUE WSL (start/stop per task, clean up); ISA oracle backup → Athlon.
- Status file `docs/STATUS.md` updated per merge; milestone summary to owner.

## 7. Risks

- Real box numbers differ (DIMM speed, QPI wiring, BIOS) → autotune + kit preflight measure them; budgets in `target-hardware.md` get refreshed from the first report.
- No target access → all perf claims modelled; keep kernels simple and tunable.
- Upstream model fixes needed later (D21) → targeted cherry-picks.
- DeepSeek lanes produce plausible-but-wrong kernels → every merge needs oracle + KLD, never tok/s alone.
