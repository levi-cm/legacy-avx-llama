# NUMA execution architecture: meta backend (A) vs in-backend replicas (B)

Task 015 · PLAN §2.1 (D13, D15, D20) · status: **decision B**, prototype `--numa replicate` merged
behind an opt-in flag (this PR). Line numbers are at `main` 81170d3 unless marked "branch".
Marks as in `target-hardware.md`: **[V]** read in the code / tool output, **[I]** estimate.

## 0. TL;DR

* **Decision: B (one CPU backend, one threadpool, per-node data placement).** A is not viable on CPU
  without building a new asynchronous CPU backend first: the CPU backend's `graph_compute` blocks
  (`ggml-cpu.cpp:170-190`, `.async = false` `:396`, no `synchronize` `:201`) and the meta backend
  launches the per-device subgraphs one after another (`ggml-backend-meta.cpp:2690-2697`), so four
  CPU devices would run **serially**: ≈ 1 node of bandwidth for the whole token (≈ 2.3 t/s on DSV4.1
  at D26, below today's interleaved 5.2 t/s). [V code, I number]
* B adds **zero** synchronisation (same graph, same ~4 005 barriers/token as today) and is
  **bit-exact by construction**: replicas are byte-identical, only the address a thread reads from
  changes. Verified: logits byte-identical flag-on vs flag-off on 9 models (tiny DSV4.1, GLM-DSA,
  DeepSeek2, Qwen3-MoE, Llama, SmolLM2-135M), batch 1 and 128, natively and under SDE `-snb`.
* The thing A really has over B — cheap in-socket barriers — is worth ≤ 2 % of token time once the
  hierarchical barrier (task 009) lands (§3.3), and A pays for it with 2 all-reduces/layer, ~80
  subgraph launches/token and non-bit-exact partial sums.
* **M2 path stays inside B**: experts get *node-partitioned rows* (each node holds and computes 1/N of
  the rows of every expert, x1 RAM, no expert imbalance, no reduce) with a node-aware static work
  split in `mul_mat`/`mul_mat_id`. That reaches the cost model's `ideal`/`replicate` bytes
  (DSV4.1 9.3 t/s) without A's all-reduces and without x4 expert RAM. §5.
* This PR: dense weights replicated per node (`CPU_NUMA_REPL` buffer type, mbind per node on Linux,
  fake-node mode for dev hosts), experts x1. Modelled DSV4.1 D26 TG: **5.2 → 6.8–9.3 t/s** memory-only
  (no-overlap … overlap bound), **5.1 → 6.6–8.9 t/s** with the v2 sync term (hierarchical barrier);
  cross-socket weight bytes **9.63 → 3.38 GB/token**. §6.

## 1. Inputs

| quantity (DSV4.1, D26 profile, ctx 128K, sparse KV) | value | source |
|---|---:|---|
| bytes read per token (weights + KV + Engram rows) | 12.85 GB | `python tools/costmodel.py --model dsv41 --profile d26` |
| of which routed experts (top-6 of 384) | 4.51 GB | same |
| of which dense (attention, shared expert, router, mHC, head, Engram wkv, KV) | 8.34 GB | same |
| weights in RAM (all experts) / Engram table | 298.4 GB / 202.8 GB | same, §5 |
| dense weights in RAM (≈ 298.4 − 288.8 GB experts) | ≈ 9.6 GB | derived: 4.51 GB × 384/6 = 288.8 GB experts |
| per-node usable RAM | 243 GB (256 GB × 95 %, D20) | `tools/costmodel/target.json` |
| graph barriers per token | ≈ 4 005 (3 415 node + 588 src1-pack + 1) | `docs/research/op-inventory.md` §7 |
| barrier cost, flat (mainline) / hierarchical (task 009) | ≈ 5 µs / ≈ 1.25 µs | op-inventory §7, target-hardware §1 |
| local read BW per socket / remote per 8 threads | ≈ 30 GB/s / ≈ 4.4 GB/s | target-hardware §0, §2.2 |

GLM-5.3 (Q4_K profile): 23.5 GB/token, experts 12.74 GB/token, weights 419.9 GB (experts ≈ 407.7 GB,
dense ≈ 12.2 GB), 75 MoE layers, ≈ 5 123 barriers/token.

## 2. Design A — meta backend over one CPU device per NUMA node

What exists (mainline snapshot):

* `ggml-backend-meta.cpp`: a device made of N simple devices; tensors carry a split state
  (`SPLIT_AXIS_0/1`, `MIRRORED`, `PARTIAL`, `:27-40`, `:525-1325`). The graph is cut into one
  subgraph per `PARTIAL` result (`:2441-2470`); after each subgraph the partial results are summed by
  `comm_allreduce` if the device registry provides one (`:2054-2066`, `:2700-2710`), else by
  `allreduce_fallback` (`:2571-2683`): a butterfly of `ceil(log2 N)` steps (`:2038`), each step a
  cross-device `tensor_copy_async` + a one-node `ADD` graph per device.
* `src/llama.cpp:193-200` skips every device whose buffer type is the CPU buffer type ("skipping … for
  tensor parallelism"); the CPU registry exposes exactly one device (`ggml-cpu.cpp:613-614`).
* `llama_meta_device_get_split_state` (`llama-model.cpp:443-1120`) has DSV4 rules (`is_dsv4` `:447`,
  `:597`, `:634`, `:733`, `:976`). Experts are **not** placed by expert id: `ffn_{up,gate}_exps` split on
  axis 1 (rows of every expert), `ffn_down_exps` on axis 0 → `PARTIAL` (`:711-728`). That is TP
  inside every expert: x1 RAM, perfectly balanced, one all-reduce after the MoE block (shared and
  routed partials are merged by the "delayed AllReduce", `:2273-2340`).
* DSV4 KV cache has per-device mirrors for layer split (`llama-kv-cache-dsv4.cpp:1307-1332`).

What A would need on CPU (none of it exists):

1. **Asynchronous CPU backend**: `graph_compute` must return immediately and run on a per-device
   worker; `synchronize`/events must wait. Today `ggml_backend_cpu_graph_compute` calls
   `ggml_graph_compute` synchronously (`ggml-cpu.cpp:170-190`) and the meta backend's loop
   `for subgraph: for device: graph_compute_async(...)` (`ggml-backend-meta.cpp:2690-2697`) therefore
   executes the N devices back to back. **Without this, A is slower than today.**
2. N CPU devices (registry returns 1), each with its own threadpool pinned to one node and a buffer
   type that `mbind`s to that node; `llama.cpp:193-200` must stop skipping them.
3. A shared-memory `comm_allreduce` for CPU (the fallback's copy + ADD graphs each wake a whole
   threadpool for a 20–80 KB vector).
4. Split-state coverage for every DSV4.1 op (mHC `HC_PRE/COMB/POST`, CSA compressor, indexer,
   Engram); mainline has DSV4 rules but nobody runs them on CPU — unverified.

Cost per token (DSV4.1, 40 layers):

| item | A (after 1–4 are built) | note |
|---|---:|---|
| all-reduces | 2 / layer = **80** | attention `wo` + MoE down (delayed merge) [V `:2273`] |
| butterfly steps per all-reduce (N = 4) | 2 | `ceil(log2 4)` [V `:2038`] |
| cross-socket bytes per all-reduce | 4 × 20 KB × 2 steps ≈ 160 KB → 13 MB/token | hidden 5120 fp32 [I] |
| subgraph launches | ≈ 81 subgraphs × 4 devices ≈ **324** threadpool wake-ups | each a fork/join of 8 threads [I] |
| graph barriers | ≈ 4 005 per device, **in-socket** (8 threads) | ≈ 0.3–0.5 µs each [I] |
| numerics | partial sums re-associated | **not bit-exact**, needs KLD bound |
| RAM | dense MIRRORED ×4 (or split), experts ×1 (row split) | ✓ fits |
| weight bytes | all local, balanced | = cost model `replicate` 9.27 t/s |

## 3. Design B — one backend, per-node data placement

### 3.1 How it works (this PR)

* `ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE)` (`--numa replicate`) registers an extra CPU buffer
  type `CPU_NUMA_REPL` after the other extra buffer types (`numa-repl.cpp`, branch), so llama's
  buffer-type list tries repack first and replicas only take plain-layout weights. Its
  buffers hold one **byte-identical replica per node**; `tensor->data` points into replica 0; every
  write (`set/memset/cpy_tensor`, `clear`) goes to all replicas; `is_host = false`, so the model loader
  writes through `set_tensor` (mmap and no-mmap paths, `llama-model-loader.cpp:1918`, `:2008`).
* Compute threads read `src0` of `MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS` through
  `ggml_cpu_src_data(params, t)` (`ggml-cpu-impl.h`, branch): replica of node `ith % n_replicas`.
  That is exactly the pin mapping of `set_numa_thread_affinity` for DISTRIBUTE/REPLICATE
  (`ggml-cpu.c:2344-2350`). Patched read sites: `mul_mat_one_chunk`, both llamafile sgemm calls,
  `mul_mat_id`, the two tiled paths (`tiled.cpp`), the four `get_rows` kernels — 10 lines.
* When the flag is off, `ggml_cpu_numa_repl_n == 0` and `ggml_cpu_src_data` returns `t->data`
  (one load + branch); the buffer type is not registered, so the extra-buffer list llama sees is
  unchanged. Default behaviour is bit-identical by construction.
* Placement policy (llama's weight probe `weight_buft_supported`, `llama-model-loader.cpp:1153-1158`,
  calls `supports_op` with a context-less dummy buffer): replicate `MUL_MAT` and `GET_ROWS` weights;
  `MUL_MAT_ID` (routed experts) only with `GGML_NUMA_REPL_EXPERTS=1`; never a tensor larger than
  `GGML_NUMA_REPL_MAX_MIB` (default 4096: keeps the 203 GB DSV4.1 Engram table x1 when it is not
  lazy). Everything else (norms, biases, experts) stays in the plain CPU buffer.
* Linux real mode: each replica is an anonymous mapping, `MADV_HUGEPAGE`, `mbind(MPOL_BIND, node k)`;
  threads pinned per node. Fake mode (`GGML_NUMA_FAKE_NODES=N`, any OS): N replicas from the normal
  allocator, no mbind, no pinning — the routing (which replica a thread reads) is the same code.

### 3.2 Questions from the spec

| question | answer |
|---|---|
| invasiveness in mul_mat/mul_mat_id work split | none for replicas (any thread may compute any row, it reads its own copy); 10 read sites switched to `ggml_cpu_src_data`. Node-partitioned experts (M2) need a node-aware static split — §5 |
| barrier count | unchanged (no added sync); still ≈ 4 005 cross-socket barriers/token — task 009 (hierarchical) and the fusion list of op-inventory §8 are the levers |
| repack extra buffer (task 008) | 008 (merged, #8) repacks MXFP4 weights to R4 on SNB; the other repack layouts still need AVX2. `CPU_NUMA_REPL` is registered *after* repack, so a weight repack accepts (MXFP4: the D26 routed experts) stays x1 in the repacked layout and only plain-layout weights (Q8_0 dense at D26) are replicated. Replicas of repacked layouts (repack once, copy N times) — follow-up |
| `--numa` first-touch | replicas are bound by mbind, so the loader thread's node does not matter for them; x1 tensors (experts, Engram) still follow the process policy → run with `numactl --interleave=all` until an explicit interleave buffer exists (follow-up) |
| DSV4.1 ops / KV cache | all ops run unchanged (same graph); other ops reading a replicated weight see replica 0 (correct, possibly remote; only norm/mHC-sized tensors). KV cache stays where first-touch puts it (26 MB/token on the sparse path; matters at dense fallback 3.8 GB/token) — follow-up |

### 3.3 Barrier cost A vs B (DSV4.1, per token, token ≈ 106 ms at 120 GB/s)

| | barriers | cost |
|---|---:|---:|
| today / B, flat barrier, 32 threads (v2: 32 × 140 ns) | 4 004 | 17.9 ms |
| B + hierarchical barrier (task 009, 1.25 µs) | 4 004 | 5.0 ms (4.7 %) |
| B + hierarchical + src1 pack reuse (018) + tiny-node fusion | 1 205 | 1.5 ms (1.4 %) |
| A: in-socket barriers (≈ 0.4 µs [I]) + 80 all-reduces (2 steps × (copy ≈ 5 µs + sync 1.25 µs) [I]) + 324 launches (≈ 5 µs [I]) | 4 005 + 80 | ≈ 1.6 + 1.0 + 1.6 ≈ 4.2 ms (≈ 4 %) |

Rows 1–3 are `python tools/costmodel.py --model dsv41 --profile d26` §7 (cost model v2, #10).
A's barrier advantage over B+009 is ≈ 1 ms/token (≈ 1 %) and disappears with node fusion; the
cross-socket activation traffic is similar in both (B: consumers read producers' vectors from
shared memory, ≈ 3/4 of each intermediate crosses QPI; A: explicit 13 MB/token all-reduce copies).

## 4. Comparison

| | A meta backend | **B replicas / node rows** |
|---|---|---|
| works on CPU today | no (serial devices; needs async CPU backend, CPU all-reduce, N CPU devices) | yes (this PR) |
| added syncs/token | +80 all-reduces, +324 subgraph launches | 0 |
| numerics | partial-sum order changes → KLD-bounded | bit-identical |
| RAM/node DSV4.1 D26 (dense ×4, experts ×1, Engram ×1) | ≈ 132 GB | ≈ 132 GB |
| expert bytes local | yes (row split) | this PR: 1/4 (interleaved); M2: yes (node rows) |
| code size | async CPU backend + comm + device split + split-state audit: several kLOC across ggml-cpu, ggml-backend-meta, llama | this PR: numa-repl.cpp ≈ 360 lines (with comments) + 10 read sites + ≈ 30 lines of hooks; M2 ≈ node-aware chunking in 2 kernels + a split buffer type |
| risks | unverified DSV4.1 split rules on CPU; per-op launch overhead in PP; upstream code we do not own | kernel work split must match placement (M2); repack interplay |

## 5. Decision and path to M2

**B.** Reasons: (1) A cannot run the nodes concurrently on CPU without an async backend that does
not exist; (2) B adds no synchronisation, A adds 80 reduces + 324 launches per token for a ≈ 1 %
barrier gain; (3) B is bit-exact, so the KLD gate is trivial; (4) B's code is small and local to
ggml-cpu; (5) the one real A advantage — experts split by rows instead of x4 replicas — is available
inside B too:

* **M2 "node rows"**: a `CPU_NUMA_SPLIT` buffer type stores rows `[k·M/N, (k+1)·M/N)` of every expert
  (and optionally of large dense matmuls) on node k (one mbind region per node, node-major layout),
  `ggml_cpu_src_data` gets a row-range variant, and `mul_mat`/`mul_mat_id` hand node k's threads only
  node k's row range (per-node chunk counters instead of the global `current_chunk`). Output rows
  are complete per thread → **no reduce**, same barriers. Expected: cost model `replicate` bytes
  (3.21 GB/node all local) at x1 expert RAM → DSV4.1 ≈ 9.3 t/s, GLM-5.3 ≈ 5.1 t/s, minus barriers.
* **Experts ×2, least-loaded routing** (cost model v2's recommended target, DSV4.1 7.80 t/s at
  205 GB/node; planner v2 = task 024) is also a B executor feature: each expert's rows live on its 2
  holder nodes, and the `mul_mat_id` dispatch gives each (token, expert) to the less-loaded holder's
  threads. Node rows (x1 RAM, no imbalance) and ×2 least-loaded are alternatives for the same kernel
  hook (node-aware expert dispatch); the M2 lane should take whichever measures better per D25/D12.
* Planner (task 010, merged #12, `src/llama-numa-plan.h`) → executor mapping:
  `LLAMA_NUMA_PLACE_REPLICATE` → `CPU_NUMA_REPL` (this PR); `LLAMA_NUMA_PLACE_SHARD_EXPERTS` → x1
  today (plain CPU buffer), node-owned experts in M2 (`expert_owner[]` gives the node);
  `LLAMA_NUMA_PLACE_SHARD_ROWS` → node-row buffer (M2, `first_row[]`/`n_rows[]`);
  `LLAMA_NUMA_PLACE_INTERLEAVE` → plain CPU buffer under an interleave policy. The planner is not yet
  called from model load; until it is, this PR's placement is the env policy in §3.1 (it equals the
  planner's default for DSV4.1 D26: hot tensors replicated, experts and Engram x1).
* Note for cost model v2: its sync section assumes "the per-node worker-group design of task 015
  replaces these 4 000 counts with ≤ layers cross-node reduces" (`costmodel.py` §7 footnote). With
  decision B that is **not** the case: the count stays at ≈ 4 004 and is reduced by task 009
  (hierarchical), 018 (src1 pack reuse) and node fusion; §3.3 shows why per-node worker groups (= A)
  do not pay for themselves.

## 6. Modelled effect (cost model, `--numa ideal,replicate,shard,repl_dense,naive`)

`repl_dense` (new in `tools/costmodel.py`) = this PR's default: dense + KV reads local from the node's
replica, experts x1 on interleaved pages. Node DRAM time counts the node's dense share plus every
read of the expert pages it holds; remote reads are limited per source node like `naive`. The
overlap model takes the max of DRAM and remote time (same as `naive`); the no-overlap bound adds
them.

| DSV4.1 D26 | before: `naive` (today, interleaved ×1) | **after: `repl_dense` (this PR)** | M2: `replicate`/node rows |
|---|---:|---:|---:|
| bytes/node/token | 3.21 GB | 3.21 GB | 3.21 GB |
| cross-socket weight bytes/token | 9.63 GB | **3.38 GB** | ≈ 0 (activations only, MB) |
| graph barriers/token | ≈ 4 005 | ≈ 4 005 | ≈ 4 005 (task 009 / fusion reduce cost) |
| TG t/s (memory model, 2 syncs/layer) | 5.19 | **9.33 (overlap) … 6.82 (no overlap)** | 9.27 |
| TG t/s + v2 sync term, hierarchical (5.0 ms) | 5.06 | **8.91 … 6.60** | 8.86 |
| TG t/s + v2 sync term, flat 32 thr (17.9 ms, mainline barrier) | 4.75 | **7.99 … 6.08** | 7.95 |
| RAM/node | ≈ 125 GB | ≈ 132 GB | ≈ 132 GB |

| GLM-5.3 Q4_K | `naive` | **`repl_dense`** | `replicate`/node rows |
|---|---:|---:|---:|
| cross-socket weight bytes/token | 17.65 GB | **9.56 GB** | ≈ 0 |
| TG t/s (memory model) | 2.83 | **5.10 (overlap) … 3.25 (no overlap)** | 5.05 |
| TG t/s + v2 sync, hierarchical (6.4 ms) / flat 32 thr (22.9 ms) | 2.78 / 2.66 | **4.94–3.18 / 4.57–3.02** | 4.89 / 4.53 |
| RAM/node (dense ≈ 12.2 GB ×4, experts 407.7 GB ×1) | ≈ 105 GB | ≈ 114 GB | ≈ 114 GB |

Experts ×4 (`GGML_NUMA_REPL_EXPERTS=1`) does not fit either model on the target (DSV4.1: 9.6 +
288.8 + 50.7 ≈ 349 GB/node; GLM-5.3: ≈ 420 GB/node; usable 243 GB) — it is for small models and tests.
The barrier count is identical in all B variants (≈ 4 004 DSV4.1 / 5 120 GLM per token); the "+ v2
sync term" rows add `barriers × cost` to the memory time (v2 convention: a barrier serialises, no
overlap). Task 009 (hierarchical barrier) is the companion to this one.

## 7. Verification (this PR)

* `tests/test-numa-repl.cpp`: per type (F32, Q8_0, Q4_0, Q4_K, IQ4_NL, MXFP4) × op (MUL_MAT batch 1
  and 8, GET_ROWS 1024 rows, MUL_MAT_ID): replicas equal the source bytes at distinct addresses;
  result bit-identical to a plain-buffer copy; **routing proof** — zeroing replica 1 changes exactly
  the output values computed by node-1 threads (e.g. 128 of 256 for a 256-row GEMV on 2 threads),
  restoring it gives bit-identical output again. Native and SDE `-snb`: 24/24.
* `llama-perplexity --kl-divergence-base` logits, flag off vs `--numa replicate` (2 fake nodes,
  `-t 2`) and vs `+ GGML_NUMA_REPL_EXPERTS=1`: byte-identical files for tiny DSV4.1 (Q8_0, MXFP4-MoE,
  Q4_K), GLM-DSA (Q4_0, IQ4_NL, Q4_K), Qwen3-MoE (MXFP4), Llama (Q8_0), DeepSeek2 (F32), SmolLM2-135M
  Q8_0, at ubatch 128 and 1; two of them also under SDE `-snb`.
* Linux / QEMU SandyBridge on the Athlon: see the PR body (mbind path on its single node, 4 fake
  nodes × 1 thread).

## 8. Follow-ups

1. M2 node-rows split buffer + node-aware static work split in `mul_mat_id`/`mul_mat` (§5).
2. Call the merged planner (#12) at model load (tensor list from the loader, node sizes from the
   snb-tune profile or sysfs) and install its per-tensor decision as the replica filter, replacing
   the env policy; consume planner v2 (024) holder lists for experts ×2 + least-loaded dispatch.
3. Explicit interleave (or node-row) placement for x1 tensors instead of relying on
   `numactl --interleave=all`; KV-cache placement (positions per node, SWA ring replicated).
   **Done in task 055** (`docs/research/kv-placement.md`): KV caches replicated per node (`CPU_NUMA_KV`), the
   Engram table row-sharded by node (`CPU_NUMA_ROWS`).
4. Replicas of repacked layouts once task 008 adds SNB repack types.
5. Per-node budget check before allocating replicas (fail early with a plan, not an OOM).
6. Thread→node mapping assumes `ith % n`; threadpools with explicit CPU masks (`--cpu-mask`) bypass
   the pinning — derive the node from the actual affinity (getcpu at graph start).

## 9. M2 implementation: routed experts row-sharded by node (task 032)

What §5 called "node rows", as built (branch `task/032-expert-row-shard`):

* **Placement.** `--numa replicate` now also registers `CPU_NUMA_SHARD` (`numa-repl.cpp`), *first* in the
  extra buffer list, so llama's weight probe offers it before `CPU_REPACK`. It takes `MUL_MAT_ID` weights
  (all routed `*_exps.weight`) unless `GGML_NUMA_REPL_EXPERTS=1` (replicas) or `GGML_NUMA_SHARD_EXPERTS=0`
  (task 015 behaviour, experts x1 plain). No new CLI flag: sharding is the M2 default *inside* the opt-in
  `replicate` mode, the env switch is the escape hatch for A/B runs. Dense weights keep the #18 replicas,
  the Engram table stays x1 (size cap), KV/norms are untouched.
* **Layout.** Node k holds rows `R_k = [r0_k, r1_k)` of every expert, inner boundaries multiples of 64 rows
  (the largest kernel row unit: tiled MMID 64, MXFP4 R4 4). Inside one tensor the storage is node-major:
  part k = `R_k` of expert 0, expert 1, … (standard row bytes), each part starts at a page offset from
  `tensor->data` (`ggml_cpu_numa_shard_part_offset`, the padding is in `get_alloc_size`). Real Linux mode
  `mbind`s each part to its node in `init_tensor`, before the loader's `set_tensor` touches the pages, i.e. one
  VMA per (tensor, node): DSV4.1 ≈ 40 × 3 × 4 = 480 mappings, far below `vm.max_map_count` (a per-expert
  row-range binding in the standard layout would need 384 × 4 per tensor ≈ 184 k). Repacked layouts are
  kept when the traits opt in (`tensor_traits::numa_shard_ok`, today SNB MXFP4 R4): `set_tensor` repacks one
  expert at a time and distributes its row ranges. `get_tensor` gathers back (repacked bytes for repacked).
* **Dispatch hook** (`ggml-cpu-impl.h`, generic for every `MUL_MAT_ID` kernel that splits rows statically):
  `ggml_cpu_mmid_work_init(params, src0, unit, &w)` gives the thread its row-unit segments and the node part
  each one is read from; `ggml_cpu_mmid_expert_data(params, src0, node, a)` the per-node base of expert `a`
  (row `r` at `base + r·nb01`, so kernels keep their addressing). Default: one segment `units·ith/nth`, the
  split the R4/tiled kernels already used. Sharded, `nth ≥ n`: node `ith % n` (the REPLICATE pinning), split
  among that node's threads. `nth < n`: thread `ith` takes whole nodes `k ≡ ith (mod nth)`. Users: ggml-cpu's
  generic `mul_mat_id` (static node split replaces the per-expert chunk stealing when sharded, so a stolen
  chunk can never be another node's), the tiled K-quant MMID path, the SNB MXFP4 R4 `forward_mul_mat_id` and
  `compute_forward_mmid_glu` (#17: gate and up use the same split, so SwiGLU stays node-local). `down` is the
  same hook on its own rows (n_embd): node k reads the whole SwiGLU vector (written by all nodes before the
  existing barrier) and writes its output rows. No added barrier, no reduce.
* **Bit-identity.** Every output element is one dot product over the full K computed by exactly one thread
  with the same kernel (vec_dot per row; R4 gemv per 4-row group; tiled 64-row windows that never straddle a
  node boundary) and the same activation packing; GLU is element-wise. Only *which thread* computes a row
  changes, so outputs are bit-identical (verified: `test-numa-shard`, logits of tiny models, see the PR).
* **Cost model.** `expert_rows` (v1) / `rows` (v2 grid): DSV4.1 d26 8.84 t/s (hier barrier, 133 GB/node) vs
  7.80 t/s for x2 least-loaded (205 GB/node); GLM-5.3 q4k 4.88 vs 4.16 t/s (`tools/costmodel/README.md`).
* **Not done here** (follow-ups in the PR): planner integration (`LLAMA_NUMA_PLACE_SHARD_ROWS` → this buffer),
  KV-cache placement, hot-expert caching, Q8_0/Q4_K repack kernels opting in (`numa_shard_ok`, lanes 020/025),
  chunk stealing inside a node, `--cpu-mask` threadpools (thread→node from the actual affinity).

## 10. Repacked layouts + placement (task 040)

The "replicas of repacked layouts" follow-up (§8 item 4) and §9's "Q8_0/Q4_K repack kernels opting in" are done by a
generic layout x placement mechanism: `CPU_NUMA_REPL_PACKED` (per-node copies of the repacked bytes, offered before the
repack buffer types) and `CPU_NUMA_SHARD` find a weight's layout through `extra_buffer_type::layout_traits` and store it
when the traits are NUMA-aware (`numa_repl_ok` / `numa_shard_ok`). See `docs/research/numa-repack-design.md`.
