# NUMA placement of the KV cache and the single-copy tensors (task 055)

Task 055 · PLAN §2.1 (D2, D15, D20, D26) · follow-up of #18 (`--numa replicate`, design B) and #29 (experts
row-sharded by node). Marks as in `target-hardware.md`: **[V]** read in the code / tool output, **[I]** estimate.

> **Task 076 (landed with #53's load-time plan):** this policy is now part of the load plan (`docs/research/numa-plan.md`,
> "Final placement policy"). Two details changed against the text below: the Engram table goes to `CPU_NUMA_ROWS`
> because the load plan prefers it there (not because it exceeds `GGML_NUMA_REPL_MAX_MIB`; the cap is only an
> explicit A/B override now), and `token_embd` / `output` are single-copy interleaved (#53), not ×4 replicas.
> The lazy rule is #53's: under `--numa replicate` every weight is resident, `--lazy-mode on` → warning + resident.

## 0. TL;DR

* Before this task, `--numa replicate` placed the weights (dense ×4 replicas, experts as node row ranges), but the
  **KV caches**, the **DSV4.1 Engram table** and the norms/biases stayed where first touch put them. The KV
  cache is cleared by the main thread at context creation, so all of it ends up on **one node**, and 3 of 4 nodes
  read every attention step across QPI. The 203 GB Engram table ×1 on one node does not even fit next to
  that node's share of the model (§3).
* **KV caches: replicate per node** (`CPU_NUMA_KV`), on by default inside `--numa replicate`
  (`GGML_NUMA_REPL_KV=0` turns it off). Every compute thread reads its node's copy, whatever the FA/indexer work
  split is, so it is local for today's head split **and** for task 041's KV-range split without any coupling;
  `SET_ROWS` (the only graph write on the decode path) writes the row into every copy. Logits stay
  **byte-identical** (the copies are byte-identical, only the read address changes). Cost: KV RAM ×4 (GLM-5.3
  128K q8_0: 6.2 GB → 25 GB total of 973 GB; the planner #22 already reserves a full KV copy per node) and the
  write ×4 (GLM-5.3 143 KB/token remote, ≈ 0.03 ms).
* **Engram table: row-shard by node** (`CPU_NUMA_ROWS`, the #22 plan): standard layout, node k's contiguous rows
  `mbind`-ed to node k, `GET_ROWS` fetches each row on a thread of the node that holds it (byte-identical).
  50.7 GB per node instead of 203 GB on one. Under `--numa replicate` the auto lazy mode keeps the table resident
  (so it can be placed); `--lazy-mode on` still reads it from disk.
* **Embeddings / output head / mHC / Engram `wkv` / all other matmul weights**: already replicated by #18 (they are
  `MUL_MAT`/`GET_ROWS` weights ≤ 4 GiB). Norms, biases, `attn_sinks`, `hc_*_base/scale`: x1, ≈ 1 MB per token in
  total, L3-resident after the first layer — not worth a placement (§4).
* Modelled effect (cost model v2, `rows` placement, hier barrier, `python tools/costmodel.py --kv-placement`):
  DSV4.1 d26 128K sparse 8.73 → 8.84 t/s; GLM-5.3 q4k 128K sparse **4.39 → 4.88 t/s (+11 %)**; dense-KV fallback
  (indexer off / short-circuit) DSV4.1 128K 2.94 → 6.92 t/s, GLM-5.3 128K 1.74 → 3.95 t/s.

## 1. What is single-copy under `--numa replicate` (before this task)

| tensor / buffer | DSV4.1 d26 | GLM-5.3 q4k | placement before | after (this PR) |
|---|---:|---:|---|---|
| dense matmul weights (attn, shared expert, router, head, mHC `hc_*_fn`, indexer, Engram `wkv`) | 9.6 GB | 12.2 GB | ×4 replicas (#18) | unchanged |
| `token_embd` (`GET_ROWS`) | ≈ 1 GB | ≈ 1.6 GB | ×4 replicas (#18, ≤ 4 GiB) | unchanged |
| routed experts | 288.8 GB | 407.7 GB | node rows (#29) | unchanged |
| **Engram table** `per_layer_token_embd` (MXFP8, `GET_ROWS`) | **202.8 GB** | – | x1 (> `GGML_NUMA_REPL_MAX_MIB`), lazy mmap by default | **row-sharded by node** |
| **KV caches** (DSV4.1: raw SWA ring, CSA/HCA compressed, lightning-indexer K, compressor state; GLM: MLA latent + DSA indexer K) | 0.12 GB at 128K | 6.24 GB at 128K (q8_0) | x1, first touch = main thread's node | **×N replicas** |
| norms, biases, `attn_sinks`, `hc_*_base/scale`, `ffn_exp_probs_b` | ≈ 1 MB | ≈ 2 MB | x1 | unchanged (§4) |

## 2. KV cache: decision

### 2.1 Options (per token, `tools/costmodel.py --kv-placement`)

Reads per token = KV rows the attention reads + the indexer's scan of the indexer K cache (cost model `kv_bytes`).
The TG models (v1 `expert_rows`, v2 `rows`) already **assume** these reads are local and balanced
(`(D + K)/N` per node); the table replaces that term by each placement's time.

| model | ctx | KV path | reads/token | cache | x1 (today) | interleave | **replicate** | kv_range (worst skew) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| DSV4.1 d26 | 8K | sparse | 11.0 MB | 0.01 GB | 8.80 t/s | 8.82 | **8.85** | 8.83 |
| DSV4.1 d26 | 128K | sparse | 26.3 MB | 0.12 GB | 8.73 | 8.77 | **8.84** | 8.82 |
| DSV4.1 d26 | 128K | dense | 3.80 GB | 0.12 GB | 2.94 | 3.64 | **6.92** | 6.92 |
| GLM-5.3 q4k | 8K | sparse | 114 MB | 0.39 GB | 4.80 | 4.85 | **4.94** | 4.89 |
| GLM-5.3 q4k | 128K | sparse | 444 MB | 6.24 GB | 4.39 | 4.54 | **4.88** | 4.82 |
| GLM-5.3 q4k | 128K | dense | 6.24 GB | 6.24 GB | 1.74 | 2.14 | **3.95** | 3.95 |

KV ms/token (same rows): GLM-5.3 128K sparse x1 26.7 ms, interleave 18.9, replicate 3.7, kv_range 6.0;
DSV4.1 128K dense x1 228 ms, replicate 31.6. Full table with notes: `python tools/costmodel.py --kv-placement`.

Model per placement (N = 4 nodes, 30 GB/s local per node, 12.5 GB/s per serving node, 4.4 GB/s one-hop per 8
reader threads, `tools/costmodel/target.json`):

* **x1**: one node's DRAM serves every reader: `max(K/30, K·3/4 / 12.5)` — the serving node's links are the
  bottleneck, not its DRAM.
* **interleave** (`numactl --interleave=all`): `max(K/4/30, K/4·3/4 / 4.4)` — the one-hop remote share dominates.
* **replicate**: `K/4/30` + remote writes of the other copies `W·3 / 4.4` (W = KV bytes written per token:
  DSV4.1 890 B, GLM-5.3 47.6 KB at q8_0).
* **kv_range** (positions split by node, each node's threads read only their positions): the indexer scan is
  balanced, but the *selected* rows of the sparse path (DSA top-2048, CSA top-k, the SWA ring) follow recency, so
  the newest node holds most of them; worst case all selected rows on one node (skew 4). Dense path: balanced.

### 2.2 Why replicate (and not kv_range / interleave)

1. **Fastest** in every row: reads are local and balanced for any work split. kv_range only ties on the dense path
   and loses on the sparse one (the default at 128K) by the selection skew.
2. **Decoupled from the FA work split.** kv_range needs the FA decode/prefill and the indexer to split by node
   position ranges — exactly what lane 041 is changing (KV-range split with an LSE merge) — and the sparse paths
   (`kv_rows`, `flash_attn_ext_rows`) would need a node-aware split of the *selected* rows. With replicas, node k's
   threads read node k's copy at whatever rows they are given: today's head-block split (#28), 041's KV-range
   split and #39's prefill split all read locally with no further change. The coordination with 041 reduces to
   "read K/V through `ggml_cpu_src_data`", which this PR does in every FA path (heads-as-columns, per-head,
   split-KV, tiled, SNB prefill, kv_rows) and the lightning indexer; 041's new kernel only has to keep using
   `k_src`/`v_src` (the hoisted pointers) instead of `k->data`.
3. **Bit-identical.** Replicas are byte-identical; logits do not change (verified §6). kv_range would merge
   partials per node, changing the summation order (KLD-bounded at best).
4. **RAM is affordable** (D20): GLM-5.3 128K q8_0 6.24 GB/node (25 GB total, 2.6 % of the box); at 256K 12.5 GB/node.
   The placement planner (#12/#22) already reserves a full KV copy per node (`kv_replicated`), so no plan changes.
   DSV4.1's cache is ≤ 0.25 GB at 256K.
5. **Writes are cheap**: one token writes W bytes per layer; ×4 is 143 KB/token remote for GLM-5.3 (0.03 ms at
   4.4 GB/s), 2.7 KB for DSV4.1. Prefill (ubatch 512, GLM) writes ≈ 73 MB/ubatch remote, < 1 % of the ubatch.

### 2.3 Implementation

* `CPU_NUMA_KV` buffer type (`numa-repl.cpp`): the `CPU_NUMA_REPL` buffer implementation (one byte-identical
  replica per node, `mbind` per node on Linux, fake-node mode elsewhere; `tensor->data` = replica 0; host
  `set`/`memset`/`clear`/`cpy` write every replica), registered as a CPU extra buffer type so the backend accepts
  it, never offered to weights (its `supports_op` refuses the loader's context-less probe buffer).
* llama: `llama_kv_cache` and `llama_dsv4_comp_state` take `llama_numa_kv_buft(buft)` instead of the plain CPU
  buffer type (`llama-impl.cpp`, via the backend's proc address, so `GGML_BACKEND_DL` still works). This covers
  every attention cache class built on `llama_kv_cache`: standard/SWA/iSWA, DSA (GLM indexer cache), MSA, the
  four DSV4 caches (raw SWA ring, CSA, HCA, lightning indexer). Recurrent state (`llama-memory-recurrent`) stays x1
  (no target model uses it).
* **Graph writes.** `SET_ROWS` (`ops.cpp`) converts the row into replica 0 and copies the finished bytes to the
  other replicas (same thread, so the replicas stay byte-identical). Any other op whose destination is a replica
  buffer (K-shift `ROPE` in place, `CPY` into a cache view, …) is **mirrored** after it ran: the compute loop
  (`ggml-cpu.c`) calls `ggml_cpu_numa_repl_after_node` for every node when replication is on; for a node writing
  a replica buffer (other than `SET_ROWS`/views) all threads wait at one extra barrier and then copy replica 0's
  bytes of that view to the other replicas, rows split over threads. Decode graphs have no such node (only
  `SET_ROWS` writes the caches), so the barrier count is unchanged; `GGML_NUMA_KV_DEBUG=1` logs which ops read and
  write replica tensors (once per op type).
* **Reads.** Every FA path reads K/V through `ggml_cpu_src_data(params, k|v)` (hoisted `k_src`/`v_src`), the
  lightning indexer reads its K cache the same way; `MUL_MAT`/`GET_ROWS` with a cache view as `src0` (non-FA
  attention, DSA gathers) were already routed (#18). Every other op sees replica 0 (correct, possibly remote).

## 3. Engram table: row-shard by node

| | x1 (first touch / lazy mmap) | interleave | **row-shard (this PR)** | replicate |
|---|---|---|---|---|
| RAM per node | 202.8 GB on one node → that node needs 9.6 + 72.2 + 202.8 = **284.6 GB > 243 GB budget** | 50.7 GB | **50.7 GB** | 202.8 GB on every node (does not fit, #22) |
| reads per token (384 rows × 256 B = 98 KB) | 3/4 remote | 3/4 remote | **all local** | local |

Time is not the issue (98 KB/token is < 0.1 ms even remote, latency-bound random 256 B rows); **fitting** is — the
#22 plan (`shard-rows`) is the only feasible one. Implementation: `CPU_NUMA_ROWS` buffer type, registered after
`CPU_NUMA_REPL` in the probe order. Which tables it gets (task 076): the load plan (#53) prefers `shard-rows` for
the Engram/PLE table (`llama_numa_load_preference`), so the loader skips the replica buffer types for it and
`CPU_NUMA_ROWS` takes it; every other `GET_ROWS` table follows #53 (`token_embd` interleaved x1, the rest replicated).
With an explicit `GGML_NUMA_REPL_MAX_MIB` (legacy A/B) it takes the `GET_ROWS` tables above the cap. Standard row layout (any op may read it), node k's rows `[r0_k, r1_k)` are
one contiguous byte range with page-aligned boundaries (`ggml_cpu_numa_rows_part`: boundaries rounded to a whole
number of pages of rows), `mbind`-ed to node k in `init_tensor` before the loader writes it. `GET_ROWS`
(`ggml_get_rows_loop`, all four row kernels): with a row-sharded `src0` every thread walks the indices in the same
order and fetches the rows of its node (threads of one node take every n-th such index), so each output row is
still produced by exactly one thread with the same conversion → byte-identical.
`GGML_NUMA_ROWS=0` restores the x1 plain buffer.

Lazy reading (`--lazy-mode auto`, the default, reads tensors > 4 GiB marked by the arch from the mmap on demand)
would keep the table in the page cache wherever the faulting thread runs, outside any placement. Under
`--numa replicate` every weight is therefore resident (task 076 keeps #53's single rule: lazy loading is turned
off, `--lazy-mode on` only logs a warning). A failed `mbind` of a node range on a real multi-node box fails the
load (same rule as #53 for replicas and expert shards), so the plan's per-node charge always holds.

## 4. The remaining x1 tensors

Norm weights (`attn_norm`, `ffn_norm`, `*_a_norm`, `kv_norm`, …), biases, `attn_sinks`, `hc_*_base/scale`,
`ffn_exp_probs_b`: DSV4.1 ≈ 40 layers × (≈ 6 vectors × 4096–16384 fp32) ≈ 1 MB per token in total, read as
`src1`/`src2` of element-wise ops. They are read by every thread of every node each token, so after the first
touch per token they sit in each socket's L3 (20 MB); the DRAM traffic is ≤ 1 MB/token remote ≈ 0.1 ms
worst case — not worth a routing hook in every element-wise op. Follow-up only if the field profile (#36) shows it.

## 5. Interplay with other lanes

* **041 (FA decode KV split)**: no ordering constraint. 041 changes which rows a thread reads, replicas make any
  split local. If 041's kernel adds new `k->data` / `v->data` reads it must use `k_src` / `v_src` (or
  `ggml_cpu_src_data`) — called out in the PR; the bit-identity check below would catch a miss only in the
  replica-0 sense (results stay correct, the reads just turn remote).
* **040 (repack × NUMA buffers)**: independent (weights only); KV/rows buffers never hold repacked layouts.
* **Placement planner (#12/#22) and load plan (#53, task 076)**: the load plan reserves one full KV copy per node
  (= what `CPU_NUMA_KV` allocates; at context creation the exact bytes of one copy are measured without allocating
  and the per-node check is repeated before the caches are allocated: `KV actual=… : fits` or a refusal), charges
  the Engram table its node row ranges (`ggml_backend_cpu_numa_rows_alloc_size`) and shows both in
  `--numa-plan-dry-run` (`engram-rows=`, `kv=`).

## 6. Verification

See the PR body for the exact commands and outputs:

* `tests/test-numa-kv.cpp` (fake nodes, PCAlina native + SDE `-snb`, QEMU SandyBridge 4 fake nodes on the Athlon,
  native Linux mbind run on the Athlon): `SET_ROWS` into replicated f32/f16/bf16/q8_0 caches = plain cache on every
  replica; mirror of `CPY`/in-place `SCALE` into cache views; host writes; FA (q8_0 heads-as-columns MQA/GQA,
  sparse `kv_rows`, f16 split-KV, f16 per-head, f32 tiled prefill, SNB prefill with V a view of K) and the
  lightning indexer bit-identical to the plain cache, **poison proof**: zeroing replica 0 or replica 1 each changes
  the output, and for the row-split paths the two changed sets are disjoint (every output was computed from
  exactly one node's copy); `GET_ROWS` on row-sharded f32/f16/bf16/q8_0/mxfp8 tables
  bit-identical, every fetched row read by a thread of its node, every index fetched once.
* Logits (`llama-perplexity --kl-divergence-base`) byte-identical flag off vs `--numa replicate` (KV replicas on;
  and with `GGML_NUMA_REPL_MAX_MIB=0` to force every `GET_ROWS` table, incl. the tiny Engram table, into
  `CPU_NUMA_ROWS`) for tiny DSV4.1 / GLM-DSA / DeepSeek2 / Llama.
* `numa_maps` on the Athlon (real mode): `bind:0` mappings for the KV replicas and the row-sharded table.
