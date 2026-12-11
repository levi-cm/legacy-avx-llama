# NUMA placement plan: replicate vs shard vs interleave

Status: v2 (task 024, extends the merged v1 of task 010). Code: `src/llama-numa-plan.{h,cpp}`
(pure planner), tool `tools/numa-plan/` (`llama-numa-plan`), tests `tests/test-numa-plan.cpp`.
v2 adds **expert replication x r** with **least-loaded routing** and the per-layer `E[max]` the
executor needs (§7). Consumed next by the mbind loader and the per-node executor (task 015); this
document defines what they can assume.

Everything here is **arithmetic over the model shapes in `models.md` and the machine numbers in
`target-hardware.md`**, not a measurement. Numbers are decimal (GB = 10^9 B) unless a line says GiB.

---

## 1. What the planner decides

Input: the model's tensor list (name, type, shape, bytes — read from a GGUF header, no tensor data)
and a machine profile (`llama-snb-tune` profile JSON schema v1: nodes, per-node RAM, distance and
bandwidth matrices). Output: for **every tensor** one placement, plus per-node byte totals and the
modelled token-generation traffic per node and across QPI.

| placement | meaning | copies | used for |
|---|---|---|---|
| `replicate` | a full copy on every node; every node reads its own rows | N | attention, shared expert, router/gate, norms, embeddings, head, mHC, indexer, Engram wkv |
| `shard-experts` | routed experts split across nodes, each expert entirely on `r` holder nodes (v2: `1 <= r <= N`) | 1..N | `*_exps.weight` |
| `shard-rows` | contiguous row ranges per node | 1 | the Engram n-gram table (`per_layer_token_embd.weight`) |
| `interleave` | rows striped over all nodes, no owner | 1 | fallback when even `bytes / N` does not fit |

The planner never touches memory and takes no syscalls; it is a pure function
`tensor list + profile → plan` so that the loader (mbind/first-touch) and the tests can both use it.
Replication is **not** about giving every node a private full model: each node reads its own row
share of each replicated tensor, so a replicated tensor costs `bytes/N` of local read per node and
one partial-sum reduce across QPI.

## 2. Tensor classes

Classification is by GGUF name (+ shape), verified against the names the `deepseek41` and `glm-dsa`
arch implementations create, and against the real headers of `.dev/models/tiny/tiny-{deepseek41,
glm-dsa}-f32.gguf`:

| class | GGUF names | notes |
|---|---|---|
| `expert` | `blk.N.ffn_gate_exps.weight`, `blk.N.ffn_up_exps.weight`, `blk.N.ffn_down_exps.weight` | 3-D `[n_embd, n_ff_exp, n_expert]`; one expert is a contiguous `bytes / n_expert` slice, so a shard needs no repacking of the file layout |
| `engram-table` | `per_layer_token_embd.weight` | 2-D `[ple_head_dim, n_rows]`, 256 B rows, 786.4M rows (2 tables of 384.0M), 201.3 GB at FP8 |
| `hot` | everything else: `token_embd`, `output`, `*_norm`, `attn_q_a/q_b/kv/output_a/output_b`, `attn_compressor_*`, `indexer.*`, `hc_*`, `ffn_gate_inp`, `ffn_exp_probs_b*`, `ffn_{gate,up,down}_shexp`, `engram_kv`, `engram_gate`, `attn_sinks` | every token touches these; `token_embd` is a lookup (`1` row/token, not the table) |

Explicit non-matches, to stay safe instead of clever: `*_chexps.weight` (other architectures),
`blk.N.engram_kv.weight` (a matmul, replicated) and any 3-D tensor whose name does not end in
`_exps.weight` are replicated and produce a warning in the plan, so a new arch shows up in the
tool output instead of being silently striped.

## 3. Budget (D20)

```
budget[node] = mem_bytes[node] * 0.95            # D20: box ~95 % dedicated to the model
             - kv_bytes_per_token * n_ctx        # attention is replicated -> full KV on every node
             - headroom_bytes                    # default 1 GiB per node, --headroom
```

For the target (256 GB/node, `--ctx 131072`):

| | DSV4.1 | GLM-5.3 |
|---|---|---|
| `mem_bytes` per node | 256.0 GB | 256.0 GB |
| 95 % | 243.2 GB | 243.2 GB |
| KV per token (models.md 1.5 / 2.5) | 3,200 B (F16 global KV; 890 B native FP4) | 95.3 KB (MLA latent 576×78 + indexer K 128×21, BF16) |
| KV reservation at 128K | 0.42 GB | 12.79 GB |
| headroom | 1.07 GB | 1.07 GB |
| **budget per node** | **241.7 GB (225.1 GiB)** | **229.3 GB (213.6 GiB)** |

The KV is reserved **per node** because the plan replicates attention; a plan that shards attention
(later) sets `kv_replicated = false` and the reservation is split. `--ctx 0` means "no KV
reserved" and the tool prints a note for it. Swapping the KV cache to Q8 (allowed, D8) halves the
GLM reservation; it does not change any placement decision in §6, only the node fill.

## 4. Algorithm

Deterministic, no randomness, no timestamps in the output (the test asserts byte-identical JSON
across runs).

1. **Classify** every tensor (§2), sum `model_bytes`, compute `budget[node]` (§3).
2. **Everything replicated** (default preference, task 010): if `model_bytes <= min(budget)` every
   tensor gets N copies. This is the simplest possible loader/executor, so it is tried first.
3. Otherwise **hot tensors** are replicated largest-first; one that does not fit replicated is
   `interleave`d (`bytes/N` per node) with a warning. Hot tensors are 10–20 GB, so on the target
   this fallback only triggers on the small-machine profile.
4. **Routed experts**, grouped per layer (the three projections of one expert always travel
   together) and assigned by **expected bytes per token**, not by expert count:
   - expected weight of expert `e`: `p_e` = probability that `e` is among the top-k of a token.
     Default prior: uniform `top_k / n_expert` (DSV4.1 6/384, GLM-5.3 8/256). `llama_numa_tensor
     ::expert_prob` takes a measured frequency vector later (hook for instrumented runs, see §10).
   - baseline (v1): longest-processing-time-first, sort experts by `p_e * bytes_e` descending
     (ties: expert index), put each one on the node with the least accumulated expected bytes/token;
     ties are broken by least capacity used, then node index.
   - why the capacity tie-break: with a degenerate prior (all traffic on one expert) every other
     expert has expected weight 0, and a load-only rule would pile them onto one node until it
     overflows.
   - if any expert of a layer cannot be placed, that whole layer's expert group is interleaved and
     the plan warns: the M1 invariant "one expert lives entirely on one node" is gone for that layer.
   - v2 (§7): when `--expert-replicas` > 1 the layer is then *upgraded* to the largest `r` that
     still fits on every node, i.e. each expert gets `r` **holder** nodes; layers that do not fit
     stay at `r = 1` (largest layers first).
5. **Engram table**: replicate if it fits, else `shard-rows` into contiguous ranges
   (`rows/N` each). The plan note and `docs` §6 record the cost: a token reads 48 random 256 B rows,
   so `(N-1)/N = 75 %` of them become remote 256 B QPI reads — latency-bound (≈140–190 ns per line,
   ~36 lines/token ⇒ 5–7 µs/token serialized), not bandwidth-bound (9 KB/token). This is the reason
   step 2 (replicate everything) is worth trying first. The table is placed **before** the expert
   upgrade, so expert replication competes with it for what is left (§7.2).
6. **Accounting**: per node used/free/over-budget; `feasible = over_budget == 0`. Infeasible plans
   are still emitted (best effort, with the overflow bytes) so the tool can show *how far* off a
   configuration is; the tool exits 5.

Capacity and expected-traffic bookkeeping are exact integers (expected values are rounded to bytes
at the point of accumulation), so the "every tensor placed once or N times" invariant is checkable
without floating-point tolerance.

## 5. Modelled token-generation traffic

Per token, expected values:

| quantity | formula |
|---|---|
| local, replicated tensor | `bytes / N` per node (rows split evenly); `token_embd` is charged 1 row only |
| local, sharded experts | `bytes_e * p_e` on the holder node of `e`; with `r` holders `bytes_e * p_e / r` on each (expected value, exact by symmetry of the design) |
| local, Engram table | `48 * row_bytes * rows_node / rows` per node |
| local, interleaved | `bytes / N` per node |
| cross, expert activations | per MoE layer `top_k * n_embd * act_bytes * 2 * (N-1)/N` (hidden state in, weighted sum out) |
| cross, remote Engram rows | `48 * row_bytes * (N-1)/N` |
| cross, replicated reduce | per replicated matmul `n_embd_out * act_bytes * (N-1)/N` (a row-split matmul produces a partial output vector that has to be summed) |

`act_bytes = 4` (fp32 activations) by default. `--prefer`, `--budget-frac`, `--headroom`,
`--ctx` and `--kv-bytes-per-token` change the inputs. The model deliberately excludes attention/KV
reads, kernel compute, barriers and pipeline overlap: it is the **weight-streaming part** of a TG
roofline, which is what decides placement. The tool converts it to a ceiling with the profile's
`bw_gbs.matrix` (`local[i][i]` per node, minimum remote element for cross traffic) and labels it
"BW roofline only".

## 6. Plan summaries on the target

From `tests/test-numa-plan` (synthetic tensor lists built from `models.md` §1.3 / §2.3, so the
numbers are reproducible without any model file), profile = 4 × 256 GB DDR3-1333, `--ctx 131072`.
These are the **r = 1** plans (`--expert-replicas 1`, identical to task 010); §7.5 has the same
models with the second expert copy.

### 6.1 DSV4.1-Flash at its native dtypes (D26 file)

500.0 GB (465.6 GiB) in 1020 tensors: FP8 attention + shared expert, MXFP4 routed experts
(288.9 GB), BF16 embed/head, FP8 Engram table (201.3 GB).

```
placement: replicate 9.9 GB, shard-experts/rows 490.1 GB, interleave 0
per node:  132.4 GB used of 241.7 GB (54.8 %), 109.3 GB free
tg bytes/token: 3.2 GB local per node (12.9 GB total) | cross-node 15.0 MB
                 (experts 7.3 MB + Engram 9 KB + replicated partial reduce 7.6 MB)
```

| per node | GB | why |
|---|---|---|
| routed experts | 72.2 | 288.9/4, 96 of 384 experts per node, expected bytes/token equal on all nodes (`expert_imbalance_bp` = 0) |
| Engram table | 50.3 | row-sharded; replicating it would need 201.3 GB on every node |
| attention + shared + router + norms + embed/head + mHC + indexer + Engram wkv | 9.9 | replicated |
| **total** | **132.4** | 54.8 % of the budget |

Model-side check: 12.9 GB/token matches `models.md` §1.4 ("≈ 13.0 GB/token" native) and the
bandwidth roofline `120 GB/s ÷ 12.9 GB = 9.3 t/s` before spec decoding. The cross-node part is
15.0 MB/token ≈ 0.5 % of the local traffic, i.e. ~1.3 ms at the 11.5 GB/s one-hop figure.

**The interesting result: full replication is impossible for DSV4.1, and the Engram table is what
decides it**, because it is larger than any backbone (table 201.3 GB; D26 backbone ~150 GB):

| variant (4 × 256 GB, ctx 128K) | model | per node | replicated | fill | fits |
|---|---|---|---|---|---|
| backbone only, D26 ~150 GB | 149.9 GB | 149.9 GB | 100 % | 62.0 % | yes — 4 copies |
| backbone ~150 GB + Engram table | 351.2 GB | 95.2 GB | 2.8 % | 39.4 % | yes — experts + table sharded |
| native dtypes (DSV4.1 as shipped) | 500.0 GB | 132.4 GB | 2.0 % | 54.8 % | yes — experts + table sharded |

So the task's "~150 GB × 4 fits in 1 TB" holds for the backbone file alone (600 GB of 973 GB of
budget), but with the 202.8 GB Engram table in RAM the total is 1.4 TB and replication is off the
table. Since D30 forbids paging the table from disk, M1 should plan for the right column: experts
and the Engram table sharded, everything else replicated. The loader must therefore be able to
place the table by row range (`first_row`/`n_rows` in the plan item) from day one.

### 6.2 GLM-5.3 at a Q4_K-ish mix

428.2 GB (398.8 GiB) in 1320 tensors: attention/dense/shared at Q8 (8.5 bpw), routed experts at
Q4_K (4.5 bpw), head Q6_K, embeddings BF16.

```
placement: replicate 20.5 GB, shard-experts 407.7 GB, interleave 0
per node:  122.4 GB used of 229.3 GB (53.4 %), 106.9 GB free
tg bytes/token: 7.8 GB local per node (31.4 GB total) | cross-node 38.1 MB
                 (experts 22.1 MB + replicated partial reduce 15.9 MB)
```

| per node | GB | why |
|---|---|---|
| routed experts | 101.9 | 407.7/4, 64 of 256 experts per node per MoE layer |
| attention + dense FFN + shared expert + indexer + head + embed + router | 20.5 | replicated |
| **total** | **122.4** | 53.4 % of the budget (KV already deducted: 12.8 GB) |

31.4 GB/token agrees with `models.md` §2.4 (Q8 dense + Q4_K routed ≈ 31.9 GB), roofline
`120 GB/s ÷ 31.4 GB = 3.8 t/s`. GLM-5.3 has no Engram table, so the plan is plain
"replicate the dense parts, shard the experts"; the only pressure is the 12.8 GB/node KV.

### 6.3 Real GGUF headers (cross-check)

The same tool on the real published headers (HTTP range requests, tensor data never fetched; the
merged header-only files live in `tmp/` and are not committed):

| file | tensors | file data | plan | per node | fill | TG bytes/token/node | roofline |
|---|---|---|---|---|---|---|---|
| DSV4.1 `UD-Q4_K_XL` (500.7 GB) | 1043 | 494.6 GB | experts + Engram table sharded, dense replicated | 121.6 GiB | 54.0 % | 3.0 GiB | 9.1 t/s |
| DSV4.1 `UD-IQ1_S` (233.0 GB) | 1043 | 233.0 GB | everything replicated (fits!) | 217.0 GiB | 96.4 % | 2.0 GiB | 14.1 t/s |
| DSV4.1 `UD-IQ1_S`, `--prefer shard-experts` | 1043 | 233.0 GB | experts sharded, table replicated | 136.5 GiB | 60.5 % | 2.0 GiB | 13.9 t/s |
| GLM-5.3 `UD-Q4_K_XL` (467.3 GB) | 1809 | 467.3 GB | experts sharded, dense replicated | 123.5 GiB | 57.8 % | 7.9 GiB | 3.5 t/s |

The Q4_K_XL plan lands within ~2 % of the synthetic native-dtype plan in §6.1 (460.6 vs 465.6 GiB,
54.0 vs 54.8 % fill), so the synthetic lists are a fair stand-in. The Engram table is the only
reason the shipped *smallest* DSV4.1 quant still fits replicated: 217 GiB of 225 GiB per node, 8 GiB
to spare — one quant step up and replication is impossible. The tensor names of both real files
match the classifier exactly (120 `*_exps.weight` with 384 experts, `per_layer_token_embd.weight`
[256, 768M], `blk.*.hc_*`, `blk.*.engram_*`, `blk.*.indexer.*`, GLM dense layers 0–2 and the MTP
layer 78 as `hot`).

DSV4.1 can also load the Engram table from a separate file (`--ple`, mainline llama.cpp #31185);
`llama-numa-plan --ple` covers that: with a 233 GB backbone and the table separate, the table is
replicated (103.0 GiB) when it fits and row-sharded otherwise.

### 6.4 Context sensitivity (D2: 128K–256K must stay fast)

The KV reservation is per node because attention is replicated:

| ctx | DSV4.1 node fill | GLM-5.3 node fill |
|---|---|---|
| 0 | 54.7 % | 50.6 % |
| 128K | 54.8 % | 53.4 % |
| 256K | 54.9 % | 56.6 % |
| 1M | 55.5 % | 87.6 % |

DSV4.1 is insensitive (890 B/token native, 3.2 KB/token F16). GLM at 1M context costs 95.3 GiB/node
of KV and is the only case where the budget becomes tight; Q8 KV (D8) or a sharded-attention plan
is what fixes it. Neither changes the placement decision for the weights.

## 7. v2 (task 024): expert replication x r, least-loaded routing, E[max]

Task 021's cost model (§ `tools/costmodel/README.md`) says the target configuration is dense
replicated + routed experts **x2** + **least-loaded** routing + hierarchical barrier + fp32 scales:
7.80 t/s (DSV4.1 d26, 205 GB/node) and 4.16 t/s (GLM-5.3 q4k, 218 GB/node) at ctx 128K, against
7.08 / 3.57 t/s for x1. v1 could only plan x1 (DSV4.1: 132 GB of 242 GB per node, 109 GB unused).
This section is the planner side of that decision: `--expert-replicas` and `--routing`.

Everything below is still arithmetic: no model is run, no bytes are moved (§ "target speed" rules).

### 7.1 Where the holders of an expert are (the design)

Expert `e` lives on the cyclic holder set

```
holders(e) = { (e + shift + j) mod N : j < r }        r in 1..N, shift in 0..N-1
```

i.e. the cost model's placement (`tools/costmodel.py::holder_sets`: primary `e % nodes`, replicas
round-robin) rotated by one whole-model `shift`. `shift` is the only freedom the planner uses: for a
candidate `r` it picks the rotation with the smallest worst node fill (ties: smallest shift), which
keeps a plan feasible when the dense part or the table leaves the nodes uneven. A global rotation
does not change `E[max]` under uniform routing (the design stays vertex-transitive), so the
cross-check in §7.6 is unaffected.

Why this design (deterministic, no load statistics needed):

- **byte balance by construction**: every node holds exactly `r * E / N` experts of every layer, so
  both the capacity bytes and the *expected* bytes per token are identical on all nodes (and all
  three routing policies agree in expectation, §7.3);
- **replica pairs are 1 QPI hop apart** on the target: the sharing graph is the 4-cycle
  (0-1, 1-2, 2-3, 3-0), and the diagonal pair 0-2 / 1-3 is the two-hop pair of the profile
  (`distance 30` and 8.0 GB/s against 20 / 11.5 GB/s). A design that spreads pairs evenly puts
  replicas there;
- **agreement with the cost model**: the plan and the model that recommended x2 use the same holder
  classes, so `E[max]` matches exactly instead of "approximately" (§7.6);
- **pair balance**: every cyclic pair shares `E / N` experts of a layer, every node holds
  `r * E / N` of them, and the sharing matrix is uniform over the cycle (`tests/test-numa-plan.cpp`
  asserts both);
- deterministic and independent of the GGUF tensor order.

Rejected (keeping the numbers so nobody re-does the work):

| design | `E[max]` per layer, DSV4.1 6/384 | GLM 8/256 | why not |
|---|---:|---:|---|
| cyclic holders x2 (this) | 2.086 | 2.646 | – |
| the task text's example `{e mod N, (e+1+⌊e/N⌋) mod N}` | 2.200 | 2.794 | the two holders collide whenever `⌊e/N⌋ ≡ N-2 (mod N)` (a quarter of the experts at N = 4) — those experts silently get r = 1, so the design is not "every expert on r nodes" |
| "every pair of nodes shares evenly" (`shift(e) = 1 + (e/N) mod (N-1)`) | 2.053 | 2.619 | marginally better `E[max]` (every node pair is a candidate for the greedy), but replicas land on the two-hop pair and the plan would no longer match the cost model; noted as a follow-up |

### 7.2 How r is chosen (and how a layer degrades)

1. hot tensors replicate (unchanged), then the **r = 1 baseline** of every expert layer is placed by
   the v1 LPT rule, then **the Engram table** replicates or row-shards (unchanged rule, unchanged
   order: experts first, table last). This is exactly the v1 plan, byte for byte — the upgrade below
   is the only thing that competes with the table for space.
2. **global `r*`** = the largest `r <= --expert-replicas` (default 2) that fits *every* expert layer
   at once in what the dense part and the table left over.
3. Each layer is then upgraded, **largest layer first** (ties: layer name), to the largest `r <= r*`
   that still fits that node set; a layer that does not fit stays at the value below (`r* - 1`, …,
   down to `r = 1`). When `r* = 2` this is the spec's "degrade r=2 → r=1 per layer".
4. `r = N` is not a special "shard" case: every node holds every expert, so the plan emits
   `placement: replicate` with `copies = N` and `E[max] = top_k / N` (the natural implementation
   row-splits an active expert; §7.3).

A plan never exceeds a per-node budget: the upgrade is only accepted if `used[i] + add[i] <= budget[i]`
for every node, and `r` never exceeds `N`. Since 2 and 1 are the only interesting values on the target
(`r = 4` needs 349 GB/node for DSV4.1 and 421 GB/node for GLM, §7.5), `--expert-replicas 4` on the real
profile yields an `x2` plan, not a mix: the global `r*` is found first.

### 7.3 Routing policies and `E[max]`

The plan carries the policy the executor must implement (it does not change the placement, only which
holder computes an active expert, and therefore the busiest node's load):

| policy | who computes an active expert | `E[max]` DSV4.1 (r=1 / r=2 / r=4) | GLM-5.3 |
|---|---|---:|---:|
| `owner` | always the primary holder; replication is *not used* | 2.807 / 2.807 / 2.807 | 3.512 |
| `least-loaded` (default) | least-loaded of its `r` holders, greedy in draw order | 2.807 / **2.086** / 1.500 | 3.512 / **2.646** / 2.000 |
| `local-first` | the token's home node if it holds a copy, else the primary | 2.807 / 3.458 / 6.000 | 3.512 / 4.422 / 8.000 |

`E[max]` = expected largest number of a layer's `top_k` active experts on one node, per layer, under
uniform top-k routing. It is computed **exactly**, with the same math as `tools/costmodel.py` v2
(`exact_policy_max_load`): enumerate every holder-class sequence (`N**top_k` ≤ 65 536 for N = 4,
top_k = 8) with its hypergeometric probability (top-k draws *distinct* experts), replay the policy,
average the largest per-node count. `owner` only depends on the count vector, so the sequence form
gives the same expectation as the model's count-vector DP; `r = N` + `least-loaded` short-circuits to
`top_k / N` (row-split). The enumeration is cached per (N, top_k, policy, class counts), so a 75-layer
GLM plan pays for it once.

Notes the planner emits:

- `local-first` at `r >= 2` gets a **warning**: 3.46 > 2.81 and 4.42 > 3.51 — it wastes the replicas
  because the token's home node takes everything it holds (the cost model says the same);
- `owner` at `r = 2` is identical to `r = 1` in TG terms (2.807) while costing 72 GB/node more:
  replication only pays with a policy that *uses* the copies.

The expected bytes the busiest node reads for expert weights are reported as
`tg_expert_emax_bytes = Σ_layers E[max] × bytes_per_expert (layer)`, which is the cost model's
`bytes_experts_per_node`.

### 7.4 What the plan (and its JSON) carries for the executor

Per expert tensor (`placement: shard-experts`, or `replicate` with `copies = N`):

| field | meaning |
|---|---|
| `experts.n`, `experts.top_k` | experts and active experts per token for that layer |
| `experts.copies` | `r`: how many nodes hold each expert |
| `experts.owner[e]` | primary holder (the `owner` policy, and the first entry of `holders`) |
| `experts.holders[e]` | the `r` nodes holding expert `e`, primary first, ascending index modulo N |
| `copies` | `r` (capacity copies of this tensor; `sum(node_bytes) = copies × bytes`) |

Per layer (`expert_layers[]`): `layer`, `n`, `top_k`, `copies`, `bytes` (one copy of all three
projections), `emax`, `emax_method` (`exact-sequence` | `exact-owner` | `row-split` | `unavailable`),
`emax_bytes`. Plan level (`expert_placement`): `routing`, `replicas`, `replicas_requested`,
`expert_bytes` (one copy), `node_bytes[]` (capacity), `node_tg_bytes[]` (expected bytes/token),
`balance_bp`, `bytes_per_token_emax`. Schema is **2**; a schema-1 reader that ignores unknown keys
sees the same per-tensor fields it used to (with `copies = 1` unless `--expert-replicas >= 2`).

### 7.5 Target summaries: r = 1 vs r = 2

`tests/test-numa-plan` (synthetic tensor lists from `models.md` §1.3 / §2.3, profile 4 × 256 GB
DDR3-1333, ctx 131072, least-loaded). "expert GB/token" is what the busiest node reads for routed
expert weights; fill is of the per-node budget (225.1 GiB for DSV4.1, 213.6 GiB for 128K BF16 KV on
GLM-5.3).

| model | r | per node | fill | E[max] | expert GB/token | feasible |
|---|---:|---:|---:|---:|---:|:--:|
| DSV4.1 native (MXFP4 experts, FP8 dense, 466 GiB) | 1 | 132.4 GB | 54.8 % | 2.807 | 2.111 | yes |
| | **2** | **204.6 GB** | **84.7 %** | **2.086** | **1.569** | yes |
| DSV4.1 D26 (q8_0 dense, MXFP4 experts, MXFP8 table) | 1 | 133.2 GB | 55.1 % | 2.807 | 2.111 | yes |
| | **2** | **205.4 GB** | **85.0 %** | **2.086** | **1.569** | yes |
| GLM-5.3 (Q8 dense, Q4_K experts, 399 GiB) | 1 | 122.5 GB | 53.4 % | 3.512 | 5.593 | yes |
| | **2** | **224.4 GB** | **97.8 %** | **2.646** | **4.214** | yes |

So the merged planner's 109 GB of free RAM per node buy the second expert copy on **both** target
models: DSV4.1 ends at 84.7 % of the budget, GLM-5.3 at 97.8 % (4.6 GiB spare — the second copy fits
only because the KV is BF16 at 128K; `--ctx 0` gives 92.7 %). `r = 4` would need 349 GB/node (DSV4.1)
and 421 GB/node (GLM) and is rejected by the budget, as the cost model predicted.

`--expert-replicas 1` reproduces §6 (`tests/test-numa-plan` asserts the §6.1/§6.2 numbers for both
models, and that all three routing policies give the same plan at r = 1).

### 7.6 Cross-check against cost model v2 (task 021)

Both sides compute the same quantities; the test asserts them, so a change in either implementation
breaks the build:

| quantity | DSV4.1 r=1 | DSV4.1 r=2 | GLM r=1 | GLM r=2 |
|---|---:|---:|---:|---:|
| `E[max]` per layer (costmodel, exact) | 2.806624 | 2.086218 | 3.512226 | 2.646171 |
| planner `expert_layers[].emax` | 2.806624 | 2.086218 | 3.512226 | 2.646171 |
| expert bytes/token, busiest node (costmodel `bytes_experts_per_node`) | 2.1107 GB | 1.5689 GB | 5.5933 GB | 4.2141 GB |
| planner `tg_expert_emax_bytes` | 2.111 GB | 1.569 GB | 5.593 GB | 4.214 GB |
| RAM/node (costmodel `ram_per_node_bytes`) | 132.74 / 132.54 GB | 204.94 / 204.74 GB | 115.73 GB | 217.65 GB |
| planner per-node used | 132.4 / 133.2 GB | 204.6 / 205.4 GB | 122.5 GB | 224.4 GB |

`E[max]` and the expert traffic agree to rounding (they are the same arithmetic on the same holder
classes). The RAM columns differ by two documented modelling choices, not by a disagreement:

1. **KV**: the cost model charges `KV / N` per node, the planner a **full KV copy per node** because
   it replicates attention (§9 assumption). At ctx 131072 that is +0.3 GB for DSV4.1 and +9.6 GB for
   GLM-5.3 (BF16 KV, 12.8 GB) — the planner's GLM number is the conservative one.
2. **profile**: the planner's GLM fixture is the §6.2 mix (Q8 dense 20.5 GB, BF16 KV) while
   `--profile q4k` quantizes the dense part to Q4_K (12.3 GB) and the KV to q8_0 (6.2 GB).

### 7.7 Context sensitivity of the x2 plan (D2: 128K–256K must stay fast)

The KV reservation is per node, so it competes with the second expert copy. `--expert-replicas 2`,
4 × 256 GB, least-loaded, `x2 (a layers at x2, b lower)`:

| ctx | DSV4.1 | GLM-5.3 |
|---|---|---|
| 0 | x2 (40 of 40), 190.5 GiB, 84.5 % | x2 (75 of 75), 209.0 GiB, 92.7 % |
| 128K | x2 (40 of 40), 190.5 GiB, 84.6 % | x2 (75 of 75), 209.0 GiB, 97.8 % |
| 256K | x2 (40 of 40), 190.5 GiB, 84.8 % | x2 (69 of 75), 201.4 GiB, 99.9 % |
| 1M | x2 (40 of 40), 190.5 GiB, 85.7 % | x2 (12 of 75), 129.2 GiB, 99.3 % |

DSV4.1 is insensitive (890 B/token native KV). GLM-5.3 keeps the full x2 plan to 128K, degrades 6 of
75 layers at 256K and 63 of 75 at 1M — the plan stays feasible (it degrades rather than overflowing)
and says so in `warnings`. Q8 KV (D8) or a sharded-attention plan is what would restore x2 at 1M.

### 7.8 Degrade and `r = N` paths (tested)

- **4 × 64 GB, 6 MoE layers** (2 layers of 50 GB, 4 of 10 GB): r = 1 fits (35 GB/node), x2 does not
  fit everywhere → 1 layer at x2 first, the other large layer stays at x1, the four small layers
  take x2 where the leftover allows: `x2 (5 layers at x2, 1 lower)`, 53.7 GiB/node, warning
  "expert replication x2 does not fit every layer: 1 of 6 MoE layers stay at a lower replica count".
- **r = N**: a model with a 400 GB Engram table and few experts fits every expert on every node →
  `placement: replicate`, `copies = N`, `emax_method: row-split`, `E[max] = top_k / N` (1.0 for
  top_k 4, N 4), and `local-first` gives `E[max] = top_k` (all on the home node).

## 8. Reproduce

```
# build (SNB flags, machine-wide lock)
bash scripts/snb-build.sh .dev/build-snb test-numa-plan llama-numa-plan

# planner tests: synthetic DSV4.1/GLM shapes, 4x256 / 4x64 / 1-node profiles, prints §6 and §7
.dev/build-snb/bin/test-numa-plan
bash scripts/oracle-run.sh --sde -- .dev/build-snb/bin/test-numa-plan.exe   # ISA oracle

# plan for a real GGUF header (no tensor data is read) on a profile
.dev/build-snb/bin/llama-numa-plan \
    --model .dev/models/tiny/tiny-deepseek41-f32.gguf \
    --profile tools/numa-plan/fixtures/target-4x256gb.json \
    --ctx 131072 --list

# expert replication x r (default 2, `1` = the task-010 plan) and the routing policy the plan is
# modelled for (default least-loaded; `owner` / `local-first` only change E[max] and the warnings)
.dev/build-snb/bin/llama-numa-plan --model X.gguf --profile p.json --ctx 131072 \
    --expert-replicas 2 --routing least-loaded

# machine-readable, the format the loader will consume (`--numa-plan-dump` hook later)
.dev/build-snb/bin/llama-numa-plan --model X.gguf --profile p.json --ctx 131072 --dump plan.json
```

Profile fixtures (hand-written from `target-hardware.md`, schema v1 shape, *not* measurements):
`tools/numa-plan/fixtures/{target-4x256gb,small-4x64gb,single-1x256gb}.json`. On the real box,
`llama-snb-tune --out profile.json` replaces them; the planner only reads
`topology.nodes[].mem_bytes`, `topology.distance` and (for the roofline printout)
`bw_gbs.matrix`.

The JSON plan (`--json` / `--dump`) has `schema: 2` and per tensor: `role`, `placement`, `bytes`,
`copies`, `node_bytes[]`, `node_tg_bytes[]`, `experts{n, top_k, copies, owner[], holders[][]}` (for
every routed-expert tensor, replicated ones included) or `rows{first[], n[]}`, `note`; plus per-node
budget/used/free, placement totals, `feasible`, `over_budget_bytes`, cross-node traffic,
`expert_imbalance_bp`, `expert_placement{routing, replicas, replicas_requested, expert_bytes,
node_bytes[], node_tg_bytes[], balance_bp, bytes_per_token_emax}`, `expert_layers[]` (§7.4),
`notes[]` and `warnings[]`. Schema 2 is additive: a schema-1 reader sees the same per-tensor fields,
with `copies = 1` unless `--expert-replicas >= 2`.

## 9. What the next tasks may assume

- Every tensor has exactly one placement; `replicate` means N **equal row shares** are read from local
  memory by node `i`, and one partial-sum reduce follows; `shard-experts` means expert `e` lives on
  its `r` holder nodes (`expert_holders[e*copies .. e*copies+copies-1]`, primary first) and is read
  by exactly one of them per token, chosen by the plan's `routing` policy; `shard-rows` means rows
  `[first_row[i], first_row[i]+n_rows[i])` live on node `i`; `interleave` only appears on machines
  where the model does not fit.
- The byte accounting is inclusive: `sum(node_bytes) = model_bytes + (N-1) * replicated_bytes
  + Σ_sharded_experts (copies - 1) * bytes`. A replicated routed expert is a `replicate` item with
  `copies = N` and a full holder list.
- Expert shards respect each node's budget, the expected bytes/token balance is reported
  (`expert_imbalance_bp`, ≤ 200 = 2 %), and the expert capacity bytes are balanced to 2 %
  (`expert_balance_bp`) — the test asserts both for every feasible plan, plus "every expert on
  exactly `copies` distinct nodes", the `r * E / N` holder count per node and the cyclic pair
  sharing (§7.1).
- `E[max]`, the routing policy and per-layer `copies` are what an executor needs to schedule a
  layer; the planner does not prescribe *how* the holder is chosen at runtime, only the expected
  value of a correct implementation of the named policy.
- The plan is deterministic and independent of tensor order in the GGUF for the placement decision
  (experts are assigned per layer group; identical inputs give byte-identical JSON).

## 10. Limits and follow-ups

- **Routing prior is uniform.** No expert-frequency data exists for either model (`models.md` §1.8,
  §2.8); `expert_prob` is the hook. Until measured, "balanced" means "balanced in weight bytes".
- **Cross-node model is an estimate.** The reduce term assumes a row-split matmul (each node
  produces a full output vector, one sum across QPI). An executor that instead splits the output
  dimension would have zero reduce traffic; the number is an upper bound for comparison, not a
  prediction. Expert activation traffic assumes one broadcast in and one sum out per layer.
- **No attention/KV, compute, barrier or overlap modelling.** The tool's "modelled TG ceiling" is a
  bandwidth roofline, not a performance claim (AGENTS.md).
- **Placement is static.** Measured hot experts and per-token rebalancing are later work. The cyclic
  holder design already keeps every replica pair on a 1-hop edge; a design that spreads replica pairs
  evenly over *all* node pairs would put some of them on the two-hop pair and changes `E[max]` away
  from the cost model (§7.1), so it is an option, not a defect. `shift` is chosen for capacity, not
  for locality: with non-uniform node RAM the chosen rotation can be non-zero, which is still
  distance-neutral under uniform routing.
- **`E[max]` assumes uniform routing.** A measured (Zipf) prior cannot be enumerated exactly for
  `least-loaded`/`local-first` without Monte-Carlo (the cost model does that with `--prior zipf`);
  the planner reports `emax_method: unavailable` rather than guessing when `N**top_k > 2e6`.
- **The planner's RAM number is conservative for KV.** Because attention is replicated, a full KV
  copy is reserved on every node (`kv_replicated`), while the cost model charges `KV/N`; at 128K this
  is +0.3 GB/node (DSV4.1) and +9.6 GB/node (GLM-5.3 BF16 KV).
- **`--expert-replicas > N` and `r = 3`** are accepted but not interesting: `r` is capped at N, the
  global `r*` is tried first (so a target-profile `--expert-replicas 4` gives a clean x2 plan), and
  a per-layer `r = 3` only shows up on machines whose budget sits between x2 and x4.
- **GLM-5.3 TP option** (column-split attention when nothing fits) is not implemented: the planner
  falls back to interleaving, which is correct but not fast, and says so in `warnings`.
- **`--chexps`** and other archs' expert-like 3-D tensors are replicated with a warning until their
  naming is confirmed.

## Load-time Design B plan (task 067)

`--numa replicate` uses the executor-supported subset of the planner during
weight metadata creation, before mapping or allocating model data:

- Dense weights choose replica buffers, with the existing layout and operation
  probes deciding whether repacked replicas are valid. Non-NUMA-aware repacks
  stay single-copy rather than changing the numerical kernel.
- Routed experts choose the existing row-shard buffer (including the actual
  aligned per-node row boundaries); unsupported layouts fall back to x1.
- Token embeddings and the output head stay x1 (interleaved). The Engram/PLE
  table is row-split by node (task 076, see below). Small unsupported
  tensors (norms, biases, etc.) also stay x1. On real Linux NUMA the loading
  thread uses an interleave memory policy for x1 allocations and the existing
  NUMA buffers bind replicas/shards. KV caches are replicated per node (task
  076); with `GGML_NUMA_REPL_KV=0` KV/state allocation uses the same scoped
  interleave policy. Model files may be mapped as input, but weight storage is
  allocated rather than using file-backed pages as the actual weights.
- Explicit `GGML_NUMA_REPL_MAX_MIB`, `GGML_NUMA_REPL_EXPERTS`,
  `GGML_NUMA_SHARD_EXPERTS` and `GGML_NUMA_REPACK` remain overrides. Setting
  `GGML_NUMA_REPL_MAX_MIB=4096` reproduces the old size-cap policy for A/B.
  `GGML_NUMA_REPL_MAX_MIB=0` is the memory-reduced x1 dense fallback; dense
  row sharding is not implemented.

Before allocation, the planner accounts for the chosen buffers' allocation
sizes (including repack and shard padding), aliases only once, and conservative
page/THP striping overhead for x1 weights. It uses per-node Linux sysfs free
RAM, capped by a matching tune profile if supplied, and leaves 5% of that RAM
plus a KV estimate from the model hparams and requested context. The KV caches
hold one full copy per node (task 076), so the whole estimate is reserved on
each node. The estimate is only the early, load-time check: the context then
measures its exact cache bytes (no-alloc memory) and repeats the per-node check
with them before it allocates the caches (see "Final placement policy"). The allocation estimate is not a
reservation against other processes, nor does it model every scratch buffer.
If any node exceeds its budget the loader errors rather than silently falling
back to a plan the executor cannot implement.

`--numa-plan-dry-run` prints the actual metadata/buffer plan and exits without
mapping or reading data. It implies `--numa replicate`. With fake nodes, a
matching tune profile supplies simulated capacity for a dry-run; real loads
still check actual available RAM. `GGML_NUMA_TRACE=1` additionally prints the
chosen buffer and per-node charged bytes for each allocation. Compare to the
existing `numa-trace:` lines from real loads with
`scripts/numa-load-check.sh` (tiny generated models only).

The original standalone `llama-numa-plan` retains its hypothetical
expert-holder/row-table alternatives for research; the load planner never
selects these unsupported executor layouts. For the field kit's model-shape
estimate without any large GGUF, run
`python tools/numa-plan/shape-load-plan.py`. It derives ideal byte totals from
the costmodel configs and quantization presets, not a measurement of the box.

## Final placement policy under `--numa replicate` (task 076: #53 + #57)

One policy, planned at load and executed as planned (`--numa-plan-dry-run` prints the plan; `GGML_NUMA_TRACE=1`
prints each planned tensor's buffer and per-node bytes and the executor's `numa-trace:` line for each placed tensor;
`scripts/numa-load-check.sh` compares them).

| tensor class | placement | buffer type | per-node bytes in the plan | off-switch / override |
|---|---|---|---|---|
| dense weights (attention, shared expert, router, mHC `hc_*_fn`, indexer, Engram `wkv`, ...) | replica per node | `CPU_NUMA_REPL_PACKED` (NUMA-aware repack) / `CPU_NUMA_REPL`; non-NUMA-aware layouts stay x1 in their own buffer | full padded size on every node | `GGML_NUMA_REPL_MAX_MIB` (legacy cap A/B; `=0` x1 dense), `GGML_NUMA_REPACK=0` |
| routed experts (`*_exps`) | rows of every expert split by node | `CPU_NUMA_SHARD` | `ggml_backend_cpu_numa_shard_alloc_size` (page-padded node part) | `GGML_NUMA_SHARD_EXPERTS=0` (x1), `GGML_NUMA_REPL_EXPERTS=1` (replicas) |
| Engram/PLE table `per_layer_token_embd` | contiguous row range per node, bound to its node, rows fetched by a thread of the owning node | `CPU_NUMA_ROWS` | `ggml_backend_cpu_numa_rows_alloc_size` (page-aligned row range; last node + tail page) | `GGML_NUMA_ROWS=0` (x1 interleaved) |
| `token_embd`, `output` | single copy, interleaved | plain CPU (under `MPOL_INTERLEAVE`) | conservative stripe charge | `GGML_NUMA_REPL_MAX_MIB` (legacy: replicas) |
| norms, biases, other x1 tensors | single copy, interleaved | plain CPU | conservative stripe charge | – |
| KV caches (all classes: std/SWA/iSWA, MLA, GLM DSA indexer, DSV4 SWA ring / CSA / HCA / indexer) + DSV4 compressor state | full copy per node, `SET_ROWS` writes every copy, reads node-local | `CPU_NUMA_KV` | load: the KV estimate (F32, requested context) on every node; context: the exact bytes of one copy (no-alloc measurement), checked against each node's RAM next to the planned weights **before** allocation | `GGML_NUMA_REPL_KV=0` (x1 interleaved, charged in full) |

Weights are resident under `--numa replicate` (lazy loading off; `--lazy-mode on` → warning + resident). A failed
binding (`mbind`) on a real multi-node box is a load error for replicas, expert shards and Engram row ranges.
The memory breakdown (`common_memory_breakdown_print`) counts `CPU_NUMA_REPL*` / `CPU_NUMA_KV` buffers × nodes.

Shape-only plan at 128K, 4 × 256 GB (decimal), 5 % margin (`python tools/numa-plan/shape-load-plan.py`; GB per node):

| profile | model x1 | dense ×4 | experts | Engram rows | lookup/head | weights | KV copy | used + KV | budget | free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DSV4.1 d26 | 501.167 | 7.604 | 72.194 | 50.690 | 0.507 | 130.995 | 0.119 | 131.114 | 243.200 | 112.086 |
| GLM-5.3 q4k | 419.934 | 9.564 | 101.922 | – | 0.671 | 112.156 | 6.241 | 118.398 | 243.200 | 124.802 |

DSV4.1 with the Engram table x1 on one node (or ×4 replicas): 283.182 GB on that node (every node) > 243.2 GB — the
row split is required. `tests/test-numa-plan` prints the same split on synthetic target shapes with the loader's KV
reserve (DSV4.1 d26: 131.24 GB weights + 0.42 GB KV per node; GLM-5.3 q4k: 120.46 GB + 12.79 GB).

The load-time KV estimate is not exact: on the tiny DSV4.1 model at `--ctx-size 128` it is 229,376 B against an actual
337,408 B per node (cache padding / extra DSV4 caches dominate at tiny contexts). That is why the binding check is
the context's exact one; `scripts/numa-load-check.sh` has a fixture where the load plan fits with the estimate but
the exact KV copy does not, and the context refuses before allocating the caches.

### Speculative decoding

Pass the same speculative options to `--numa-plan-dry-run` as to the server. With
`--spec-type draft-dspark -md DRAFT.gguf`, the second plan shows both models' weight
and KV charges on each node. The draft's available RAM is the smaller of the fresh
post-margin RAM reading and the original budget left after the target's weights and KV.
The live load uses the target's measured cache size. A dry run uses the target's
load-time estimate. As with a single model, context creation checks exact cache sizes.

The loader first tries dense replicas and row-sharded experts for the draft. If a node
is over budget, it retries the draft metadata with single-copy interleaved dense weights,
preserving supported repacked layouts and the target's placement. An explicit
`GGML_NUMA_REPL_MAX_MIB` keeps the caller's cap policy. If the selected placement
still exceeds a node's budget, the load fails before allocating draft weights.

With `--spec-type draft-mtp` on an embedded GLM NextN block, the model has one weight
plan and two cache charges. The MTP cache covers the NextN layer's MLA state. The DSA
indexer belongs to the trunk. When the MTP context starts, it checks its measured cache
size alongside the live trunk cache against that same weight plan.
