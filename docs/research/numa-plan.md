# NUMA placement plan: replicate vs shard vs interleave

Status: v1 (task 010, M1). Code: `src/llama-numa-plan.{h,cpp}` (pure planner), tool
`tools/numa-plan/` (`llama-numa-plan`), tests `tests/test-numa-plan.cpp`. Consumed next by the
mbind loader and the per-node executor; this document defines what they can assume.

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
| `shard-experts` | routed experts split across nodes, one expert entirely on one node | 1 | `*_exps.weight` |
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
     ::expert_prob` takes a measured frequency vector later (hook for instrumented runs, see §9).
   - longest-processing-time-first: sort experts by `p_e * bytes_e` descending (ties: expert index),
     put each one on the node with the least accumulated expected bytes/token; ties are broken by
     least capacity used, then node index.
   - why the capacity tie-break: with a degenerate prior (all traffic on one expert) every other
     expert has expected weight 0, and a load-only rule would pile them onto one node until it
     overflows.
   - if any expert of a layer cannot be placed, that whole layer's expert group is interleaved and
     the plan warns: the M1 invariant "one expert lives entirely on one node" is gone for that layer.
5. **Engram table**: replicate if it fits, else `shard-rows` into contiguous ranges
   (`rows/N` each). The plan note and `docs` §6 record the cost: a token reads 48 random 256 B rows,
   so `(N-1)/N = 75 %` of them become remote 256 B QPI reads — latency-bound (≈140–190 ns per line,
   ~36 lines/token ⇒ 5–7 µs/token serialized), not bandwidth-bound (9 KB/token). This is the reason
   step 2 (replicate everything) is worth trying first.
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
| local, sharded experts | `bytes_e * p_e` on the owner node of `e` |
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

## 7. Reproduce

```
# build (SNB flags, machine-wide lock)
bash scripts/snb-build.sh .dev/build-snb test-numa-plan llama-numa-plan

# planner tests: synthetic DSV4.1/GLM shapes, 4x256 / 4x64 / 1-node profiles, prints §6
.dev/build-snb/bin/test-numa-plan

# plan for a real GGUF header (no tensor data is read) on a profile
.dev/build-snb/bin/llama-numa-plan \
    --model .dev/models/tiny/tiny-deepseek41-f32.gguf \
    --profile tools/numa-plan/fixtures/target-4x256gb.json \
    --ctx 131072 --list

# machine-readable, the format the loader will consume (`--numa-plan-dump` hook later)
.dev/build-snb/bin/llama-numa-plan --model X.gguf --profile p.json --ctx 131072 --dump plan.json
```

Profile fixtures (hand-written from `target-hardware.md`, schema v1 shape, *not* measurements):
`tools/numa-plan/fixtures/{target-4x256gb,small-4x64gb,single-1x256gb}.json`. On the real box,
`llama-snb-tune --out profile.json` replaces them; the planner only reads
`topology.nodes[].mem_bytes`, `topology.distance` and (for the roofline printout)
`bw_gbs.matrix`.

The JSON plan (`--json` / `--dump`) has `schema: 1` and per tensor: `role`, `placement`, `bytes`,
`copies`, `node_bytes[]`, `node_tg_bytes[]`, `experts{n, top_k, owner[]}` or
`rows{first[], n[]}`, `note`; plus per-node budget/used/free, placement totals, `feasible`,
`over_budget_bytes`, cross-node traffic, `expert_imbalance_bp`, `notes[]` and `warnings[]`.

## 8. What the next tasks may assume

- Every tensor has exactly one placement; `replicate` means N **equal row shares** are read from local
  memory by node `i`, and one partial-sum reduce follows; `shard-experts` means expert `e` is read
  only by `expert_owner[e]`; `shard-rows` means rows `[first_row[i], first_row[i]+n_rows[i])` live on
  node `i`; `interleave` only appears on machines where the model does not fit.
- The byte accounting is inclusive: `sum(node_bytes) = model_bytes + (N-1) * replicated_bytes`.
- Expert shards respect each node's budget, and the expected bytes/token balance is reported
  (`expert_imbalance_bp`, ≤ 200 = 2 %) — the test asserts it for every feasible plan.
- The plan is deterministic and independent of tensor order in the GGUF for the placement decision
  (experts are assigned per layer group; identical inputs give byte-identical JSON).

## 9. Limits and follow-ups (out of scope for task 010)

- **Routing prior is uniform.** No expert-frequency data exists for either model (`models.md` §1.8,
  §2.8); `expert_prob` is the hook. Until measured, "balanced" means "balanced in weight bytes".
- **Cross-node model is an estimate.** The reduce term assumes a row-split matmul (each node
  produces a full output vector, one sum across QPI). An executor that instead splits the output
  dimension would have zero reduce traffic; the number is an upper bound for comparison, not a
  prediction. Expert activation traffic assumes one broadcast in and one sum out per layer.
- **No attention/KV, compute, barrier or overlap modelling.** The tool's "modelled TG ceiling" is a
  bandwidth roofline, not a performance claim (AGENTS.md).
- **Placement is static.** Measured hot experts, per-token rebalancing and a 2-hop-aware expert
  assignment (prefer 1-hop neighbours when the distance matrix has a 30) are later work.
- **GLM-5.3 TP option** (column-split attention when nothing fits) is not implemented: the planner
  falls back to interleaving, which is correct but not fast, and says so in `warnings`.
- **`--chexps`** and other archs' expert-like 3-D tensors are replicated with a warning until their
  naming is confirmed.
