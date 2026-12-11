# NUMA-aware repacked layouts: SNB kernels and node-local weights together

Task 040 · PLAN §2.1 (M2) · D15, D20, D26 + D26-note · builds on #18 (`CPU_NUMA_REPL`), #29 (`CPU_NUMA_SHARD`, the
MUL_MAT_ID row-split hook), #8/#21 (MXFP4 R4), #32 (Q8_0 R4, `CPU_SNB_Q8_0`). Marks: **[V]** verified in code or a
test run, **[M]** cost model (`tools/costmodel.py`), **[I]** reasoning.

## 0. TL;DR

* **Problem.** llama's loader gives a weight to the *first* buffer type in the extra list whose `supports_op` accepts
  it. Layout buffer types (CPU_REPACK = MXFP4 R4, CPU_SNB_Q8_0 = Q8_0 R4) sat before the replica type, so on the
  target a dense weight got **either** the SNB kernel (x1, interleaved pages, 3/4 remote) **or** a replica per node
  (plain kernel with the fp16 LUT). #32 had to step aside under `--numa replicate` for that reason. #29 already
  combined MXFP4 R4 with row-sharded *experts*, through a hard-wired hook to CPU_REPACK.
* **Design: layout x placement.** A weight's **layout** is a `tensor_traits` object (repack + kernels). Its
  **placement** is a NUMA buffer type. They compose through one rule: a placement buffer type asks the layout buffer
  types for the weight's layout (`extra_buffer_type::layout_traits(t)`, first match = `ggml_cpu_layout_traits`). If the
  layout says its kernels read node-local data (`numa_repl_ok()` / `numa_shard_ok()`) and run the op
  (`layout_supports_op`), the placement buffer repacks in `set_tensor` with the traits' `repack()` and runs the traits'
  kernels. Otherwise the weight goes where it went before 040.
* **Dense = replicate, experts = row-shard.** New `CPU_NUMA_REPL_PACKED` (registered *before* the layout buffer types)
  holds one byte-identical copy of the **repacked** bytes per node. `CPU_NUMA_SHARD` (#29) now uses the same generic
  lookup instead of CPU_REPACK only. Plain `CPU_NUMA_REPL` stays *after* the layout types for standard-layout weights.
* **Done for** MXFP4 R4 (dense MUL_MAT, experts sharded or replicated, fused MoE GLU) and Q8_0 R4 (dense MUL_MAT TG/PP,
  GET_ROWS, the tied-output view). #32's guard is removed. Q4_K (#25), Q4_0/IQ4 (#33) and Q6_K (034) repacks plug in by
  implementing 5 virtuals (§5, protocol in `docs/tasks/README.md`).
* **Bit-exact by construction**, verified: replicas = the layout buffer's bytes, outputs = the x1 kernel's outputs, and
  logits are byte-identical NUMA off vs on, with repack on and off, on 8 tiny models.
* **Cost model [M]:** DSV4.1 d26 keeps 9.24 t/s (v1 `expert_rows`; v2 grid 8.84 t/s with the hier barrier) **and**
  drops the Q8_0 fp16 LUT from the dense path. The compute ceiling moves from 39.5 t/s (LUT) to 55.8 t/s (fp32
  scales) when every format has a repack. The "kernel wins" branch of the old either/or (dense x1 repacked,
  interleaved) is 8.02 … 5.56 t/s (overlap … no-overlap). GLM-5.3 q4k gets the same once #25's Q4_K R4 (and 034) adopt the hook:
  5.03 t/s vs 5.10 … 3.49 t/s. §6.

## 1. What was there (main @ e8debe5 + #32 fd1a181)

| piece | where | what it does |
|---|---|---|
| extra buffer list | `ggml-cpu.cpp:42` `ggml_backend_cpu_get_extra_buffer_types` | static: `CPU_REPACK`, (#32) `CPU_SNB_Q8_0`; `ggml_cpu_numa_repl_init` appends `CPU_NUMA_REPL`, prepends `CPU_NUMA_SHARD` [V] |
| loader probe | `llama-model-loader.cpp:1076` `weight_buft_supported` | builds the weight's op with a context-less dummy buffer of each candidate type and takes the first `supports_op == true` [V] |
| replicas | `numa-repl.cpp` CPU_NUMA_REPL | byte copies per node; `ggml_cpu_src_data(params, t)` returns the thread's replica (`ith % n`) [V] |
| expert shards | `numa-repl.cpp` CPU_NUMA_SHARD | node-major row parts; `ggml_cpu_mmid_work_init` / `ggml_cpu_mmid_expert_data` hook; repacked layout only via `ggml_cpu_repack_traits` (CPU_REPACK's picker) + `tensor_traits::numa_shard_ok` [V] |
| MXFP4 R4 | `repack.cpp` `tensor_traits_mxfp4_r4_snb` | dense MUL_MAT read `src0->data` (not node-aware); MUL_MAT_ID via the 032 hook [V] |
| Q8_0 R4 | `arch/x86/snb-q8_0.cpp` (#32) | MUL_MAT + GET_ROWS read `src0->data`; `supports_op` returned false whenever `ggml_cpu_numa_repl_n > 0` (the guard) [V] |

So under `--numa replicate`: Q8_0 dense → CPU_NUMA_REPL, plain `vec_dot` with two 256 KB-LUT lookups per block. MXFP4
dense → CPU_REPACK x1 (R4 kernel, pages wherever first touch put them). MXFP4 experts → CPU_NUMA_SHARD R4.

## 2. Options

| | A: placement buffer types wrap a layout (chosen) | B: layout buffer types take a placement policy |
|---|---|---|
| who allocates | NUMA buffer type (replicas / node parts, mbind) | every repack buffer type would need replica + shard allocation, mbind, per-node addressing |
| per new format | 5 virtuals on its traits (+ read through 2 accessors) | copy the NUMA allocation code into each format, or a shared base class |
| registration | 1 extra type (`CPU_NUMA_REPL_PACKED`) before the layouts | layout types must know whether NUMA is on (that is what the #32 guard was) |
| probe consistency | one rule (`ggml_cpu_layout_traits`) in probe, `init_tensor`, `get_alloc_size` | per format |

B spreads NUMA code into every kernel lane. A keeps all of it in `numa-repl.cpp`. A format only says what its layout
is and whether its kernels read through the accessors.

## 3. How it works

### 3.1 The layout interface (`traits.h`)

```
class tensor_traits {                                   // one object per layout (+ kernels)
    virtual const char * layout_name() const;            // "mxfp4_r4_snb", "q8_0_r4_snb" (logs, introspection)
    virtual int    repack(ggml_tensor * t, const void * gguf, size_t n);   // standard -> layout, into t->data
    virtual size_t repacked_size(const ggml_tensor * t) const;             // >= ggml_nbytes (Q8_0 R4 pads rows to 4)
    virtual bool   layout_supports_op(const ggml_tensor * op) const;       // the layout buffer's supports_op minus "in my buffer"
    virtual bool   numa_repl_ok() const;    // every src0 read goes through ggml_cpu_src_data / ggml_cpu_mmid_expert_data
    virtual bool   numa_shard_ok() const;   // MUL_MAT_ID via the 032 split hook, row r at r*nb01 of its expert
};
class extra_buffer_type {
    virtual tensor_traits * layout_traits(const ggml_tensor * t);   // what my init_tensor would install for t
};
```

Defaults are "not NUMA-aware" (`false`, `nullptr`). A layout that does not opt in therefore keeps the pre-040
behaviour: its weights stay x1 in its own buffer type.

### 3.2 Registration order and the probe

`ggml_cpu_numa_repl_init` (REPLICATE only) makes the list
`[CPU_NUMA_SHARD, CPU_NUMA_REPL_PACKED, CPU_REPACK, CPU_SNB_Q8_0, …, CPU_NUMA_REPL]` [V test-numa-repack §1].
The NUMA types are skipped by `ggml_cpu_layout_traits`, so the layout of a weight is the first non-NUMA
`layout_traits(t) != nullptr`. Probe decisions (dummy buffer, policy as in #18/#29: MUL_MAT / GET_ROWS, size cap
`GGML_NUMA_REPL_MAX_MIB`, MUL_MAT_ID only for SHARD or with `GGML_NUMA_REPL_EXPERTS=1`):

| buffer type | accepts weight w for op if |
|---|---|
| CPU_NUMA_SHARD | MUL_MAT_ID src0, and (no layout, or layout `numa_shard_ok && layout_supports_op`) |
| CPU_NUMA_REPL_PACKED | policy, and layout exists, `numa_repl_ok && layout_supports_op(op)` (`GGML_NUMA_REPACK=0`: policy only, standard layout) |
| CPU_REPACK / CPU_SNB_Q8_0 | unchanged (their own `supports_op`); now reached only for weights the NUMA types refuse (size cap, non-aware layout) |
| CPU_NUMA_REPL | policy (standard layout; e.g. MXFP4 GET_ROWS, rows % 4 != 0, Q4_K without an SNB repack) |

`init_tensor` of SHARD / REPL_PACKED installs `extra = layout` by the same rule, and `get_alloc_size` sizes by it.
So a tensor the probe accepted is always stored in the layout the probe checked. A buffer type is chosen per
weight, not per op. That is why there are two replica types: a weight whose layout cannot run its op (MXFP4 R4 has
no GET_ROWS) must still be replicable in the standard layout, and only list position can express "layout first,
then standard replicas".

Measured probe results (2 fake nodes, `test-numa-repack`) [V]:

| weight | op | → buffer type | layout |
|---|---|---|---|
| Q8_0 dense 1024x512 | MUL_MAT | CPU_NUMA_REPL_PACKED | q8_0_r4_snb |
| Q8_0 token_embd | GET_ROWS | CPU_NUMA_REPL_PACKED | q8_0_r4_snb |
| Q8_0 4096x1024 > cap (4 MiB in the test) | MUL_MAT | CPU_SNB_Q8_0 (x1; the guard is gone) | q8_0_r4_snb |
| MXFP4 dense | MUL_MAT | CPU_NUMA_REPL_PACKED | mxfp4_r4_snb |
| MXFP4 | GET_ROWS | CPU_NUMA_REPL | standard |
| MXFP4 rows % 4 != 0 | MUL_MAT | CPU_NUMA_REPL | standard |
| MXFP4 experts | MUL_MAT_ID | CPU_NUMA_SHARD | mxfp4_r4_snb |
| Q8_0 experts | MUL_MAT_ID | CPU_NUMA_SHARD | standard (#32 has no MUL_MAT_ID) |
| Q4_K / Q4_0 dense | MUL_MAT | CPU_REPACK (x1: #25 / #33 R4 layouts do not opt in yet) | q4_K / q4_0 R4 |
| Q6_K dense | MUL_MAT | CPU_NUMA_REPL | standard (no SNB Q6_K repack yet) |

On the tiny DSV4.1 MXFP4-MoE model (`GGML_NUMA_TRACE=1`): 49 Q8_0 weights in CPU_NUMA_REPL_PACKED/q8_0_r4_snb, all 12
MXFP4 expert tensors in CPU_NUMA_SHARD/mxfp4_r4_snb, and in CPU_NUMA_REPL 4 F32 router weights plus the 4 Q8_0
`attn_output_a` (`wo_a`). `wo_a` is a *3-D* grouped weight (`{.., o_lora_rank, o_groups}`) and #32's kernel is 2-D
only, so it is standard layout with or without NUMA (follow-up).
**Task 081:** the Q8_0 R4 layout now covers batched weights whose slices hold a multiple of 4 rows, so `wo_a` is in
CPU_NUMA_REPL_PACKED/q8_0_r4_snb (x1: CPU_SNB_Q8_0) and CPU_NUMA_REPL keeps only the router weights. Because the layout
then exists for every 3-D Q8_0 tensor, CPU_NUMA_SHARD's probe treats a layout that does not run the op at all
(`layout_supports_op` false, e.g. Q8_0 R4 for MUL_MAT_ID) like no layout: standard-layout shards, which is what its
`init_tensor` stores for a layout without `numa_shard_ok`. Q8_0 experts therefore stay in CPU_NUMA_SHARD.

### 3.3 Data and compute

* **Replicas of a repacked weight.** `set_tensor` (whole tensor, like every repack buffer) runs `traits->repack` into
  replica 0 (`tensor->data`), then `memcpy`s `max(nbytes, repacked_size)` bytes to replicas 1..n-1. Each copy is
  first-touched by that memcpy on its own mbind-ed mapping (real mode). Replica k = byte-identical to what the layout
  buffer type would hold [V test: memcmp against CPU_SNB_Q8_0 / CPU_REPACK raw bytes].
* **Shards of a repacked weight** (#29, unchanged apart from the lookup): repack one expert into scratch with
  `traits->repack`, distribute its row ranges to the node parts. `numa_shard_ok` promises row r at `r * nb01`, and
  `init_tensor` asserts `repacked_size == nbytes`.
* **Compute.** The scheduler asks the device's `supports_op`. For a repacked tensor in a NUMA buffer it asks the
  traits (`layout_supports_op`). Compute asks every extra type's `get_tensor_traits`: REPL_PACKED / SHARD return the
  base tensor's traits, which run their kernels. The kernels read src0 through `ggml_cpu_src_data(params, src0)`
  (dense: the replica of node `ith % n`) or `ggml_cpu_mmid_expert_data` (experts: the node part, or the replica when
  experts are replicated). With NUMA off both return `t->data` after one load and branch, so non-NUMA runs are
  unchanged [V logits vs the pre-040 build, §4].
* **Views / offsets (lesson from #32).** Tied embeddings: the output MUL_MAT may read an offset-0 *view* of the
  repacked `token_embd`. Views get no `init_tensor` of their own: traits lookups use `view_src->extra`.
  `ggml_cpu_numa_repl_data` maps the view's `data` offset into the thread's replica. Both layouts refuse
  `view_offs != 0` in `layout_supports_op` (a row view does not start at an R4 group). [V test-numa-repack "view
  (tied output)": bit-identical + poison.]
* **mbind granularity.** Replicas: one anonymous mapping per (buffer, node), `MADV_HUGEPAGE`, `mbind` before the first
  write (#18). Shards: one bound range per (tensor, node) part, page-aligned (#29). Nothing new here: repacked bytes
  are written through the same `set_tensor` after the binding.

### 3.4 Dense: replicate or row-shard?

Row-sharding dense weights (x1 RAM) gives the same per-node bytes as replication only if every dense kernel splits
rows **statically by node**. Plain `mul_mat` uses chunk stealing (`current_chunk`), the llamafile sgemm path its own
split, and GET_ROWS reads arbitrary rows (any thread, any row). All of them would need the 032 hook, plus a cross-node
gather for embeddings. RAM: DSV4.1 dense ≈ 9.6 GB x4 = 38 GB, GLM-5.3 ≈ 12.2 GB x4 = 49 GB, both well inside D20
(≈ 132 / 114 GB per node of 243 GB, numa-exec-design §6). Bytes/node/token are identical (each thread reads its share
of rows from its own copy). **Decision: dense replicated, experts row-sharded** (D26-note). Dense row-sharding is a
follow-up, only if a model's dense part stops fitting x4.

## 4. Verification

* `tests/test-numa-repack.cpp` (new, in the gate's test list): order, probe table above, 9 dense/expert cases + fused
  MoE FFN. Each checks replicas = the layout buffer's bytes (≠ GGUF bytes), output bit-identical to the x1 SNB kernel,
  and poison (zero replica 1 → only and some of node-1's outputs change, restore → identical). It is also run with
  `GGML_NUMA_REPACK=0` (escape hatch: standard replicas, placement wins), 1 thread, and SDE `-snb`.
* `test-numa-repl` (#18) and `test-numa-shard` (#29, 25/25) unchanged and passing on the generic lookup.
* Logits (`llama-perplexity --kl-divergence-base`, `-t 2`, 2 fake nodes, ub 128 and 1): off vs `--numa replicate` vs
  `--no-repack` vs `--no-repack --numa replicate` vs `GGML_NUMA_REPACK=0 --numa replicate` for tiny DSV4.1 (MXFP4-MoE,
  Q8_0), Qwen3-MoE, GLM-DSA (MXFP4-MoE, Q4_K), DeepSeek2, Llama Q8_0 and an MXFP4-dense Llama: all byte-identical
  within each repack setting. Non-NUMA logits are also byte-identical to the pre-040 build. Details in the PR.

## 5. Plugging in a new repack format (Q4_K #25, IQ4/Q4_0 #33, Q6_K 034)

1. Its buffer type's `extra_buffer_type` implements `layout_traits(t)` = what its `init_tensor` installs for `t`.
2. Its traits implement `layout_name`, `repack` (standard → layout into `t->data`), `repacked_size`, and
   `layout_supports_op` (its `supports_op` minus the buffer test, refusing `view_offs != 0` if rows are interleaved).
3. Every kernel reads the weight through `ggml_cpu_src_data(params, src0)` (MUL_MAT, GET_ROWS, …). Then
   `numa_repl_ok() { return true; }`.
4. MUL_MAT_ID kernels split rows with `ggml_cpu_mmid_work_init` and read experts with `ggml_cpu_mmid_expert_data`, and
   the layout keeps row r of an expert at `r * nb01` for r a multiple of 64 (`GGML_NUMA_SHARD_ROW_ALIGN`; the row
   interleave must divide 64). Then `numa_shard_ok() { return true; }`.
5. Extend `test-numa-repack` with the type: a probe row and dense/expert cases (bit-identical vs the x1 buffer +
   poison), then run the logits check off vs `--numa replicate`.

Nothing in `numa-repl.cpp` or `ggml-cpu.cpp` changes per format. A format may implement 1–2 only (layout known but
not NUMA-aware): its weights then stay x1 in its buffer, exactly as before 040.

## 6. Cost model [M]

`python tools/costmodel.py --model {dsv41 --profile d26 | glm53 --profile q4k} --ctx 131072 --numa expert_rows,dense_x1,repl_dense,naive`
(new placement `dense_x1` = the "kernel wins" branch: experts row-sharded, dense x1 repacked on interleaved pages)
and the v2 grid with `--routing rows --barrier hier --scales {lut,fp32}`:

| DSV4.1 d26 (ctx 128K) | placement | dense kernel | TG t/s (v1) | v2 hier | compute ceiling |
|---|---|---|---:|---:|---:|
| before 040, "placement wins" (#32 guard) | `expert_rows` | plain Q8_0, fp16 LUT | 9.24 | 8.84 | 39.5 (lut) |
| before 040, "kernel wins" | `dense_x1` | Q8_0 R4 | **8.02** overlap … **5.56** no-overlap | – | – |
| **040: both** | `expert_rows` | Q8_0 R4 + MXFP4 R4 | **9.24** | **8.84** | 55.8 (fp32, all formats repacked) |

| GLM-5.3 q4k | placement | TG t/s (v1) | v2 hier | compute ceiling |
|---|---|---:|---:|---:|
| placement wins (main before #25: Q4_K plain replicas) | `expert_rows` | 5.03 | 4.88 | 11.2 (lut) |
| **kernel wins = main today** (#25 Q4_K R4 not NUMA-aware: dense Q4_K x1 in CPU_REPACK) | `dense_x1` | 5.10 overlap … 3.49 no-overlap | – | – |
| 040 hook adopted by #25 (+ 034) | `expert_rows` | 5.03 | 4.88 | 15.8 (fp32) |

TG on the target is memory-bound in every row, so the cost model's TG does not move with the kernel. The kernel moves
the compute ceiling: the Q8_0 share of DSV4.1 compute drops from 1.06 G to 0.71 G cycles/token, and the 802 M fp16-LUT
lookups/token leave once every format is repacked. That headroom is what HT, fusion and the 2-4 column spec-decode
batches use. 040's value is that no TG is lost to remote dense reads (DSV4.1: 6.24 GB/token cross-socket in
`dense_x1` vs 9.9 MB in `expert_rows`), while the kernels lose nothing either. The GLM `dense_x1` overlap number equals
`expert_rows` only because the overlap model hides the remote reads under local DRAM time; its no-overlap bound is 31 %
lower.
