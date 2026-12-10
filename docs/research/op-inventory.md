# Per-token op inventory, barriers and fusion candidates — DeepSeek-V4.1-Flash and GLM-5.3 on Sandy Bridge

Task 012 (wave B), analysis only: no engine behaviour change. Everything below is for **batch-1 token
generation** (one token per graph, `n_tokens = 1`) on the target box (4 × E5-4650, AVX1), which is the
D1 workload.

Weights assumed: D26 profile for DSV4.1 (`deepseek41`) = **MXFP4 routed experts + Q8_0 for everything
else**, and **Q4_K** for GLM-5.3 (`glm-dsa`), which is the other profile the spec asks for. Byte figures
come from `docs/research/models.md` §1.3/§1.4/§2.3/§2.4 (task 002's `tools/costmodel.py` is not on `main`
yet).

Evidence tags: **[code]** = read in this tree at `d3bcbc4`, **[dyn]** = measured on a tiny same-arch GGUF
with the graph dump described in §1, **[est]** = arithmetic from the measured per-layer counts and the
layer-role table of the real model.

---

## 0. Headline numbers

| | DSV4.1 Flash (MXFP4 experts + Q8 rest) | GLM-5.3 (Q4_K) |
|---|---|---|
| graph nodes per token (`ggml_cgraph.nodes`) | **≈ 5.2 k** (3.4 k computed + ~1.8 k views/reshapes) | **≈ 6.2 k** (4.06 k computed + ~2.1 k views) |
| computed ops per token (one `ggml_barrier` each) | **≈ 3 415** | **≈ 4 057** |
| `MUL_MAT` + `MUL_MAT_ID` per token | **≈ 588** | **≈ 1 104** (1 062 of them pack src1) |
| barriers per token, 32 threads (`ggml_barrier` calls) | **≈ 4 005** | **≈ 5 123** |
| src1 re-quantizations per token (same activation, per op) | **≈ 588** | **≈ 1 062** |
| bytes of weights read per token | **≈ 12.7 GB** | **≈ 23.1 GB** |
| bytes per computed node | 3.7 MB | 5.7 MB |
| nodes that run scalar/ref code (count) | ≈ 2 670 (78 %) | ≈ 2 950 (73 %) |
| share of token time spent in barriers (target, see §7) | **≈ 19–38 %** flat (mainline) · **≈ 5 %** hierarchical | **≈ 13–27 %** flat · **≈ 3 %** hierarchical |

The last row was corrected in review (orchestrator): the first version assumed ≈ 200 cycles per barrier
and concluded barriers don't matter for TG. On the 4-socket target that is wrong. Mainline's barrier is
one flat atomic counter, so each of the N arrivals is a serialized cross-socket RMW on one cache line
(≈ 140–200 ns per hop-transfer, `target-hardware.md`): ≈ 5 µs at 32 threads, ≈ 10 µs at 64. And
≈ 78 % of the computed nodes are tiny element-wise/scalar ops on one 5 120-float vector, where the
barrier *is* the node's cost; the 3.7–5.7 MB/node average is carried by the ~600–1 100 matmuls.
**Barriers are a real TG lever on the target** (task 009's hierarchical barrier, then node fusion of the
tiny ops), while the byte removals in §8.2 remain the larger one.

---

## 1. Method and evidence

### 1.1 Static

Files read fully or in the relevant part: `src/models/deepseek41.cpp` (1247 l.), `src/models/deepseek4.cpp`
(shared mHC/CSA machinery), `src/models/glm-dsa.cpp` (710 l.), `src/llama-graph.cpp`
(`build_ffn`, `build_moe_ffn`, `build_attn*`, `build_norm`, `build_lora_mm*`),
`src/llama-kv-cache-dsv4.cpp`, `src/llama-kv-cache-dsa.cpp`, and the ggml-cpu implementations of every op
that appears in the graphs (`ggml-cpu.c`, `ops.cpp`, `binary-ops.cpp`, `unary-ops.cpp`, `vec.h`,
`arch/x86/quants.c`, `tiled/tiled.cpp`).

### 1.2 Dynamic (this PR adds one env-gated dump)

`src/llama-context.cpp` (+48 lines): `llama_op_dump()` in `llama_context::graph_compute()` writes one
line per graph node when the env var **`LLAMA_OP_DUMP`** is set (`1` = stderr, anything else = file
prefix). Unset (the default) it returns immediately; it only *reads* the graph (`ggml_graph_n_nodes`,
`ggml_graph_node`), it does not change node order, types or flags. Proof of bit-identity in §1.4.

Why a dump and not `GGML_SCHED_DEBUG`: the scheduler only prints split boundaries, and
`ggml_graph_dump_dot` gives Graphviz, not a countable list. llama's own
`sched_reserve: graph: nodes = X, splits = Y` line gives the total only (§1.3).

### 1.3 Commands and output (trimmed)

Build (first build of this worktree, so full configure + compile):

```
$ bash scripts/snb-build.sh .dev/build-snb llama-cli
snb-build: got C:/.../.dev/build-slots/slot1 (profile snb)
snb-build: OK -> .dev/build-snb/bin                       # exit 0
```

Totals straight from llama (no patch needed), tiny models from task 003
`.dev/models/tiny/`, `-t 1`:

```
$ ../.dev/build-snb/bin/llama-cli -m tiny-deepseek41-f32.gguf -p Hello -n 2 -t 1 --temp 0 --no-warmup -c 256 -st -v
sched_reserve: graph (pp bs=256, tg bs=1): nodes = 532 / 556, splits = 1 / 1, input objects = 5 / 5, input tensors = 18 / 18

$ ../.dev/build-snb/bin/llama-cli -m tiny-glm-dsa-f32.gguf -p Hello -n 2 -t 1 --temp 0 --no-warmup -c 256 -st -v
sched_reserve: graph: nodes = 298, splits = 1, input objects = 4, input tensors = 9
```

(The tiny models are 4 layers: `deepseek41` has compress ratios `{0,1,0,2}`, kv/index sources `{1,3}`,
one Engram layer; `glm-dsa` has 1 dense + 3 MoE layers and full indexers on layers 0 and 2 — i.e. every
layer *archetype* of the real models appears, only dims and role counts differ.)

Graph dumps (`LLAMA_OP_DUMP=<prefix>`, one file per computed graph, `# graph N: n_nodes .. n_compute ..`
header; `n_compute` = nodes that pass the two skips in `ggml_graph_compute_thread`,
`ggml-cpu.c:3286-3297`):

```
$ LLAMA_OP_DUMP=ds41 ../.dev/build-snb/bin/llama-cli -m tiny-deepseek41-f32.gguf -p "Hello world" -n 3 ...
ds41.004.txt: # graph 4: n_nodes 556 n_compute 365 batched 0      <- steady-state TG graph
$ LLAMA_OP_DUMP=glm  ../.dev/build-snb/bin/llama-cli -m tiny-glm-dsa-f32.gguf  -p "Hello world" -n 3 ...
glm.002.txt:  # graph 2: n_nodes 298 n_compute 193 batched 0
```

Steady-state op histogram (computed nodes only, tiny `deepseek41` / `glm-dsa`):

```
     55 MUL_MAT          50 MUL_MAT
     45 MUL              22 MUL
     30 RMS_NORM         17 RMS_NORM
     24 UNARY            16 ADD
     28 ADD              12 ROPE
     22 GET_ROWS          9 MUL_MAT_ID
     19 SCALE             9 CONT
     19 CONT              8 CONCAT
     14 ROPE              7 SET_ROWS
     12 MUL_MAT_ID        7 GLU
     10 SET_ROWS          7 GET_ROWS
     10 CONCAT            4 TOP_K_MASK
      8 DSV4_HC_COMB      4 FLASH_ATTN_EXT
      7 GLU               3 UNARY / SUM_ROWS / DIV / CLAMP / ARGSORT
      7 DSV4_HC_PRE       2 TOP_K / SCALE / NORM / LIGHTNING_INDEXER
      7 DSV4_HC_POST      1 DUP
      6 ARGSORT
      6 CPY
      5 SQRT
      4 ROPE_BACK
      4 FLASH_ATTN_EXT
      3 SUM_ROWS
      2 TOP_K / SOFT_MAX / REPEAT / LIGHTNING_INDEXER
      1 FILL / CLAMP
```

### 1.4 Bit-identity of the dump

Baseline binary = `C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/build-snb-msvc/bin/llama-cli.exe`
(build `b3-2c6d624`). `git diff --stat 2c6d624 1ea4fcd -- src ggml common tools` is empty, so that binary
is the same engine source as this branch minus the dump.

```
$ for m in deepseek41 glm-dsa; do
    base/llama-cli.exe -m tiny-$m-f32.gguf -p "The quick brown fox jumps over" -n 24 -t 1 --temp 0 --top-k 1 --no-warmup -c 512 -st
    .dev/build-snb/bin/llama-cli -m tiny-$m-f32.gguf ...same args...
    LLAMA_OP_DUMP=1 .dev/build-snb/bin/llama-cli ...same args...
  done
md5 of the token text (banner/build-id line excluded):
base-deepseek41  c3625593147ed73ca846ecfe7c52013e
new-deepseek41   c3625593147ed73ca846ecfe7c52013e
dump-deepseek41  c3625593147ed73ca846ecfe7c52013e
base-glm-dsa     bfd28d87254ea9070131ee858abbf6e4
new-glm-dsa      bfd28d87254ea9070131ee858abbf6e4
dump-glm-dsa     bfd28d87254ea9070131ee858abbf6e4
```

Identical text (24 greedy tokens each), with and without the dump. Under the ISA oracle:

```
$ sde.exe -snb -- .dev/build-snb/bin/llama-cli -m tiny-deepseek41-f32.gguf -p Hello -n 2 -t 1 ... ; echo $?
0
$ sde.exe -snb -- .dev/build-snb/bin/llama-cli -m tiny-glm-dsa-f32.gguf  -p Hello -n 2 -t 1 ... ; echo $?
0
```

### 1.5 Graph-changing flags found while reading

| flag | default | effect on the graph |
|---|---|---|
| `LLAMA_DSV41_SPARSE` (`deepseek41.cpp:14,18-21`, read at `:953`) | **on** (`dsv41_env_on` returns true when unset) | on: fused `LIGHTNING_INDEXER` + `ggml_top_k`, then the gather branch of `build_attention41` (FA over `[window │ top-k rows]`, `:812-860`); off: unfused indexer (mul_mat+relu+mul+sum_rows), `TOP_K_MASK` per layer and dense FA over `[window │ all compressed rows]` (`:862-885`). Measured on the tiny model: **556/365 nodes (on) vs 562/371 (off)** |
| `-ctk/-ctv q8_0` (+ `LLAMA_ATTN_ROT_DISABLE`) | f16 KV | quantized KV stores the window Hadamard-rotated: +1 `mul_mat`-with-`GGML_HINT_SRC0_IS_HADAMARD` per rotation point, executed as FWHT (`ggml-cpu.c:1349`, `ops.cpp:12810`), not a real matmul. Measured: **598/379 nodes vs 556/365** (+14 matmul nodes for 4 layers) |
| `cparams.fused_dsv4_hc_pre/comb/post` (`llama-context.cpp:315-317`, on) | on | on: 3 fused ops per mHC sublayer; off: ≈ +414 nodes/layer (`deepseek4.cpp:291-345, 395-410, 422-450`) — the Sinkhorn loop alone is 160 graph nodes (20 iterations × 8) against 1 fused `DSV4_HC_COMB` |
| `cparams.fused_top_k_mask` (`llama-context.cpp:319-320`, on) | on for indexer models | one `TOP_K_MASK` node instead of fill/view/set_rows/view/add (6 nodes) per DSA layer (`llama-graph.cpp:3668-3713`) |
| `--ple` / lazy Engram table (`deepseek41.cpp:152-175`, `TENSOR_READ_LAZY`) | table present in GGUF | adds 1 `GET_ROWS` + 20 nodes per Engram layer; lazy only adds the host-side prefetch (`llama_prefetch_rows`, `:381-383`), not a node |
| `LLAMA_MOE_RANDOM_ROUTING` | off | benchmark only, replaces the router output with a random-id input tensor |

---

## 2. DSV4.1 Flash — per-layer inventory

All 40 layers are MoE. Layer roles from the config (`docs/research/models.md` §1.2):
`compress_ratio` 0 on layers 0–1, 2 on 2–19, 1 on 20–39; kv sources `{2,8,14,20}`; indexer/top-k sources
`{2,8,14,20,24,28,32,36}`; candidate-block source 20; Engram on layers 1 and 14.

### 2.1 Common part, every layer — 70 computed nodes

**mHC (hyper-connections), 26 nodes/layer** — `deepseek4.cpp:281-470`, fused ops from
`llama-context.cpp:315-317`:

| nodes | op | tensors (real dims) | kernel on SNB |
|---|---|---|---|
| 2 | `RMS_NORM` | [20480,1] over `flatten(x)` (`deepseek4.cpp:369`) | scalar sum + `vec_scale` (`ops.cpp:4266`) |
| 2 | `MUL_MAT` | `hc_attn_fn`/`hc_ffn_fn` F32 [24,20480] → [24,1] | f32 GEMV, AVX1 (`vec_dot_f32`, `vec.cpp`) |
| 2 | `DSV4_HC_COMB` | F32 [4,4,1], 20 Sinkhorn iters | scalar (`ops.cpp:11560`) |
| 2 | `DSV4_HC_PRE` | x [5120,4,1] × w [4,1] → [5120,1] | scalar (`ops.cpp:11701`) |
| 2 | `DSV4_HC_POST` | x [5120,1] + residual [5120,4,1] | scalar (`ops.cpp:11859`) |
| 8 | `MUL`, `ADD` ×4 | [4,1] affine (scale, base) for pre/post | scalar (`binary-ops.cpp:28`) |
| 4 | `UNARY(sigmoid)`, `SCALE` ×2 | [4,1] sigmoid / `scale_bias` | scalar (`vec.h:965`, `vec.h:738`) |

The four `[4,1]`-tensor nodes per mixes call are pure latency: ~8 threads' worth of work spread over 32
threads, behind a barrier each.

**Attention core, 17 nodes** — `deepseek41.cpp:627-900`:

| nodes | op | tensors | bytes/token (Q8_0) |
|---|---|---|---|
| 1+1 | `RMS_NORM`,`MUL` | attn_norm [5120,1] | — |
| 1 | `MUL_MAT` | `wq_a` [5120,1280] → [1280,1] | 6.96 MB |
| 1+1 | `RMS_NORM`,`MUL` | q_a_norm [1280] | — |
| 1 | `MUL_MAT` | `wq_b` [1280,32768] → [64,512,1] | 44.5 MB |
| 1 | `ROPE` | q, 64-d rope part, YaRN | scalar |
| 1 | `MUL_MAT` | `wkv` [5120,512] → [512,1] | 2.8 MB |
| 1+1 | `RMS_NORM`,`MUL` | kv_norm [512] | — |
| 1 | `ROPE` | kv (compressed-rope base 1.6e5) | scalar |
| 1 | `SET_ROWS` | `cpy_k` into the 128-token SWA ring (`llama-kv-cache-dsv4.cpp:2054`) | — |
| 1 | `FLASH_ATTN_EXT` | 64 heads × [512+64], window ≤ 128 keys | `ops.cpp:8973` |
| 1 | `ROPE_BACK` | de-rope the output (64-d) | scalar |
| 1 | `MUL_MAT` | `wo_a`, 8 block-diagonal groups [4096,1024] | 35.7 MB |
| 1 | `CONT` | `cont_2d(permute(...))` of the grouped output | — |
| 1 | `MUL_MAT` | `wo_b` [8192,5120] → [5120,1] | 44.5 MB |

**MoE FFN, 27 nodes** — router `llama-graph.cpp:2429-2540`, experts `:2560-2680`,
`build_moe_ffn` call at `deepseek41.cpp:1085`, shared expert `build_ffn(..., LLM_FFN_PAR)` at `:1107`:

| nodes | op | detail | bytes/token |
|---|---|---|---|
| 1+1 | `RMS_NORM`,`MUL` | ffn_norm [5120] | — |
| 1 | `MUL_MAT` | `ffn_gate_inp` [5120,384] BF16, `GGML_PREC_F32` acc (`deepseek41.cpp:205`) | 3.93 MB |
| 2 | `UNARY(softplus)`,`SQRT` | `sqrtsoftplus` scoring (`llama-graph.cpp:2469`) | scalar |
| 1 | `ADD` | `+ ffn_exp_probs_b` (or `_vl` for image tokens) | — |
| 1 | `ARGSORT` | `argsort_top_k` over 384 → 6 ids | scalar `std::sort` (`ops.cpp:8848`) |
| 1 | `GET_ROWS` | probs at the 6 ids → weights [1,6,1] | — |
| 1 | `SUM_ROWS` | weights sum (only because `n_expert_used > 1`) | vec |
| 1 | `SCALE` | `scale_bias(x,1,1e-20)` — DS4.1-specific (`llama-graph.cpp:2503`) | — |
| 1 | `DIV` | weights / sum | scalar |
| 1 | `SCALE` | × `routed_scaling_factor` 1.5 | vec |
| 3 | `MUL_MAT_ID` | `ffn_up/gate/down_exps` [5120,2304] / [2304,5120], 6 of 384 experts | 112.8 MB (MXFP4) |
| 1 | `GLU(swiglu_clamp)` | `ggml_swiglu_clamp(cur, up, 10.0)` (`deepseek41.cpp:1103`) | scalar (`ops.cpp:3690`) |
| 1 | `MUL` | × router weights | scalar |
| 5 | `ADD` | aggregate the 6 expert views (`llama-graph.cpp:2660-2670`) | scalar |
| 4 | `MUL_MAT`+`GLU` | shared expert `up/gate/down_shexp` [5120,2304] | 37.6 MB |
| 1 | `ADD` | `moe_out + ffn_shexp` | scalar |

### 2.2 Compressed-KV and indexer deltas

| role (layers) | extra nodes | where |
|---|---|---|
| **comp source** `kv_src==il` (2, 8, 14, 20 → 4 layers) | **25**: `MUL_MAT`(comp_wkv), `MUL_MAT`(comp_wgate, ratio 2 only; `FILL` for ratio 1), `CONCAT`×2, `GET_ROWS`×3, `CONT`×3, `SET_ROWS`×3, `SOFT_MAX`, `MUL`, `SUM_ROWS`, `RMS_NORM`+`MUL` (comp_norm), `ROPE`×2, `MUL_MAT`(indexer_attn_k), `RMS_NORM`+`MUL` (indexer_k_norm), `CONCAT` | `deepseek41.cpp:640-700` |
| **comp consumer** `kv_src!=il` (34 layers) | **1**: `CPY` copying the source layer's new compressed row into the local mirror, only on the first consumer after a source (layers 3, 9, 15, 21) | `deepseek41.cpp:706-709` |
| **indexer/top-k source** (8 layers) | **8**: `MUL_MAT`(indexer_attn_q_b), `ROPE`, `MUL_MAT`(indexer_proj), `SCALE`, `LIGHTNING_INDEXER`, `TOP_K`, `CONT`, `CPY`(cast ids→f32) | `deepseek41.cpp:735-800` |
| **gather** (all 38 compressed layers) | **7**: `GET_ROWS`(comp_k), `CPY`(cast→cache type), `CONCAT`(raw‖comp k), `GET_ROWS`(mask rows), `CPY`, `CONCAT`(mask), `FLASH_ATTN_EXT` | `deepseek41.cpp:812-860` |
| once per top-k source | **2**: `ARGSORT` + `GET_ROWS` (deterministic ordering, memoized) | `deepseek41.cpp:819-826` |
| **candidate source** (layer 20) | **4**: `POOL_1D`(block max), `ADD`(cand_pin), `TOP_K`, `CONCAT` | `deepseek41.cpp:766-780` |
| **candidate consumers** (21–39, 19 layers) | **6**: `CONT`(bsel), `FILL`, `CONT`(block view), `FILL`, `SET_ROWS`, `ADD` | `deepseek41.cpp:782-802` |
| **Engram** (layers 1, 14) | **20**: `MUL_MAT`(engram_kv [6144,25600]), `CONT`×2, `REPEAT`, `RMS_NORM`×2, `MUL`×2, `SUM_ROWS`, `SCALE`, `UNARY(neg)`, `CLAMP`, `SQRT`, `UNARY(step)`, `SCALE`, `MUL`, `UNARY(sigmoid)`, `MUL`, `ADD` | `deepseek41.cpp:540-600` |

### 2.3 Per-token total [est from §2.1–2.2 + the measured histogram]

```
40 layers ×  70 (mHC 26 + attention 17 + MoE 27)        = 2800
38 layers ×   7 (gather block)                          =  266
19 layers ×   6 (candidate consumer)                    =  114
 4 layers ×  25 (comp source)                           =  100
 8 layers ×   8 (indexer source)                        =   64
 2 layers ×  20 (Engram)                                =   40
 8 ×  2      (gather-sel, per top-k source)             =   16
 7 fixed     (embd, Engram ids, hc_init, hc_out, result_norm ×2, result_output)
  +  1 × 4   (candidate source, layer 20)
  +  4 × 1   (comp mirror copies)
                                                        ------
computed nodes / token                                 ≈ 3415
+ views/reshapes/permutes (≈ 52 % extra, from 556/365)  ≈ 1780
total graph nodes / token                              ≈ 5196
```

`MUL_MAT`/`MUL_MAT_ID` per token: 14/layer (2 mHC, 5 attention, 7 FFN) → 560, plus
≈ 4 on the 4 comp sources and 2 on the 8 indexer sources → **≈ 588**. Hadamard rotation nodes
(quantized KV) are `MUL_MAT` in the graph but execute as FWHT and take no internal barrier
(`ggml-cpu.c:1347-1351`).

Barriers per token (T ≥ 2): **3415 (one per computed node, `ggml-cpu.c:3313`) + 588 (src1 pack,
`ggml-cpu.c:1473` and `:1820`) + 1 (end of graph, `:3324`) ≈ 4005**.

Nodes that run scalar or reference code: 3415 − (588 matmul + 40 `SCALE` + ~120 `SUM_ROWS`/`SOFT_MAX`)
≈ **2 560 (75 %)**. They carry < 0.1 % of the bytes.

---

## 3. GLM-5.3 — per-layer inventory

78 layers: 3 dense (0–2) + 75 MoE; the DSA indexer runs on 21 layers `{0,1,2,6,10,…,74}`, the other 57
reuse the previous top-k (`glm-dsa.cpp:236-262`). No mHC in GLM-5.3 (that is GLM-5.3-Flash).

### 3.1 Attention (MLA), 21 nodes/layer — `glm-dsa.cpp:330-420`

| nodes | op | tensors | bytes/token (Q4_K) |
|---|---|---|---|
| 1+1 | `RMS_NORM`,`MUL` | attn_norm [6144,1] | — |
| 1 | `MUL_MAT` | `wq_a` [6144,2048] | 7.1 MB |
| 1+1 | `RMS_NORM`,`MUL` | q_a_norm [2048] | — |
| 1 | `MUL_MAT` | `wq_b` [2048,16384] → 64 heads × 256 | 18.9 MB |
| 1 | `MUL_MAT` | `wk_b` [192,512×64] (absorption) | 3.5 MB |
| 1 | `ROPE` | q_pe (64-d interleaved) | scalar |
| 1 | `CONCAT` | `Qcur = q_nope_absorbed ‖ q_pe` | — |
| 1 | `MUL_MAT` | `kv_a_mqa` [6144,576] | 2.0 MB |
| 1+1 | `RMS_NORM`,`MUL` | kv_a_norm [512] | — |
| 1 | `ROPE` | k_pe | scalar |
| 1 | `CONCAT` | `Kcur = kv_cmpr ‖ k_pe` | — |
| 1 | `SET_ROWS` | `cpy_k` into the MLA latent cache | — |
| 1 | `TOP_K_MASK` | mask ← top-k ids (fused, `llama-graph.cpp:3668`) | scalar (`ops.cpp:11882`) |
| 1 | `FLASH_ATTN_EXT` | 64 heads over 2048 selected cells + latent V | `ops.cpp:8973` |
| 1 | `MUL_MAT` | `wv_b` (de-absorb) | 4.7 MB |
| 1 | `CONT` | un-permute the FA output | — |
| 1 | `MUL_MAT` | `wo` [16384,6144] | 56.6 MB |
| 1 | `ADD` | `ffn_inp = attn_out + inpSA` | — |

### 3.2 DSA lightning indexer, +14 nodes on the 21 full layers — `glm-dsa.cpp:250-320`

`MUL_MAT`(indexer_k)→`NORM`+`MUL`+`ADD` (non-RMS `LayerNorm`, `llama-graph.cpp:2026`)→`ROPE`→
`MUL_MAT`(FWHT, `self_k_rot_lid`)→`SET_ROWS`(indexer K cache)‖`MUL_MAT`(indexer_q_b)→`ROPE`→`MUL_MAT`
(FWHT)→`MUL_MAT`(indexer_proj)→`SCALE`(1/√(128·32) pre-scale)→`LIGHTNING_INDEXER`→`TOP_K`. The 57
shared-indexer layers contribute only the `TOP_K_MASK` + `CONT` of §3.1.

### 3.3 FFN

**MoE (75 layers), 28 nodes** — `glm-dsa.cpp:452-474` + `llama-graph.cpp:2429-2680`:
`RMS_NORM`,`MUL`(ffn_norm); `MUL_MAT`(gate) BF16 [6144,256]; `UNARY(sigmoid)`; `ADD`(bias);
`ARGSORT`; `GET_ROWS`; `SUM_ROWS`; `CLAMP`; `DIV`(normalize); `MUL_MAT_ID`×3 (8 of 256 experts,
`ffn_gate_up_exps` merged tensor is *not* in today's GGUFs); `GLU`; `MUL`(×weights); `ADD`×7 (expert
aggregation); shared expert = `MUL_MAT`×3 + `GLU`; `ADD`(moe+shared); `ADD`(l_out).
Bytes: routed 169.9 MB + shared 21.2 MB + gate 3.1 MB = 194.2 MB.

**Dense (3 layers), 7 nodes**: `RMS_NORM`,`MUL`; `MUL_MAT`(gate) [6144,12288]; `MUL_MAT`(up);
`GLU`; `MUL_MAT`(down); `ADD`(l_out). Bytes: 3 × [12288,6144] = 127 MB + attention 92.8 MB.

### 3.4 Per-token total [est]

```
78 layers ×  21 (attention incl. ffn_inp ADD)           = 1638
75 layers ×  28 (MoE FFN)                               = 2100
 3 layers ×   7 (dense FFN)                             =   21
21 layers ×  14 (indexer)                               =  294
 4 fixed    (embd, result_norm ×2, result_output)
                                                        ------
computed nodes / token                                 ≈ 4057
+ views (≈ 52 %)                                        ≈ 2110
total graph nodes / token                              ≈ 6170
```

`MUL_MAT`/`MUL_MAT_ID` per token: 14 on each MoE layer (6 attention + 7 FFN, of which 3 are
`MUL_MAT_ID`) → 1 050, + 3 on each of the 18 indexer MoE layers (the 2 FWHT rotations are `MUL_MAT`
nodes too but execute as FWHT and take no pack barrier, `ggml-cpu.c:1347-1351`) → **≈ 1 104** graph
matmul nodes, of which **1 062 pack src1**. Dense layers: 9 each.

Barriers/token ≈ **4057 (nodes) + 1062 (packs) + 1 ≈ 5120**.

### 3.5 MTP layer (`num_nextn_predict_layers = 1`)

`glm-dsa.cpp:496-700` builds a full extra block (`mtp_*` names): ≈ 21 attention + 28 MoE + 6 head nodes
≈ **55 nodes** and ~13 matmuls, i.e. +1.4 % nodes for a draft step that proposes `n_max` tokens. It is
not part of a plain TG graph and is out of scope here, but it is the same inventory.

---

## 4. Kernel map: what actually runs on SNB, per op

"SNB" = what this build (`GGML_AVX=ON GGML_SSE42=ON`, no AVX2/FMA/F16C/BMI) executes.

| op(s) | implementation | SNB verdict |
|---|---|---|
| `MUL_MAT` (Q8_0) | `ggml-cpu.c:1341` → `ggml_vec_dot_q8_0_q8_0` AVX1 branch `arch/x86/quants.c:1472` | **AVX1 GEMV**, 2 blocks/iter, `mul_add_epi8_sse` sign trick + 256-bit mul/add. Good. |
| `MUL_MAT` (MXFP4) | `quants.c:1047` (`#elif defined __AVX__`) | **AVX1 GEMV**, `pshufb` LUT + `mul_sum_i8_quad_float`, 2 blocks (64 weights)/iter. Present but not tuned (no multi-row, per-block `GGML_CPU_FP16_TO_FP32` on the Q8_0 scale). Task 008 replaces it. |
| `MUL_MAT` (Q4_K/Q5_K/Q6_K) | `quants.c:2251 / :2443 / :2639` | **AVX1 GEMV** with scalar scale unpacking + `pmaddwd` |
| `MUL_MAT` (F8_E4M3) | `quants.c:1224` | **scalar** on SNB (only AVX512F/AVX2 branches) with a 256-entry table lookup per element |
| `MUL_MAT` (F32/BF16) | `vec.cpp` / `vec.h` type traits | AVX1 for F32; BF16 dot via `pmovzxwd`+`pslld` (`vec.cpp:139`) |
| `MUL_MAT` src1 pack | `ggml-cpu.c:1412-1466` → `quantize_row_q8_0` (`quants.c:314`, AVX1 ✓) or `quantize_row_q8_K` (**`quants.c:505` = the scalar ref, always**) | Q8_0 pack AVX1-fast; **Q8_K pack is scalar** → every K-quant GEMV in a Q4_K/Q5_K/Q6_K model pays a scalar pass over the activation, incl. the bsums |
| `MUL_MAT` tiled (PP) | `tiled/tiled.cpp:1209`, needs `src1->ne[1] >= 8` (`:1202-1205`) | not used at TG; it *is* the PP path and has its own explicit AVX1 microkernel (`tiled-kernel.cpp:404-504`) |
| `MUL_MAT` hadamard | `ggml-cpu.c:1349` → `ops.cpp:12810` FWHT, `GGML_F32_VEC` | AVX1 ✓ (O(n log n), no internal barrier) |
| `MUL_MAT_ID` | `ggml-cpu.c:1693`: per-expert row mapping, per-thread `src1` gather, per-expert chunk stealing, `ggml_barrier` at `:1820` | generic; per-expert `vec_dot` inherits the row above. No fused up/gate. |
| `FLASH_ATTN_EXT` | `ops.cpp:8973` (one chunk), `kq_vec_dot` per key row `:9122`, V via `ggml_vec_mad_f16_f32` `:9153` | generic; for an F16 KV cache the V accumulation goes through the **256 KB `ggml_table_f32_f16` lookup** (`simd-mappings.h:159-175`), i.e. the §3.2 trap. Q8_0 KV uses the quantized `vec_dot` for KQ and the same table path for V. |
| `LIGHTNING_INDEXER` | `ops.cpp:12909` | **scalar**; per row `k_to_float(row, k_row_f32, n_embd)` into a per-thread F32 scratch (`:12954`, `:12971`) and one `ggml_vec_dot_f32` per head, then `score + mask` for **every** KV row (masked rows included). No SIMD across heads, no early skip of masked blocks. |
| `RMS_NORM` | `ops.cpp:4230`; sum of squares scalar (`:4266-4269`, `// TODO: optimize`), then `ggml_vec_scale_f32` (`vec.h:738`, AVX1) | half scalar; the `RMS_NORM+MUL` compute-time fusion (`ggml-cpu.c:3224-3250`) applies to every norm here (F32 weight) and saves a node's worth of *runtime*, but not the graph node or the barrier |
| `NORM` (GLM indexer k) | `ops.cpp` LayerNorm path via `build_norm(LLM_NORM)` | same shape as above |
| `ADD`/`MUL`/`SUB`/`DIV` | `binary-ops.cpp:28-36` | **scalar on every ISA** (templated element loop, no SIMD). ~200 of DSV4.1's nodes/token are here. |
| `GLU(swiglu_clamp/split)` | `ops.cpp:3690` | **scalar** |
| `UNARY` (sigmoid, softplus, step, neg, abs) | `unary-ops.cpp:273-300` (templated `unary_op<op>`), `vec.h:965` | **scalar**, `expf` per element |
| `SQRT`, `CLAMP` | `unary-ops.cpp:285`, `ops.cpp:6250` | scalar |
| `SOFT_MAX` | `ops.cpp:5940` | `ggml_vec_max/sum/soft_max_f32` (AVX1) for the f32 body |
| `SUM_ROWS` | `ops.cpp:1490` | `ggml_vec_sum_f32` (AVX1) |
| `SCALE` | `vec.h:738` | `GGML_F32_VEC` (AVX1) |
| `TOP_K` | `ops.cpp:8935`, `std::partial_sort` `:8942` | **scalar**, `O(n log k)` with an indirect comparator |
| `ARGSORT` | `ops.cpp:8848`, `std::sort` `:8873` | **scalar** |
| `TOP_K_MASK` | `ops.cpp:11882` | **scalar**, writes the whole `[n_kv, n_tokens]` F16 mask per layer |
| `DSV4_HC_PRE/COMB/POST` | `ops.cpp:11701 / 11560 / 11859` | **scalar** float loops; `HC_COMB` does `n_iter` (20) Sinkhorn sweeps of a 4×4 matrix in scalars |
| `GET_ROWS` | `ops.cpp:5386` (`_q`, `_f16`, `_bf16`, `_f32`) | f32 rows = `memcpy` per row; quantized rows = **ref dequant to F32** (`:5388-5430`) |
| `SET_ROWS` | `ops.cpp:5715` | scalar copy/dequant |
| `CPY`/`CONT`/`CAST` | `ops.cpp:526` (`ggml_compute_forward_dup`) | `memcpy`; f16↔f32 via the 256 KB table |
| `CONCAT`, `REPEAT`, `FILL` | `ops.cpp:1965`, `:1819`, `:2222` | row copies / `memset`-like |
| `ROPE`, `ROPE_BACK` | `ops.cpp` rope f32 | scalar per element, rope cache (no SIMD) |
| `POOL_1D` | `ops.cpp:8106` | scalar |
| `PERMUTE`, `VIEW`, `RESHAPE`, `TRANSPOSE` | skipped by the compute loop (`ggml-cpu.c:3286-3290`) | free, but they *are* ~35 % of the graph nodes (allocation/first-touch cost only) |

Consequence for the fusion plan: **the only byte-carrying ops are the matmuls and FA.** Everything else
is a fixed overhead of ~1–5 µs per node across 32 threads, spread over ~2 800–3 000 nodes.

---

## 5. src1 re-quantization (the "same activation packed N times" problem)

Every `MUL_MAT` with an F32 `src1` packs the activation into `vec_dot_type` **per op** into that op's
`wdata` (`ggml-cpu.c:1412-1466`), and `MUL_MAT_ID` does the same for the whole (expert-expanded)
activation tensor (`:1758-1790`) — each with a `ggml_barrier` (`:1473`, `:1820`) that exists mainly to
publish the packed buffer.

Counts per layer, DSV4.1 (`deepseek41.cpp:1030-1115`), all of these read the *same* 5120-float vector:

| activation | consumers | packs |
|---|---|---|
| after `attn_norm` | `wq_a`, `wkv` (+ `comp_wkv`, `comp_wgate` on source layers, + `indexer_attn_k`, `indexer_proj` on indexer layers) | 2 … 6 |
| after `ffn_norm` | `ffn_gate_inp`, `ffn_up_exps`, `ffn_gate_exps`, `ffn_up_shexp`, `ffn_gate_shexp` | 5 |
| MoE down input (per expert, [2304,6]) | `ffn_down_exps` | 1 |
| q_nope/attn out | `wk_b`/`wo_a` inputs | 1 each |

≈ **14.7 packs per layer** ⇒ ≈ **588 packs/token**. GLM: `attn_norm`→`indexer_k`+`q_a` (2), `qr`→`q_b`,
`kv_a_norm`, `ffn_norm`→`gate_inp`+`up_exps`+`gate_exps`+shared(2) (5), MoE down (1), `fattn_mla`/`wo`
inputs (2) ⇒ **≈ 13.6/layer ⇒ ≈ 1 060/token** (measured 14.75 graph matmuls/layer on the tiny model,
minus the 2 FWHT nodes per indexer layer, which do not pack).

Cost per pack: for Q8_0 weights the activation is packed to Q8_0 with the AVX1 `quantize_row_q8_0`
(`quants.c:314`); for Q4_K/Q5_K/Q6_K weights it is packed to **Q8_K with the scalar reference**
(`quants.c:505-507` — the x86 file wires `quantize_row_q8_K` straight to `quantize_row_q8_K_ref`, no
AVX path at all). Q8_K also computes 16 `bsums` per 256-element block, i.e. ~4× the scalar work of Q8_0.
For GLM at Q4_K that is ≈ 1 060 scalar quantization passes of 6144 floats per token ≈ 6.5 M float ops —
≈ 0.5–1 % of the token budget, and one barrier each.

---

## 6. Bytes per node (D26 profile / Q4_K)

Per layer, DSV4.1 (Q8_0 everywhere except MXFP4 experts, `docs/research/models.md` §1.3):

| op | tensor | params | bytes/token |
|---|---|---|---|
| `MUL_MAT` | `wq_a` | 6.55 M | 6.96 MB |
| `MUL_MAT` | `wq_b` | 41.9 M | 44.5 MB |
| `MUL_MAT` | `wkv` | 2.62 M | 2.8 MB |
| `MUL_MAT` | `wo_a` (8 groups) | 33.6 M | 35.7 MB |
| `MUL_MAT` | `wo_b` | 41.9 M | 44.5 MB |
| `MUL_MAT_ID` ×3 | routed experts, 6 of 384 | 212.3 M | 112.8 MB (MXFP4, 4.25 bpw) |
| `MUL_MAT` ×3 | shared expert | 35.4 M | 37.6 MB |
| `MUL_MAT` | `ffn_gate_inp` (BF16) | 3.93 M | 3.93 MB |
| `MUL_MAT` ×2 | mHC (`hc_attn_fn`, `hc_ffn_fn`, F32 [24,20480]) | 0.98 M | 3.93 MB |
| **per layer** | | 379 M | **292.8 MB** |

Plus per token: lm_head 0.70 GB (Q8_0), Engram `wkv` 0.33 GB (2 layers × 157 M), indexer weights 8 ×
5.7 MB, compressor weights 4 × 5.6 MB, 48 Engram table rows (≈ 12 KB, random). **Total ≈ 12.7 GB/token.**

GLM-5.3 at Q4_K, per MoE layer: attention 92.8 MB (`q_a` 7.1, `q_b` 18.9, `kv_a_mqa` 2.0, `wk_b` 3.5,
`wv_b` 4.7, `wo` 56.6) + routed 8/256 experts 169.9 MB + shared 21.2 MB + gate 3.1 MB = **287 MB**;
× 75 = 21.5 GB; 3 dense layers 0.66 GB; indexers 0.11 GB; lm_head 0.78 GB (Q6_K). **Total ≈ 23.1 GB/token.**

Bytes per *computed* node (average): DSV4.1 3.7 MB, GLM 5.7 MB — but the bytes sit in the ~600–1 100
matmul nodes; the other ~78 % of nodes are tiny element-wise ops where a 4-socket barrier (≈ 1.25 µs
hierarchical, ≈ 5–10 µs flat) dominates. See §7 (corrected in review).

---

## 7. The barrier budget, computed

`ggml_barrier` (`ggml-cpu.c:585-616`) returns immediately when `n_graph == 1` (`:586-590`), so all of
this is **only relevant with ≥ 2 threads** — i.e. always, on the target (32–64 threads). Sources:

1. **one per computed node** — `ggml-cpu.c:3313-3314` (`if (node_n + 1 < cgraph->n_nodes) ggml_barrier`);
2. **one per `MUL_MAT`/`MUL_MAT_ID`** that packs src1 — `ggml-cpu.c:1473`, `:1820`;
3. **one per split end** — `:3324`;
4. NUMA: the ticket-spin barrier is intra-process; every one of the above becomes a cross-socket
   round-trip when the pool spans 4 nodes (PLAN §1: remote ≈ 4 GB/s per 8 threads).

| | DSV4.1 | GLM-5.3 |
|---|---|---|
| (1) node barriers | 3 415 | 4 057 |
| (2) pack barriers | 588 | 1 062 |
| (3) split end | 1 | 1 |
| **total per token** | **≈ 4 005** | **≈ 5 123** |
| flat barrier (mainline), 32 thr ≈ 5 µs | 20 ms = **19 %** of 106 ms | 26 ms = **13 %** of 192 ms |
| flat barrier, 64 thr (HT) ≈ 10 µs | 40 ms = **38 %** | 51 ms = **27 %** |
| hierarchical barrier ≈ 1.25 µs (task 009) | 5.0 ms = **4.7 %** | 6.4 ms = **3.3 %** |
| hierarchical + tiny-node fusion (÷3 nodes) | 1.7 ms = **1.6 %** | 2.1 ms = **1.1 %** |

Token time = 120 GB/s design budget (106 ms / 192 ms). Flat-barrier cost = N arrivals × ~150 ns
serialized cross-socket line transfers (`target-hardware.md` line handoff 140–200 ns); hierarchical
≈ 1–1.5 µs from the same doc. Not included: load imbalance at each barrier (the slowest thread sets the
pace), which adds to all rows. *(Corrected in review; the first version used 200 cycles/barrier and got
0.2–0.5 %.)* Conclusions:

* **Barrier cost is a TG lever on the 4-socket box**: the hierarchical barrier (task 009) is worth
  ≈ 15–30 % of token time vs mainline's flat counter; fusing the tiny nodes (mHC = 27 % of DSV4.1's
  nodes) buys another ≈ 2–3 %.
* The barrier budget still matters for **PP** (ubatch ≥ 8 turns matmuls into tiled GEMMs, where each
  node does ~1/`n_layers` of the token's work but takes the same 4 000 barriers — the same 4 000
  barriers then sit next to ~30 ms of work instead of 106 ms, and the per-node *load imbalance*
  dominates), and it is the **unit of cost for the NUMA design** (each cross-node barrier must be
  replaced by 1 per-layer reduce, i.e. ≤ 40 / 78 per token, not 4 000).

The real per-node overhead at batch 1 is the loss of *overlap*: the chain `node → barrier → node` drains
the memory pipeline (DDR3 + QPI latency ≈ 250 cycles) at every sync. With 3.7 MB/node that is another
≈ 0.3 %. So: bytes are the largest lever, the barrier (flat → hierarchical) is the second, node fusion
of the tiny ops the third.

---

## 8. Ranked fusion and inversion candidates

### 8.1 By barriers + overhead removed (useful for PP and for the NUMA sync budget)

| # | candidate | nodes saved (DSV4.1 / GLM per token) | barriers saved | other effects | where |
|---|---|---|---|---|---|
| 1 | **mHC block fusion** (DSV4.1 only): one op for `mixes` (RMSNorm → `hc_fn` GEMV → affine → sigmoid) + one for `hc_pre`, one for `hc_post`, one for Sinkhorn | **−23 / 0** per layer → **−920** | −920 (27 %) | keeps the [5120×4] stream state in registers; removes ~1.6 MB/layer of F32 round-trips (**−64 MB/token**); the 3 existing fused ops (`HC_PRE/COMB/POST`) already prove the pattern | `deepseek4.cpp:281-470`, `ops.cpp:11560-11960` |
| 2 | **routing top-k + norm + scale** (`MUL_MAT(gate_inp)+softplus/sigmoid+bias+argsort+get_rows+sum+clamp+div+scale` → one `topk_moe`) | −8 / −7 per layer → **−320 / −525** | same | removes the worst latency chain of the graph: 8 dependent nodes on [384,1]/[256,1] tensors, each with a full barrier; ik's `iqk_cpu_ops.cpp topk_moe` is the reference shape | `llama-graph.cpp:2429-2540` |
| 3 | **fused MoE up/gate (+SwiGLU)** — one `MUL_MAT_ID` on a merged `[n_embd, 2·n_ff, n_expert]` weight, or `ffn_gate_up_exps` merged at load (D4 repack) | −2 / −2 per layer → **−80 / −150** | −80 / −150 (incl. the pack barrier) | halves the per-expert row gather; removes one full write+read of the [2304×6]/[2048×8] F32 gate/up tensor (**−110 KB/layer DSV4.1, −128 KB/layer GLM**); GLM's graph builder already supports the merged tensor (`glm-dsa.cpp:468`, `llama-graph.cpp:2581`), the GGUFs just do not carry it | `llama-graph.cpp:2560-2620` |
| 4 | **shared src1 pack** (pack the activation once per "activation owner", then run the N matmuls that read it with `src1->type == vec_dot_type`) | 0 | **−588 / −1062** (the pack barrier disappears when no pack is needed) | removes the scalar Q8_K pack for K-quant models (GLM at Q4_K: ≈1 060 scalar passes/token); needs a graph-level "packed activation" node, so it is a graph+scheduler change | `ggml-cpu.c:1412-1473` |
| 5 | **RMSNorm + matmul** (quantize straight out of the norm, never materialise the F32 norm output) | −2 … −5 per layer → **−200** | −200 | saves 20 KB write + 20 KB read per norm (**−4 MB/token**) and folds the `RMS_NORM+MUL` compute-time fusion into it | `ops.cpp:4230`, `ggml-cpu.c:3224` |
| 6 | **attn-out reduce + MoE-input reduce** (PLAN §2.2) | 0 today | 0 today | no reduce exists at batch 1 single-device; this is the NUMA enabler: turns 2 cross-node syncs/layer into 1 and lets the MoE input stay node-local | PLAN §2.1 |
| 7 | **fused indexer top-k** (`LIGHTNING_INDEXER`+`TOP_K`, score in-register, skip fully-masked blocks) | −2 per indexer layer → **−16 / −42** | same | see 8.2 #2 — the byte win is the point, the node win is incidental | `ops.cpp:12909` |

### 8.2 By bytes removed (the actual TG lever)

| # | candidate | bytes saved per token | notes |
|---|---|---|---|
| 1 | **indexer K read + F32 staging** (`LIGHTNING_INDEXER` converts *every* KV row of the indexer cache to F32 in a per-thread scratch, then dots 32 heads one at a time; masked rows are scored and only masked afterwards) | GLM at 128K: K is 21 × 128K × 128 × 2 B = **688 MB read** and the F32 scratch adds ~**1.4 GB write+read** → a fused in-register version does 344 MB (FP8) or 688 MB (F16) total, **saving ≈ 1.4 GB (6 %) of the 23.1 GB** | `ops.cpp:12954, 12971-12977`; DSV4.1 at 128K: 8 indexer layers × ≥ 16K candidates → ≈ 0.5–1 GB |
| 2 | **mHC weights F32 → Q8_0/BF16** (DSV4.1) | 3.93 MB/layer × 40 = **157 MB → 79 MB (BF16) or 42 MB (Q8_0)** | `deepseek41.cpp:184-189`; pure repack (D4), no kernel work |
| 3 | **compressed-KV `comp_k` F32 cast** (DSV4.1 gather path casts the dequantized `get_rows` result to the cache type through F32, 2 `CPY` nodes/layer) | 38 layers × 512 top-k rows × 512 dims × 4 B = **40 MB/token** staged twice | `deepseek41.cpp:838-848` |
| 4 | **`ik` / indexer K cast to F32** on the unfused indexer path (`LLAMA_DSV41_SPARSE=0` or non-F16 mask) | ≈ 38 × n_comp × 128 × 4 B — at 16K candidates ≈ 320 MB/token | `deepseek41.cpp:742-748` |
| 5 | **Engram table stays MXFP8** (not BF16) | 202.8 GB vs 393 GB model size; per token only 48 rows × 256 B ≈ 12 KB, but it decides whether the model fits ×4 in 1 TB | `deepseek41.cpp:152-175` |
| 6 | **`ffn_gate_up_exps` merged at load** | see 8.1 #3 | also removes 1 tensor descriptor + 1 gather per layer |

### 8.3 What I would do first, given the numbers

1. *(Revised in review, see §7.)* §8.1 does buy TG time on the 4-socket box once the barrier is
   hierarchical (tiny-node fusion ≈ 2–3 %), and far more against mainline's flat barrier (task 009 first).
2. The TG levers are all in §8.2 — indexer fusion is worth ~6 % of the GLM token at 128K context, mHC
   weight quantization ~1 % of the DSV4.1 token, and both are cheap.
3. Do not spend M2 budget on a "fusion pass" for its own sake. Spend it on the MXFP4 GEMV (task 008),
   the Q8_K pack (scalar today) and the indexer.

---

## 9. Not verified / open questions

* **Real-model role counts** are from `docs/research/models.md`; the per-layer node counts are [est]
  from the tiny-model archetypes plus the code. A tiny GGUF with the *real* role assignment (4 kv
  sources, 8 indexer sources, candidate blocks, 6-of-384 experts) would make the totals exact. Not done
  here to stay inside the tiny-model budget.
* **No measurement of barrier cost on SNB** — the 200 cycles figure is a design-estimate, not
  uiCA/llvm-mca output; it does not change the conclusion (the share stays < 1.5 % even at 1 µs).
* **`-t 1` only**: all dynamic runs used one thread (D29). Nothing here was timed, and no timing is
  claimed.
* **Prefill (ubatch) graphs** were only counted at bs=256 on the tiny model (532 nodes vs 556 at bs=1
  for DSV4.1); the per-token PP inventory is out of scope.
* **Q8_0 KV** adds ~3.5 FWHT nodes per layer (§1.5). Whether `LLAMA_ATTN_ROT_DISABLE=1` is better on
  SNB (no FWHT, but a scalar `cast` through F32 for the compressed rows, `deepseek41.cpp:867-871`) is a
  measurement for the KV-cache task, not this one.
* Byte figures for MXFP4 assume 4.25 bpw as in `models.md`; the real GGUF's `e8m0` scales add 1/32 byte
  per 32 weights, already included.
* The `ffn_gate_up_exps` merged-tensor path is present in the graph builder but no GGUF in the wild has
  it — merging at load (D4) is the route.

## 10. Follow-ups (out of scope here)

1. `tools/costmodel.py` (task 002) should reproduce §6 from GGUF metadata so the numbers stop being
   hand-maintained.
2. `quantize_row_q8_K` is the scalar reference on x86 (`ggml/src/ggml-cpu/arch/x86/quants.c:505`). An
   AVX1 version (or Q8_0 blocks for K-quants' src1) is worth 0.5–1 % of every K-quant token and removes
   nothing else. Upstreamable.
3. `binary-ops.cpp:28-36` and `unary-ops.cpp` are scalar on all ISAs; the ~200 ADD/MUL nodes per
   DSV4.1 token would each get 4–8× faster with `GGML_F32_VEC` loops. Invisible at batch 1, relevant at
   PP ubatch.
4. `RMS_NORM` sum of squares is still a scalar loop (`ops.cpp:4266`, `// TODO: optimize`) — 5 per layer
   on DSV4.1, 2–3 on GLM.
5. `LIGHTNING_INDEXER` should (a) not convert masked rows, (b) dot 4–8 heads per pass, (c) accept a
   quantized K format directly. This is the single biggest op-level win at long context.
6. The candidate-block restriction in DSV4.1 (`cand_sel`) only *masks* scores; the indexer still scores
   all `n_kv` rows. Restricting the loop to the selected blocks is the point of the hierarchy.
7. `DSV4_HC_COMB` runs 20 scalar Sinkhorn sweeps of a 4×4 matrix, per sublayer, per token (8 per layer)
   — it is ~30 scalar ops each but 2 barriers; a 4-wide vector version would be trivial.
