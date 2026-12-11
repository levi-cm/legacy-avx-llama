# 1–3 parallel streams on Sandy Bridge: decode path, cost model, server defaults (task 036)

`llama-server -np 2..3` puts one token of every active slot into **one ubatch** and runs a single
decode step with `n = 2..3` columns. This note answers three questions with evidence from this tree:

1. does that step stay on the small-`n` kernels (no PP tiling, no per-sequence split, no mask path
   that already costs more than the extra columns)?
2. are the outputs of 3 concurrent greedy requests *identical* to the same 3 prompts run one after
   another?
3. what does it buy on the target, and what should the kit serve?

Answers: **yes** (node-for-node identical graph, only the column counts change), **yes for the two
target archs** and almost for plain GQA (see §6), and **1.4–1.7× aggregate, not 2–3×** — the routed
experts are what dominates these models and they do *not* amortize across streams.

## 1. How to reproduce the trace

Two env-gated dumps, both off by default:

| flag | where | what |
|---|---|---|
| `LLAMA_OP_DUMP=<prefix>` | `src/llama-context.cpp` (task 012) | one file per computed graph: op, dst type, ne0..ne2, src0/src1 type, name |
| `GGML_KERNEL_PATH=<prefix>` | `ggml/src/ggml-cpu/ggml-cpu.c` (this task) | one line per computed `MUL_MAT` / `MUL_MAT_ID` / `FLASH_ATTN_EXT`: op, node, src0 type, **n (columns)**, kernel path (`repack`, `repack+glu`, `plain`), detail |

`GGML_KERNEL_PATH` only reads `getenv` once, only thread 0 writes, and the line is emitted before the
node runs (`plain`) or after it (`repack`) — it changes no arithmetic. The `repack+glu` path is the
fused MoE gate+up+GLU of task 022, which is *not* a `MUL_MAT_ID` dispatch and would otherwise be
missing from the trace.

```
# one loopback server with 3 slots, three requests at once
GGML_KERNEL_PATH=tmp/k_p3 bash scripts/oracle-run.sh --timeout 900 -- \
  bash tmp/serve_probe.sh tiny-deepseek41-f32-mxfp4-moe.gguf par3 64 18041 tr
# the same prompts one at a time with -np 1
GGML_KERNEL_PATH=tmp/k_s1 bash scripts/oracle-run.sh --timeout 900 -- \
  bash tmp/serve_probe.sh tiny-deepseek41-f32-mxfp4-moe.gguf seq1 16 18040 tr
python tmp/analyze_trace.py tmp/k_s1.txt tmp/k_p3.txt     # side-by-side table, exit 0 = no path change
```

The tiny models are the task-003 GGUFs in `.dev/models/tiny/` (`f32` body, `mxfp4` routed experts),
so the SNB repacked kernel is the one that runs. `-c 512 -np 1` / `-c 1536 -np 3`, `-t 1` or `-t 2`,
prompts of different lengths (10/13/15 tokens) so the slots are *not* in lockstep.

## 2. What the server actually does

`llama_kv_cache::init_batch` (`src/llama-kv-cache.cpp:747`) splits the batch with
`llama_batch_allocr::split_equal(n_ubatch, sequential = true, 0)` when the cache has more than one
stream, and with `split_simple(n_ubatch)` for a single stream. Both pack one token of **every**
sequence into the same ubatch and only continue while `(cols + 1) * n_seqs <= n_ubatch`: with
`-ub 512` (default) the decode step of a 3-slot server is **one ubatch of 3 tokens**, not three
ubatches of one. `n_ubatch`/`n_batch` are 512/2048 by default, so nothing is split for 1–3 streams.

Observed on the tiny `deepseek41` (`-np 3`, 3 concurrent requests, 64 tokens each):

* 29 of the decode graphs have `n = 3`, 39 have `n = 2`, 35 have `n = 1` — the slots drift apart as
  requests start and finish, and the step batches whatever is active. There is no per-slot padding:
  a step with 2 active slots is a 2-column step.
* `graph reallocs = 0 / 0` per slot (`sched_reserve` already reserved the worst case), so changing
  the number of active slots does not re-reserve or rebuild buffers.
* the last layer + output head only run for the slots that asked for logits (`n = n_outputs`, e.g.
  `n = 2` in a graph whose other nodes are `n = 3`), i.e. the head's weight traffic is bounded by
  the number of *finished* token positions, a free win.

## 3. Op × n → kernel path

Steady-state decode graph, 1 slot vs 3 slots, tiny models (`f32` body + `mxfp4` experts; the real
d26 GLM profile replaces the `q8_0` rows with `q4_k`, which has no SNB repack yet → task 025).

| op | src0 | nodes (dsv41 / glm-dsa / qwen3moe) | n: 1 slot → 3 slots | kernel path | cost(n=3)/cost(n=1) |
|---|---|---:|---|---|---|
| `MUL_MAT` | q8_0 | 47 / 35 / 17 | 1 → 3 | plain `vec_dot_q8_0_q8_0`, one dot per (row, column) | 3× weights (no amortization) |
| `MUL_MAT` | f32 (MLA absorption, `n_head` in the column dim) | 8 + 2 / 5 + 2 / 3 | 4 → 12, 8 → 24 | plain `vec_dot_f32` | 3× (same rows, 3× columns) |
| `MUL_MAT` | q8_0 (`n_head`-batched) | 4 / 8 / 8 | 2 → 6, 4 → 12 | plain | 3× |
| `MUL_MAT_ID` | **mxfp4** routed experts (down) | 4 / 3 / 4 | 1 → 3 | **R4 repack (SNB)** `ggml_gemv_mxfp4_r4_snb<3>` | **1×** weight bytes (one pass, 3 columns) |
| `MUL_MAT_ID` | **mxfp4** gate+up+GLU (fused, task 022) | 4 / 3 / 4 | 1 → 3 | **R4 repack, fused** `repack+glu` | **1×** weight bytes, one pack, one barrier |
| `FLASH_ATTN_EXT` | f32 K/V (MLA/DSA latent), `kv_rows` for the sparse path | 4 / 4 / — | 1 → 3 | `flash_attn_ext_f16_one_chunk`, per (token, head) row | 3× KV reads (inherent: 3 streams × their own prefix) |
| `FLASH_ATTN_EXT` | q8_0 K/V (plain GQA) | — / — / 4 | 1 → 3 | same, `kq_vec_dot = vec_dot_q8_0_q8_0` | 3× KV reads |

`node counts are per decode graph; every one of them keeps its path when n goes 1 → 3: the analysis
script reports **0 path changes / 0 structural differences** for all three archs
(`tmp/paths_<arch>.md`, one row per node, checked node-by-node). Nothing falls into the PP tiling
path, there is no per-sequence split, and no mask appears that is not there for n = 1.

Per-node detail worth knowing:

* **`n` is the number of GEMV/GEMM columns**, not always the token count: the MLA-absorption
  matmuls carry `n_head` in the column dimension, so 1 token is 4 columns and 3 tokens are 12.
  That is why the SNB kernel's 4-column fast path is not enough on its own for those nodes — they
  are `f32`/`q8_0` (plain path) in every profile, so they re-read their weights per column anyway.
* **Experts are gathered per token** (`MUL_MAT_ID`, `n_ids = top-k`, `n_tokens = n`): the kernel
  groups the `n x top-k` (token, expert) pairs by expert and calls the GEMV once per *active*
  expert with `c <= n` columns (`repack.cpp:4861-4935`). With 3 streams and top-k 6 every active
  expert is streamed once, so the traffic is the **union** of the three tokens' expert sets, not
  3 x top-k (`n_experts x (1 - (1 - top-k/n_experts)^s)`).
* **Nothing scales with n in bytes beyond that**: the activation pack
  (`ggml_mxfp4_r4_snb_quantize_act`) is `n x 5 B per k`, i.e. ~35 KB per column for `k = 7168`, and
  is written once per op; the MoE row map is `n_as x n_tokens` int32 pairs.

## 4. Kernel side: why the 2nd and 3rd column are (almost) free — or not

* **Repacked MXFP4 (SNB, task 008)**: the inner loop decodes 256 weights once and dots them with
  `NC` activation columns (`acc[c]`, `acc1[c]`, one pointer per column,
  `arch/x86/repack.cpp:6468-6561`). Per-column results are therefore *bit-identical* for any
  `NC = 1..4`; `tests/test-mxfp4-repack` now checks exactly that (`4 columns == 1 column bitwise`,
  16 new cases, 118/118 pass). p0 uops per 32 weights: 3.75 (n=1), 3.25 (n=2), 3.08 (n=3),
  3.00 (n=4) — kernel-mxfp4-tg.md §3.
* **Plain quant types (Q8_0, Q4_K, Q6_K, IQ4, f32)**: `ggml_compute_forward_mul_mat` runs one
  `vec_dot` per (row, column), so the 2nd and 3rd column re-read the whole weight row. On the
  target's d26 profile that is the *dense* 8.31 GB/token (q8_0) — it pays 3× for 3 streams. The
  amortizing TG kernels for those types are tasks 020 / 025 / 034 / 035.
* **So the amortization a multi-stream step gets is exactly the part of the weights that has a
  multi-column kernel today**: the MXFP4 routed experts (4.51 GB/token on d26, 12.74 GB on GLM q4k)
  amortize, the dense part does not (yet). That is the opposite of what the plan hoped for — on
  DSV4.1 it is the *experts* that dominate and they are the ones that do not amortize.

## 5. Cost model: aggregate TG with 1, 2, 3 streams

`python tools/costmodel.py --model dsv41 --profile d26 --ctx 131072 --streams all`
(section 9 of the report; `--streams` is new, `--spec` from lane 031 is orthogonal).
Configuration: experts x2 + `least-loaded`, hierarchical barrier, fp16-scale LUT, ctx 128K — the
configuration `--scenarios` recommends.

`dsv41` d26 (384 experts, top-6; 12.82 GB weights/token = 8.31 dense + 4.51 experts, 1.06 KB/token KV):

| streams | experts/layer (union) | bytes/node/step | mem t/s (step) | aggregate t/s | per-stream t/s | vs 1 stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.00 | 3.65 GB | 8.11 | **7.80** | 7.80 | 1.00x |
| 2 | 11.91 | 5.20 GB | 5.67 | **11.02** | 5.51 | 1.41x |
| 3 | 17.72 | 6.73 GB | 4.37 | **12.83** | 4.28 | 1.65x |

`glm53` q4k (256 experts, top-8; 23.08 GB weights/token = 10.34 dense + 12.74 experts, 50 KB/token KV):

| streams | experts/layer (union) | bytes/node/step | mem t/s (step) | aggregate t/s | per-stream t/s | vs 1 stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.00 | 6.91 GB | 4.28 | **4.16** | 4.16 | 1.00x |
| 2 | 15.75 | 11.10 GB | 2.65 | **5.21** | 2.61 | 1.25x |
| 3 | 23.26 | 15.17 GB | 1.94 | **5.74** | 1.91 | 1.38x |

Reading it:

* **The aggregate is 1.4–1.7× (DSV4.1) and 1.25–1.38× (GLM-5.3), not 2–3×.** The `2–3×` in the task
  text holds only for a model whose weight bytes are all dense/shared; here the routed experts are
  35 % (DSV4.1) and 55 % (GLM) of the weights and each extra stream activates ~6–8 *new* experts,
  which costs a full expert read each. What amortizes is the dense part, and only where a
  multi-column kernel exists (see §4).
* Sync and QPI do not grow with the column count (one barrier per node per *step*, not per token),
  so the barrier share *falls*: 4 % → 2 % (DSV4.1), 3 % → 1 % (GLM).
* FLOPs are per column and do not amortize, so the aggregate compute ceiling is the single-stream
  one; every row above is memory-bound (compute ceiling 39.6 / 11.2 t/s).
* Per-stream latency drops to 4.28 t/s (DSV4.1) and 1.91 t/s (GLM) at 3 streams. With the D1
  workload (80 % single stream, 20 % parallel) that is the right trade: an idle slot costs nothing
  (§6) and the 3 stream slots share the box only while they are all active.
* The model spreads the `s`-token expert union evenly per node and keeps the one-token imbalance
  factor (`2.09` of `6/4`) constant — i.e. it does **not** claim the better balance more draws per
  step would bring. Conservative by construction.

## 6. Correctness: 3 concurrent requests == the same 3 requests one at a time

Same server binary, same 3 prompts (10/13/15 tokens), `--temp 0 --top-k 1 -s 1`, `cache_prompt:
false`, `n_predict 32`, greedy, comparing the full 32-token strings.

| model | threads | `-np 1` sequential vs `-np 3` concurrent | note |
|---|---|---|---|
| `tiny-deepseek41` (MLA/CSA) | `-t 2` | **identical** | target arch 1 |
| `tiny-glm-dsa` (DSA) | `-t 2` | **identical** | target arch 2 |
| `tiny-qwen3moe` (plain GQA, q8_0 KV) | `-t 2` | differs from token 16 | see below |
| `tiny-qwen3moe` | `-t 1` | **identical** | |
| all three, `--sde` (`sde -snb`) | `-t 1` | **identical** | ISA oracle, 8 tokens |
| `tiny-qwen3moe`, `-fa off -ctk f32 -ctv f32` | `-t 2` | **identical** | attention off the FA path |
| `tiny-deepseek41` + `tiny-qwen3moe`, `-np 3 --kv-unified-per-slot 512` | `-t 1` | **identical** | proposed kit shape (§7) |
| `tiny-qwen3moe`, `-np 3`, 3 *identical* prompts | `-t 2` | differs | not a length/padding effect |

The one divergence is a **numerics** difference, not a batching bug:

* it is deterministic (`-np 3` twice gives the same text), it is *not* caused by the different
  prompt lengths (three identical prompts diverge too), and `-np 1` vs `-np 3` with one request at
  a time is identical — so it comes from the *multi-sequence ubatch*, not from the KV layout.
* the first difference appears on the *first* generated token: `logprob = -1.5297944546` (1 slot)
  vs `-1.5297943354` (3 slots), i.e. **1.2e-7**, one float ulp; from there the greedy paths drift
  apart (token 16 of 32).
* it disappears at `-t 1` and when attention does not use `FLASH_ATTN_EXT`. The FA decode splits its
  `nr = n_tokens x n_head x n_seqs` rows over the threads in chunks (`ops.cpp:9935-9960`), whose
  size depends on `nr`: 1 row per chunk at `n = 1`, 2 at `n = 3` (`-t 2`). That the per-row result
  changes with the chunking is what needs a follow-up (it should not: each row owns its own
  accumulator).
* The MLA/DSA archs are unaffected (their FA runs with `kv_rows`, one row per (token, head), and
  both matching at `-t 2`).

The target box runs 32–64 threads, so this is not a dev-machine artefact of the test setup: on the
target, plain-GQA models served with `-np 2..3` should be assumed to produce *different but equally
valid* greedy continuations than single-stream serving until the FA split is made invariant. It is
listed as a follow-up (it is a numerics/robustness item, not a slow path, so it is out of scope for
this task).

## 7. Proposed kit server defaults (documented, not changed here)

Today `kit/serve.sh` passes `-c $LLAMA_CTX` (`131072`) and no `-np`, so the server uses its auto
default `-np 4` with a **unified** pool: one long request may use the whole 128K, but two/three
concurrent requests split it (~32K each), and up to 4 slots can start.

Proposal for the D1 workload (1–3 streams, 80 % single) and D2 (128K–256K must stay fast):

```sh
# kit/server.env
LLAMA_CTX=393216                      # 3 slots x 131072 = 128K per stream (D2 floor)
LLAMA_EXTRA_ARGS="-ctk q8_0 -ctv q8_0 -np 3"
```

* `-np 3` — D1 caps the workload at 3 streams; with `-np 3` the server creates 3 slots and (because
  `kv_unified` stays false) divides `-c` evenly: **131072 tokens per slot**. An idle slot costs
  nothing (a 1-slot request decodes `n = 1`, §6).
* 256K per stream (D2's upper end) is the same line with `LLAMA_CTX=786432`.
* RAM: KV is 1.06 KB/token on DSV4.1 (`890 + 170`) and 50.3 KB/token on GLM-5.3
  (`47616 + 2688`), so 3 x 128K costs **0.42 GB** (DSV4.1) / **19.8 GB** (GLM-5.3) in total, i.e.
  +0.1 GB / +4.9 GB per node against the scenario table's 205 / 218 GB. 3 x 256K doubles that and
  still fits the 243 GB/node budget (≈226 GB/node for GLM-5.3).
* If a single request above the per-slot cap matters more than concurrency, the alternative is
  `-np 3 --kv-unified-per-slot 131072` *without* `-c` (the server then sizes the shared pool to
  `n_parallel x 131072` and caps each slot at 131072), or keep a unified pool
  (`-kvu -c 131072`) as today and accept ~43K per stream under 3-way load.
* `-t` / `-tb` stay whatever the machine profile decides (task 006/011); the multi-stream step does
  not change the thread recommendation.
* Do not add `--no-cont-batching`: the whole 1.4–1.7× comes from batching the slots into one ubatch.

## 8. Follow-ups

1. **FA decode split invariance** (§6): make a row's result independent of the `nr`-dependent chunk
   split (or hand out rows, not chunks); then plain-GQA archs are bit-identical too. Needs a
   `test-backend-ops`-style reference at `n_seqs` 1 vs 3 and `nth` 1/2/4.
2. **Multi-column kernels for the dense types** (tasks 020 Q8_0, 025 Q4_K, 034 Q6_K, 035 IQ4/Q4_0):
   with `n <= 4` implementations the amortizing part goes from 35 % to ~100 % of the weights and
   the 3-stream aggregate for DSV4.1 moves from 1.65× to ≈2.4× (dense 8.31 GB read once instead of
   3x). This is the single biggest item behind the `2–3×` expectation.
3. **Batch-aware routing** (out of scope, needs a policy decision): if the router preferred experts
   already active in the current ubatch, the expert union would shrink toward `top-k` and 3 streams
   could approach 3×. It changes model output (quality check required), so it is not a kernel task.
4. `MUL_MAT_ID` with 4 streams would need `c > 4` fallback measurement (the kernel chunks 4 columns
   over row tiles); D1 stops at 3, so only 4+-stream servers care.
5. KV/QPI: the model adds QPI per stream for the activation exchange; measured QPI traffic at 3
   streams is 19.7 MB/step (DSV4.1) against 6.73 GB/node of DRAM, i.e. still negligible.
