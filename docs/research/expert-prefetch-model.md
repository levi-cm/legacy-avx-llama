# Expert row-shard prefetch after top-k: model (task 051)

Task 051 · PLAN §2.1 (owner input 2026-12-11) · status: **modelled, not implemented**. The TG gain
ceiling is **≤ 0.5 %** on both target models with the default (hierarchical) barrier. The spec's
stop rule is < 1 %. Reproduce with `python tools/costmodel/expert_prefetch.py` (stdlib only; selftest
with `--selftest`). Marks as in `target-hardware.md`: **[V]** read in code/tool output, **[I]** estimate.

## 1. The idea

With routed experts row-sharded by node (task 032, #29), every node knows which rows of which
experts its threads read next as soon as the router's top-k is done. DDR3 latency is about 90 ns
local, so the first lines of each expert slice start cold. The idea: issue software prefetches for
each thread's own row ranges of the selected experts in the gap between the top-k node and the
expert `MUL_MAT_ID`, and hide that start.

## 2. What a thread actually streams (task 032 layout) [V code]

* Node k holds rows `R_k` of every expert. Inside the node, `ggml_cpu_mmid_work_init` gives each of
  its T threads one contiguous range of 4-row groups (`ggml-cpu-impl.h`). Expert a's range is
  contiguous in node k's part (`part_k + a·|R_k|·nb01`). So per (expert, matrix) a thread reads
  **one contiguous slice**.
* Gate and up run in one fused op (`compute_forward_mmid_glu`, #17, `repack.cpp`): two streams
  alternate in tiles. Down is a separate `MUL_MAT_ID`. Per layer and thread: **3 × top_k slice
  starts** (DSV4.1: 18, GLM-5.3: 24).
* The SNB repack GEMVs already software-prefetch inside the loop: MXFP4 R4 `GGML_MXFP4_R4_SNB_PREFETCH`
  = 1024 B ahead (runtime `GGML_MXFP4_SNB_PREFETCH`, tuned by `llama-snb-tune`, #26), Q4_K R4 576 B.
  That covers the 4 KiB-page restarts of the hardware prefetcher (target-hardware §2.3) and runs on
  across group boundaries and gate/up tile switches. **Only the first ~1 KiB of each slice is cold.**

| per thread (4 nodes × 8 threads, 30 GB/s/node) | DSV4.1 d26 (MXFP4) | GLM-5.3 q4k (Q4_K) |
|---|---:|---:|
| gate = up slice / expert | 191 KiB (72 rows × 5120) | 216 KiB (64 rows × 6144) |
| down slice / expert | 191 KiB (160 rows × 2304) | 216 KiB (192 rows × 2048) |
| streaming time of one slice at 3.75 GB/s | 52.2 µs | 59.0 µs |
| one local DRAM latency (90 ns) as a share of one slice | **0.17 %** | **0.15 %** |
| cold slice starts / layer / thread | 18 | 24 |
| routed expert bytes / token (cross-check = `costmodel.py`) | 4.51 GB | 12.74 GB |

## 3. Gap between top-k and the first expert read [V op-inventory §2.1, §3.3]

The nodes between `ARGSORT` (top-k) and the expert op are tiny vector ops on `[n_expert_used]`
(router weight normalisation). Each ends with a barrier, and the expert op adds its src1-pack
barrier. All of that time is **DRAM-idle** on every node. It is the only window a top-k prefetch can
turn into useful streaming.

| | DSV4.1 | GLM-5.3 |
|---|---|---|
| nodes in the gap | ARGSORT end, GET_ROWS, SUM_ROWS, SCALE (scale_bias), DIV, SCALE (×1.5), pack | ARGSORT end, GET_ROWS, SUM_ROWS, CLAMP, DIV, pack |
| barriers | 7 | 6 |
| gap at 1.25 µs (hierarchical barrier, default when > 1 node) | 8.75 µs | 7.5 µs |
| bytes a node could prefetch in it (30 GB/s) | 256 KiB (32 KiB/thread, 512 lines; one core sustains ≈ 10 LFB / 90 ns ≈ 7 GB/s, so feasible) | 220 KiB |
| gate/up bytes streamed per node before `down` starts | 18.8 MB (L3 = 20 MB) | 28.3 MB |

Consequence of the last row: `down` lines prefetched at top-k time are evicted before use.
`down` can only be prefetched at the start of its own op, and that gap is one pack barrier.
On GLM, even the gate/up lines of the later experts are gone (24.8 MB streams before the last
expert starts).

## 4. Ceiling [I]

Per layer, the gain is at most **gap time, fully turned into streaming, plus every slice's cold
start, fully exposed and fully hidden**. Both are generous. In practice the other 7 threads of a
node keep the memory controller busy while one thread restarts, so a cold start is only fully
exposed at an op start, where all threads leave the barrier together.

Two hook points:

* **(a) in/after the top-k node.** This uses the whole gap. It is not local: `ARGSORT` (or the
  graph executor) would have to know which `MUL_MAT_ID`s follow and their shard layout.
* **(b) at the start of `MUL_MAT_ID`, before the pack barrier.** This is the local hook the spec
  names. The gap is 1 pack barrier for gate/up plus 1 for down.

`python tools/costmodel/expert_prefetch.py` (token time = `costmodel.py`'s recommended config:
experts ×1 + `rows` + hier barrier + lut scales):

| model | hook | cold start / slice | ceiling / token | **TG gain ceiling** | t/s |
|---|---|---|---:|---:|---|
| DSV4.1 d26 | (a) top-k | 1 / 2 latencies | 0.47 / 0.53 ms | **0.41 / 0.47 %** | 8.84 → 8.88 |
| DSV4.1 d26 | (b) MMID start | 1 / 2 latencies | 0.17 / 0.23 ms | **0.15 / 0.20 %** | 8.84 → 8.85 |
| GLM-5.3 q4k | (a) top-k | 1 / 2 latencies | 0.82 / 0.98 ms | **0.40 / 0.48 %** | 4.88 → 4.90 |
| GLM-5.3 q4k | (b) MMID start | 1 / 2 latencies | 0.35 / 0.51 ms | **0.17 / 0.25 %** | 4.88 → 4.89 |

Sensitivity, with the flat barrier (`--barrier flat`, 32 × 140 ns = 4.5 µs per barrier): (a) reaches
1.2 %, (b) stays at ≤ 0.45 %. That only applies if the hierarchical barrier (#19) is switched off.
It is the default on any multi-node pool (`GGML_BARRIER` unset, `ggml-cpu.c:689`). In that case the
lever is the barrier itself, not prefetch.

Shrinking further with planned work:

* Routing fusion (op-inventory §8 #2, `topk_moe`) collapses the 5–6 tiny nodes into one, so the gap
  for (a) becomes ≈ (b).
* src1 pack reuse (#23) removes pack barriers. Neither change leaves a window to fill.

## 5. Decision

**Not implemented.** The ceiling is 0.15–0.5 % with the default barrier, under the spec's 1 %
threshold, and the realistic value is lower (cold starts are partly overlapped by the node's other
threads). The only variant above 1 % needs the flat barrier, which is not the default on the target,
plus a non-local hook in the top-k node. Making the expert slices bigger or smaller does not change
this: the cold start is a fixed ≈ 0.1–0.2 µs per slice against ≈ 50 µs of streaming. The in-loop
software prefetch already covers what the hardware prefetcher misses inside a slice.

`GGML_EXPERT_PREFETCH_LINES` was not added. No code, numerics or `llama-snb-tune` changes.

## 6. Follow-ups (not in this task's scope)

1. **Barrier-gap prefetch for every weight op (generalisation).** Dense weights are known
   statically, so a thread waiting at any barrier could prefetch the first lines of its row range of
   the *next* weight-streaming node. The ceiling is the DRAM-idle share of the whole sync term: DSV4.1
   ≤ 5.0 ms/token (≈ 4.4 %, `costmodel.py` §7, hierarchical), ≈ 1.5 ms (≈ 1.3 %) after src1-pack reuse
   and tiny-node fusion. Only the barriers right before a weight op count (lines must survive L2/L3
   until used), so the real number is well below that. Model it separately before any code, and only
   if fusion stalls.
2. **Q4_K experts under sharding.** Only the MXFP4 R4 traits opt in to `numa_shard_ok`
   (`repack.cpp:5679`). Sharded Q4_K experts (GLM-5.3 q4k) run the plain layout through
   `ggml_compute_forward_mul_mat_id` / the tiled path, which has no in-loop software prefetch, so
   every 4 KiB page restarts cold (≈ 50 restarts per 216 KiB slice versus the 1 start modelled here).
   The lever is the Q4_K R4 kernel (#25, 576 B prefetch) opting in to `numa_shard_ok`. That is
   already a #29 follow-up.
3. When the field kit's op profile (`docs/research/op-profile.md`, task 038) arrives from the box,
   re-check the barrier/idle gap per node (`calibrate.py`) against the 1.25 µs assumed here. If the
   real gap around the router is ≥ 4× larger, re-run this model with `--barrier flat` as the bound.
