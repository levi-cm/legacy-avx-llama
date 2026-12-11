# Per-op profile of a decode token (`GGML_CPU_PROFILE`) — format and how to read it

Task 038 · opt-in profiler in `ggml-cpu` (`ggml/src/ggml-cpu/ggml-profile.{h,cpp}`), captured by the
field kit so the *first* run on the real box says where a token's time goes. Nobody here can run on
the target (D25), and every performance number we have is modelled (D30), so the first real report has
to carry raw measurements, not just `llama-bench` tok/s.

## Using it

```bash
# one decode run, profiling on, JSON+markdown out
GGML_CPU_PROFILE=1 LLAMA_PROFILE_OUT=report/op-profile/real-distribute-hier \
    llama-cli -m model.gguf -t 32 -n 32 -c 2048 --temp 0 -st --numa distribute

# the kit does this for every NUMA x barrier combination (stage 7):
bash kit/run.sh --yes --model /models/model.gguf     # -> report/op-profile/*.json|.md

# compare a profile with the cost model
python tools/costmodel/calibrate.py report/op-profile/real-distribute-hier.json \
    --model dsv41 --profile-key d26 --ctx 131072
```

| env var | default | meaning |
|---|---|---|
| `GGML_CPU_PROFILE` | unset = off | `1` enables collection. Off: `ggml_cpu_prof_enabled == 0` and the compute loop takes one predictable branch per node (cost: below the noise of a single node). |
| `LLAMA_PROFILE_OUT` | unset | path **prefix**; writes `<prefix>.json` and `<prefix>.md` at exit (an `atexit` handler). Setting it also enables collection. With `GGML_CPU_PROFILE=1` alone the prefix is `ggml-profile` in the cwd. |
| `GGML_PROFILE_BATCH` | `1` | which graph batch size to record: `1` = decode graphs (the D1 workload). Prompt/ubatch graphs are counted and skipped. |
| `GGML_PROFILE_SKIP_GRAPHS` | `2` | number of leading decode graphs dropped as warm-up (first-touch page faults of the mapped GGUF, first allocation of the KV/logits buffers). Without this the average is dominated by the first token: on a tiny model the first decode graph is ≈ 20× the steady-state cost. |

What is recorded per graph node of a recorded graph:

* `op`, the **weight type** (`src0->type`, i.e. the GGUF type, not the layout), and the **layer role**
  derived from the tensor name (`blk.N.<...>.weight`): `attn`, `ffn` (dense FFN), `experts`
  (`*_exps`), `shared` (`*_shexp`), `router` (`ffn_gate_inp`), `indexer` (`indexer*`, `*_compressor*`),
  `engram`, `mhc` (`hc_*`), `head` (`token_embd`/`output`), `other`.
* **weight bytes actually read**:
  * `MUL_MAT`: `ggml_nbytes(src0)` (the whole weight matrix is streamed at batch 1; Hadamard/FFT
    nodes of the quantized-KV path read no weights, they are counted as 0);
  * `MUL_MAT_ID`: `n_active_experts x nbytes(src0)/n_experts`, where the active experts are read from
    the `ids` tensor after the node ran — i.e. **only the experts this token routed to**, deduplicated;
  * `GET_ROWS`: `rows_wanted x row_size` (embeddings, Engram rows, indexer tables);
  * everything else: `ggml_nbytes(src0)`.
* **traffic bytes** = weight bytes + `src1` + `dst` bytes (a rough upper bound of the node's memory
  traffic; it counts a re-read of a producer's output that is still in cache).
* **timing** (monotonic ns clock, `QueryPerformanceCounter` / `CLOCK_MONOTONIC`): every thread stamps
  start/end of the node. From that:
  * `wall` = node span = slowest thread's end − earliest start (what the node really costs the token);
  * `thread0` = thread 0's own work time;
  * `straggler` = slowest end − thread 0's end (load imbalance inside the node);
  * `sync` = thread-0 gap between this node's end and the **next** node's start = that node's barrier
    plus idle time. Charged to the node that finished (the node whose completion skew caused it).

The profiler never changes node order, types, work split or any value. Logits are byte-identical
with it off and on (proved in the PR of task 038 by `llama-perplexity --save-all-logits` md5s against
a baseline build of `origin/main`).

## JSON schema (`ggml-cpu-op-profile/1`)

One file per run. All `*_per_token` numbers are means over the recorded decode graphs (warm-up
dropped). Sizes are decimal GB (1e9 bytes), times are ms.

```jsonc
{
  "schema": "ggml-cpu-op-profile/1",
  "generated_utc": "2026-12-11T02:49:42Z",
  "tool": "ggml-cpu profiler (task 038)",
  "build": {
    "backend": "ggml-cpu",
    "isa": {"avx": 1, "ssse3": 1, "avx2": 0, "fma": 0, "f16c": 0, "avx512": 0,
            "avx512_vnni": 0, "avx_vnni": 0},
    "openmp": 0,                      // GGML_OPENMP=OFF -> the engine's own threadpool
    "threads": 32,
    "barrier": {"mode": "hier", "groups": 4},   // GGML_BARRIER, NUMA groups of the pool
    "numa": {"nodes": 4, "replicas": 1, "replicas_fake": false},  // --numa replicate -> replicas
    "env": {"GGML_BARRIER": "", "GGML_NUMA_FAKE_NODES": "", "GGML_NUMA_REPL_EXPERTS": "",
            "GGML_SRC1_PACK_REUSE": ""},
    "layouts": [{"name": "CPU", "tensors": 12, "bytes": 1234},         // per src0 buffer type
                {"name": "CPU_REPACK", "tensors": 4, "bytes": 5678},
                {"name": "CPU_NUMA_REPL", "tensors": 9, "bytes": 91011}],
    "repack_types": [{"type": "mxfp4", "tensors": 4, "bytes": 5678}]   // repacked weight types active
  },
  "graphs": {"prepared": 35, "recorded": 32, "skipped": 1, "skipped_warmup": 2,
             "skipped_concurrent": 0, "skip_warmup_graphs": 2, "batch": 1,
             "skipped_by_batch": {"512": 1}},
  "totals": {
    "tokens": 32,                     // recorded decode graphs
    "nodes_per_token": 3415.0,
    "wall_ms_per_token": 128.4,       // graph wall (first measured node start .. last end)
    "node_ms_per_token": 120.1,       // sum of node spans (adjacent spans may overlap)
    "thread0_ms_per_token": 96.3,
    "sync_ms_per_token": 6.2,         // sum of the barrier/idle gaps
    "straggler_ms_per_token": 3.4,
    "weight_gb_per_token": 12.71,
    "traffic_gb_per_token": 12.83,
    "achieved_gbps": 99.0,            // weight GB / wall, box-wide (not per socket)
    "sync_share": 0.048
  },
  "graph_wall_ms": [8.86, 6.44, 0.45, ...],   // per recorded graph, to spot warm-up drift
  "by_op_type_role": [               // the full key table, sorted by wall
    {"op": "MUL_MAT", "src0_type": "mxfp4", "role": "experts",
     "nodes_per_token": 24.0, "wall_ms_per_token": 61.2, "thread0_ms_per_token": 55.0,
     "sync_ms_per_token": 0.4, "straggler_ms_per_token": 1.1,
     "weight_gb_per_token": 4.51, "traffic_gb_per_token": 4.52,
     "achieved_gbps": 73.7, "share": 0.51}
  ],
  "by_op":   [ /* same fields, summed per op */ ],
  "by_type": [ /* summed per src0 type */ ],
  "by_role": [ /* summed per layer role */ ],
  "notes": [ "...", "..." ]
}
```

`achieved_gbps` is box-wide (`bytes / span`), because the span is wall time with all threads
running. Per-socket bandwidth is `achieved_gbps / nodes` — `tools/costmodel/calibrate.py` does that
division and puts it next to the 30 GB/s the cost model assumes.

The same data as a small markdown file (`<prefix>.md`): build/config header, the top 20
(op, type, role) rows, and one table each for role, op and weight type.

## Kit integration

`kit/run.sh` stage 7 runs the profiler (see `kit/README.md`) for

| run | model | threads | `--numa` | `GGML_BARRIER` |
|---|---|---|---|---|
| `tiny-distribute-flat` | tiny (if the generator is in the tree) | tuned | distribute | flat |
| `tiny-distribute-hier` | tiny | tuned | distribute | hier |
| `tiny-replicate-flat` | tiny | tuned | replicate | flat |
| `tiny-replicate-hier` | tiny | tuned | replicate | hier |
| and the same four `real-*` runs | `--model` | tuned | | |

"Tuned" = the node-bandwidth thread count from `report/profile.json` (task 006/033), else the largest
`--bench-threads` entry. Output goes to `report/op-profile/` and a summary table into `REPORT.md`.
Redaction is unchanged: the profile contains no host name, IP, serial or path.

## Limitations (read before quoting a number)

1. **One machine, one model, one context, one mode.** Compare the four kit profiles; do not add them.
2. **Bytes are the GGUF (logical) size of the weights a node read**, not counters from the memory
   controller. For the D4 repack layouts that is right *because they are byte-neutral* (the MXFP4 R4
   SNB layout keeps the plain size); a repack that changes the size would need `ggml_nbytes` of the
   padded buffer.
3. **`traffic` is an upper bound**: `src1` is usually the previous node's output and still in cache,
   `dst` is written, not read.
4. **`sync` overlaps work.** With `n` threads, thread 0's gap to the next node overlaps other
   threads' straggler time, so `node_ms + sync_ms >= wall_ms`, and a node span can overlap the next
   span. `wall_ms_per_token` is measured directly and does not have this property.
5. **The first decode graphs are dropped** (`GGML_PROFILE_SKIP_GRAPHS`, default 2). A run of ≤ 2
   decode tokens therefore produces an empty profile.
6. **Warm-up, page faults and the sampler are not in the numbers.** Token-to-token variation, the
   mmap first touch and `llama-cli`'s own work between graphs are outside the graph.
7. **A dev-host profile is a format check** (D30). The absolute numbers belong to the box that ran
   it; only `tools/costmodel/calibrate.py` turns them into target-model constants.
8. Profiling costs time: two clock reads per node per thread, a meta build for thread 0 and one
   allocation pass per graph. Expect a few percent at batch 1; do not profile a benchmark you want
   to quote (`llama-bench` numbers come from unprofiled runs).
