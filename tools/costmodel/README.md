# tools/costmodel.py - the project's target-speed model

Pure python (3.12+, **stdlib only** for everything except the optional GGUF path). It converts
model shapes + a quant profile into **bytes/token, FLOPs/token, roofline TG/PP numbers and RAM
footprint** for the target box (4 x Xeon E5-4650, 4 NUMA nodes, DDR3-1333).

This is the project's **only source of target performance numbers** (D30): no timing on dev
hardware is a target number. Target constants live in `tools/costmodel/target.json`, sourced from
`docs/research/target-hardware.md`.

```
python tools/costmodel.py --model dsv41 --profile native --ctx 131072
python tools/costmodel.py --model glm53 --profile q4k --ctx 8192 --json
python tools/costmodel.py --model dsv41 --types attn=q8_0,experts=mxfp4
python tools/costmodel.py --model dsv41 --profile d26 --ctx 131072 --streams all
python tools/costmodel.py --gguf tmp/model-header.gguf --ctx 32768
python tools/costmodel.py --selftest          # asserts against docs/research + brute force
python tools/costmodel.py --scenarios         # the task-021 item-4 grid + recommendation
```

### Calibrating from the field kit (task 088)

Unpack the owner's redacted `report.tar.gz` into a directory. Pass that directory to the
stdlib-only calibration tool and use the new target file for subsequent projections.

```bash
mkdir -p field-report
tar -xzf report.tar.gz -C field-report
python tools/costmodel/calibrate.py field-report --output owner-target.json
python tools/costmodel.py --target owner-target.json --m1-budget
```

`--json` emits the comparison as JSON. `--target` on the calibrator selects the prior.
`--output` requires a new file, so the input report and shipped target can be reused.
The output includes the kit commit, GGUF basename, prior and fitted values, and run-scoped rates
under `calibration`. The model reads the fitted hardware constants directly from their usual
locations in the target JSON.

If the report includes `spec-sweep.json`, calibration prints the modeled best depth
(including depth 0) at 4K, 32K and 128K. The model fits its per-position probability
to the measured accepted tokens per verification step at each depth. It projects
that short-prompt yield across context tiers using the v3 all-local workload model.
The depth choices appear only in the comparison output.

| Target constant | Measurement in `profile.json` |
|---|---|
| Local bandwidth per socket and total | Mean and sum of the four eight-thread local reads. The total assumes balanced, concurrent local streaming. The bandwidth matrix diagonal is a fallback. |
| Single-core local bandwidth | Mean of the four one-thread local reads |
| One- and two-hop remote read bandwidth | Mean of the eight-thread cross-socket matrix cells by hop. The NUMA distance matrix must identify two near peers and one far peer for each socket. |
| Hierarchical barrier | Mean time per round for the four-node, 32-thread, one-thread-per-core tune point, converted from ns to µs |

Missing or unusable samples retain the prior. Pairwise remote reads give no measurement of
raw or payload QPI link capacity or of simultaneous readers served by one node. The model
continues to use the priors for those quantities and uses its hierarchical barrier setting
as a shared approximation for 32- and 64-thread projections.

Each batch-1 `op-profile/*.json` gets its own comparison by ggml op class. The read estimate is
`1000 × logical GB/token / (nodes × local GB/s/node)` in ms per decode graph. The signed span
residual is measured span minus that estimate. It can reflect compute, remote placement,
cache reuse or imbalance. For profiles with the matching 32-thread hierarchical configuration,
the barrier budget is `nodes_per_token × barrier_us / 1000`. The gap residual compares that
budget to the observed thread-0 barrier/idle gap. Gaps can overlap spans, so the two residuals
cannot be added to get graph wall time.

The output records effective logical GB/s and mean span µs per graph node for each eligible
`real-*` run. These are measurements of the specific model, threads, and NUMA/barrier mode.
The cost model keeps its static compute rates because the spans mix compute, cache and memory.
The kit's short decode trace and the unprofiled TG/PP bench matrix answer different questions.
Use the bench and NUMA self-check files alongside the comparison when interpreting residuals.
The profiler fields and timing caveats are documented in [op-profile.md](../../docs/research/op-profile.md).

Emulated, dev and unverified-topology reports can be inspected for structure. They cannot write
a calibrated target. A standalone `REPORT.md` can identify its listed runs. The raw JSON is
required for numeric calibration.

The single-profile diagnostic from task 038 still supports the model inventory cross-check.

```bash
python tools/costmodel/calibrate.py report/op-profile/real-distribute-hier.json
python tools/costmodel/calibrate.py report/op-profile/real-replicate-hier.json \
    --model dsv41 --profile-key d26 --ctx 131072
python tools/costmodel/calibrate.py --selftest
python -B tools/costmodel/test_calibration.py
```

`--nodes`, `--bw-gbs` and `--barrier-us` override the single-profile comparison defaults. For the
role inventory comparison, choose the matching GGUF quantization and effective context. The
model's attention and indexer reads include traffic beyond the weight bytes counted by the profiler.

### Expert prefetch after top-k: `expert_prefetch.py` (task 051)

```
python tools/costmodel/expert_prefetch.py                  # DSV4.1 d26 + GLM-5.3 q4k, hier barrier
python tools/costmodel/expert_prefetch.py --barrier flat   # sensitivity
python tools/costmodel/expert_prefetch.py --selftest
```

This script gives the TG ceiling for prefetching each node's expert row-shards (task 032 layout) once
the router's top-k is known. Per layer it adds two things: the DRAM-idle barrier gap between `ARGSORT`
and the expert `MUL_MAT_ID`, fully filled, and every slice's cold start, fully hidden. It then divides
by the token time of `costmodel.py`'s recommended configuration. Result and derivation:
`docs/research/expert-prefetch-model.md` (≤ 0.5 % with the default hierarchical barrier).

## Current M1 execution audit (task 073, v2)

python tools/costmodel.py --m1-budget prints the 4K/32K/128K, 32/64-thread
TG and PP (512/2048 ubatch) execution budgets for DSV4.1 d26 and GLM-5.3
q4k. See [perf-budget-v2.md](../../docs/research/perf-budget-v2.md) for code
anchors, per-op tables, independent lever sensitivities and the M1 summary;
[perf-budget-m1.md](../../docs/research/perf-budget-m1.md) is the historical v1.
The current projection uses runtime Q8 KV, merged packed NUMA placement
(#42/#49; Q6_K R4 still x1 pending 069), sparse FA decode (#35), mHC barrier
savings (#47), separate decode/prefill indexer rates (#16/#50) and the FA
prefill path ON (conditional on #51). Per-op competing compute/DRAM/QPI
ceilings and FA cold/read-reuse bounds remain. PP HT has no calibrated
multiplier. m1_tg and m1_pp expose explicit placement and throughput
sensitivities; --selftest checks these independently.

The #45 exact static loop cycles at n=1/4 drive --spec and --streams per-op
compute/DRAM roofs (rather than one aggregate compute ceiling); use
--kv q8_0 for streams. The workload grid in --m1-budget uses the same
all-local model, with older sync/mask assumptions; compare gains within that
model only, not against current execution TG. No target timing is implied.

## What it reports

1. **Per-component table** per generated token: logical params, GFLOPs, bytes. Components:
   attention weights, KV compressor, indexer weights, indexer scan, shared expert, routed experts
   (top-k), router/gate, mHC, norms, Engram `wkv`, Engram random rows, head, plus the attention
   core (KV reads). A "per MoE layer" summary line follows the table.
2. **KV cache**: storage per token, SWA ring, cache size at `--ctx`, positions per layer and KV
   bytes read per token for **both** the dense fallback and the sparse/top-k path.
3. **TG roofline** for 4 placements: `ideal`, `replicate`, `shard`, `naive` (see formulas below).
4. **PP estimate** at batch 512: MACs/token vs int8-realistic and FP32-peak ceilings.
5. **RAM footprint**: all weights at the profile + Engram table + KV at ctx, single copy and x4
   replication, against 1 TB x 95 % (D20).
6. **Expert placement and routing (v2)**: E[max node load] per layer for `r` = 1/2/4 expert copies
   x `{owner, least-loaded, local-first}` routing, exact or seeded Monte-Carlo with a 95 % CI, a
   Zipf-prior sensitivity, bytes/node, TG with and without sync, RAM/node and whether it fits.
7. **Sync budget (v2)**: barriers/token from the op inventory, costed flat (`N x 140 ns`) and
   hierarchical (1.25 us), with the src1-pack-reuse and tiny-node-fusion options; the sync time is
   **added** to the memory time (no overlap across a barrier).
8. **Compute per type (v2)**: cycles per 32 weights on one SNB core for every ggml type in the
   profile (today vs after the D4 repack), weights/cycle, the rate a core needs to stay
   memory-bound, the headroom, and whether the profile is compute-bound **per core**.

`--json` emits the same data for machine use (schema: `model`, `profile`, `ctx`, `kv_path`,
`components[]`, `totals`, `kv`, `tg[]`, `pp`, `ram`, `target`, `notes`, and with v2 on:
`placement`, `sync`, `compute`, `compute_types`, `expert_replicas`, `streams`, `streams_config`).

## Model inputs

| input | how | notes |
|---|---|---|
| `--model dsv41` | `tools/costmodel/configs/deepseek-v4.1-flash-1017.json` | the HF `config.json`, committed verbatim |
| `--model glm53` | `tools/costmodel/configs/glm-5.3.json` | the HF `config.json`, committed verbatim |
| `--model qwen05` | `tools/costmodel/configs/qwen2.5-0.5b-instruct.json` | tiny reference model for the GGUF cross-check |
| `--config <file>` | any HF `config.json` | deepseek_v41 / glm_moe_dsa get bespoke models, everything else the generic GQA+MoE model |
| `--gguf <file>` | GGUF metadata + tensor infos via `gguf-py` | needs `numpy` + `pyyaml`; MLA/CSA archs are rejected with a pointer to the config path |

Fetch a config (no token data):

```bash
curl -sSL -o tools/costmodel/configs/deepseek-v4.1-flash-1017.json \
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json
```

Fetch a **header-only** GGUF (metadata + tensor-info table only, ~6 MB; never tensor data):

```bash
python tools/costmodel.py --fetch-gguf-header \
  bartowski/Qwen2.5-0.5B-Instruct-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
# -> tmp/<file>.gguf.header.gguf (5.9 MB of 398 MB), then:
python tools/costmodel.py --gguf tmp/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf.header.gguf --ctx 8192
```

The fetcher grows the HTTP range until the tensor-info table parses and stops there (8 MB was
enough for a 0.5B K-quant; the cap is 64 MB per file, D30).

`gguf-py` refuses a file whose tensor data is not inside it, so on load the tool pads a temporary
copy in `tmp/` to the size the header implies (`*.padded.gguf`, no bytes are ever read from it;
cap 8 GB, which covers every dev model allowed by D29).

## Quant profiles (`--profile`, or `--types cls=type,...`)

Bits/weight always come from `gguf-py/gguf/constants.py::GGML_QUANT_SIZES`, parsed with `ast`
(no hardcoded table). Synthetic types for checkpoint formats that ggml has no type for:

| synthetic | bpw | what it is |
|---|---:|---|
| `fp8_blk32` | 8.0078 | FP8 E4M3 + one E8M0 scale per 32x32 block (DSV4.1 attention/shared/Engram wkv) |
| `fp8_blk128` | 8.0020 | FP8 E4M3 + one F32 scale per 128x128 block (GLM-5.3) |
| `mxfp8` | 8.25 | FP8 E4M3 + one E8M0 scale per 32 values (DSV4.1 Engram table) |
| `fp4_blk16` | 4.5 | FP4 E2M1 + one E4M3 scale per 16 values (DSV4.1 KV cache) |
| `bpw2_5` | 2.5 | nominal "2.5 bpw" of `models.md` (no such ggml type; nearest IQ2_XS 2.3125 / IQ2_S 2.5625) |

Presets (`native`, `d26`, `q8`, `q4k`, `iq2`, `bf16`, `actual`):

| class | native (DSV4.1) | native (GLM-5.3) | `d26` | `q8` | `q4k` | `iq2` |
|---|---|---|---|---|---|---|
| `attn`, `shared`, `dense_ffn` | fp8_blk32 | fp8_blk128 | q8_0 | q8_0 | q4_k | iq2_s |
| `experts` | mxfp4 | fp8_blk128 | **mxfp4** | q8_0 | q4_k | iq2_s |
| `indexer` | fp8_blk32 | fp8_blk128 | q8_0 | q8_0 | q4_k | iq2_s |
| `engram` (wkv) | fp8_blk32 | - | q8_0 | q8_0 | q4_k | iq2_s |
| `engram_table` | mxfp8 | - | mxfp8 | mxfp8 | mxfp8 | iq4_nl |
| `head` | bf16 | bf16 | q8_0 | q8_0 | **q6_k** | q4_k |
| `gate`, `misc` | bf16 | bf16 | native | bf16 | native | bf16 |
| `mhc` | f32 | - | native | f32 | native | f32 |
| `kv` / `kv_index` | fp4_blk16 / mxfp4 | fp8 / fp8 | native | native | native | native |
| `kv_swa` | fp8 | - | native | native | native | native |

`gate`/`mhc` deliberately stay at the checkpoint dtype in every lossy preset: they are only
0.31 GB/token on DSV4.1 and quantizing them is a separate quality decision (D8). `--types
gate=q8_0` shows what it would save (0.23 GB/token).

## How each number is computed

Notation: `Bt` = weight bytes + KV bytes + random reads per token, `N` = 4 nodes.

**Per-token cost.** Every weight touched once per token (batch-1 GEMV, 1 MAC per weight) -
the definition used throughout `docs/research/models.md`. Routed experts are counted at top-k.
Attention core: `layers x positions_per_layer x heads x (kv_latent + v_dims)` MACs, in the
absorbed-MLA / latent-KV form (DSV4.1: `64 x (512+512)`; GLM-5.3: `64 x (576+512)`). For DSV4.1
`positions = 128 (SWA) + min(512, 2.5*ctx)` on the sparse path, `128 + 2.5*ctx` on the dense
fallback; GLM-5.3 `positions = min(2048, ctx)` / `ctx`.

**TG placements** (sources in `target.json`):

| placement | bytes per node | time | sync |
|---|---|---|---|
| `ideal` | `Bt/4` | `Bt / 120 GB/s` | none |
| `replicate` | `Bt/4` (full copy per node, everything row-split, all reads local) | `(Bt/4) / 30 GB/s` + QPI + barrier | 2 / layer |
| `shard` | `(dense+KV)/4 + E[max experts on a node] x expert bytes` | `per-node / 30 GB/s` + QPI + barrier | 3 / layer |
| `naive` | `Bt/4` issued, `1/4` local, `3/4` remote | `max(local/120 GB/s, per-source remote/12.5 GB/s)` | 2 / layer |
| `repl_dense` (#18) | dense + KV `/4` local, experts x1 interleaved (`3/4` remote) | `max(node DRAM, per-source remote/12.5 GB/s)`; no-overlap bound in the detail | 2 / layer |
| `expert_rows` (task 032) | `Bt/4`, all local (dense replicated, experts x1 row-sharded by node) | `(Bt/4) / 30 GB/s` + QPI (per-node share of the SwiGLU exchange) + barrier | 2 / layer |
| `dense_x1` (task 040 baseline) | `Bt/4` (experts row-sharded local, dense x1 repacked on interleaved pages, 3/4 of the dense bytes remote) | max(local DRAM, remote per source) like `repl_dense` with dense and experts swapped; no-overlap bound in the detail line | 2 / layer |

* `E[max]` is the **exact** expectation of the largest bin when `top-k` distinct experts are drawn
  uniformly into 4 nodes from a balanced placement (DSV4.1 `k=6` -> 2.807, GLM-5.3 `k=8` -> 3.512).
  `shard` therefore models expert-id partitioning, `replicate` the same work with a full local copy
  of every expert. **Correction (task 021):** v1 computed this from a closed form that treated the
  four per-node counts as independent, which is impossible (they sum to `k`) and made the worst
  node ~7.5 % too cheap (2.60 instead of 2.807 -> `shard` 7.33 instead of 7.07 t/s at DSV4.1 d26).
  The function is now exact (holder-class count vectors, see "v2" below) and `--selftest` checks it
  against brute-force enumeration; `independence_approx_max()` keeps the old formula so the size of
  the error stays visible.
* QPI bytes: `{2,3}` x layers x 2 x `hidden` x 4 B (activation broadcast + partial reduce), plus
  for `shard` one all-reduce of `hidden` fp32 per layer over `N` nodes; costed at 4.4 GB/s.
* Barrier: `syncs x layers x 1.25 us` (hierarchical 4-socket barrier).
* TG = `min(1/time, int8 GMAC/s / MACs per token)`; every case here is memory-bound.

**PP** appends 512 tokens to a context of `--ctx`, so positions/query = `positions(ctx) + 256`:
`ceiling = 744 GMAC/s (int8 realistic) / MACs per token`, or `742 GMAC/s` on the FP32 path.
Weights are amortized over the batch, KV is not.

**KV** storage per token is the *cached* form: DSV4.1 keeps only 4 source layers' worth
(`2.5` latents x 512 dims + `2.5 x 128` index K), GLM-5.3 one 576-d latent per layer (78) plus
21 x 128 index K. Bytes read per token = `layers x positions x latent dims x bits/8`.

**`expert_rows` (task 032).** Node k holds rows R_k of every routed expert and its threads compute
exactly those rows, so the per-node bytes equal `replicate`'s at x1 expert RAM. Cross-socket bytes =
`replicate`'s activation broadcasts + the SwiGLU vector `down` reads on every node:
`act = MoE layers x top-k x moe_inter x 4 B` (`swiglu_act_bytes`; DSV4.1 2.21 MB, GLM-5.3 4.92 MB per token),
`(N-1)/N` of it remote per node -> `act x (N-1)` bytes in total. The nodes fetch their share in parallel over
their own links, so the QPI *time* is the per-node share (`act x (N-1)/N / 4.4 GB/s`); the detail line prints
the serialized bound too (DSV4.1 9.14 vs 9.24 t/s). In v2 (sections 6 and the scenario grid) the same
placement is the `rows` routing at `r = 1`: `E[max] = top-k / N` exactly, RAM = r=1, no expert all-reduce.

| model / profile, ctx 128K | `naive` | `repl_dense` (#18, overlap ... no-overlap) | **`expert_rows`** | `replicate` (x4, does not fit) |
|---|---:|---:|---:|---:|
| DSV4.1 `d26` TG t/s (memory + 2 syncs/layer) | 5.19 | 9.33 ... 6.82 | **9.24** | 9.27 |
| DSV4.1 `d26` cross-socket bytes/token | 9.63 GB | 3.38 GB | **9.9 MB** | 3.3 MB |
| GLM-5.3 `q4k` TG t/s | 2.83 | 5.10 ... 3.25 | **5.03** | 5.05 |
| GLM-5.3 `q4k` cross-socket bytes/token | 17.65 GB | 9.56 GB | **22.4 MB** | 7.7 MB |

With the v2 sync term (hierarchical barrier, fp32 scales; scenario grid below): DSV4.1 `rows` **8.84 t/s**
vs x2 `least-loaded` 7.80 t/s; GLM-5.3 **4.88** vs 4.16 t/s. `repl_dense` relies on the remote expert reads
overlapping with local DRAM time; `expert_rows` removes those 3.4 / 9.6 GB/token of remote reads, so its
number does not depend on that assumption.

## v2 (task 021): expert replication, sync term, per-type compute

Three additions, all driven by config files next to `target.json` so every constant has a source:
`sync.json` (barrier counts + cost models), `compute.json` (cycles/weight per ggml type),
`scenarios.json` (the item-4 grid and the recommend rule). The v1 sections are unchanged; `--no-v2`
prints exactly v1's report (byte-identical apart from the corrected `E[max]` above).

### 1. Expert placement and routing (`--expert-replicas`, `--routing`, `--prior`)

Placement (deterministic, no load statistics needed): expert `e`'s **primary** node is
`e % nodes`; `r` replicas add the next nodes round-robin, so each node holds `r x E / nodes`
experts. Routing policies, per token, on whole experts:

| policy | who computes an active expert |
|---|---|
| `owner` | always its primary node - replication is *not used* (that is the point of the comparison) |
| `least-loaded` | the least-loaded of its `r` holders, greedy in draw order (all experts of a layer have the same size, so "descending size" is the draw order); ties -> first holder |
| `local-first` | the token's home node if it holds a copy, else the primary node |

`E[max node load]` per layer is computed **exactly** whenever the routing prior is uniform:

* `owner`: count-vector DP over the holder classes (multivariate hypergeometric, because a token
  draws `topk` *distinct* experts), `C(topk + C - 1, C - 1)` terms;
* `least-loaded` / `local-first`: enumerate every class *sequence* (`nodes**topk` <= 65 536) with its
  exact hypergeometric probability and replay the policy, because the greedy outcome depends on the
  order of the draws. `local-first` is averaged over the token's home node.
* `r == nodes` + `least-loaded`: every node holds every expert, so the natural implementation splits
  each active expert's rows (`v1`'s `replicate`); E[max] = `topk/nodes` exactly.

A **Zipf prior** (`w_e = 1/(e+1)^s`) cannot be enumerated (the sequence probability depends on which
specific experts were used), so it is only available as seeded Monte-Carlo with a 95 % CI
(`--mc-samples`, default 100 000; CI = 1.96 sd/sqrt(n)). Same for `--prior zipf` with any policy.

Results for the two target shapes (per layer, uniform, exact):

| model | top-k / experts | r=1 (all policies) | r=2 owner | r=2 least-loaded | r=2 local-first | r=4 least-loaded |
|---|---|---:|---:|---:|---:|---:|
| DSV4.1 | 6 / 384 | 2.807 | 2.807 | **2.086** | 3.458 | 1.500 |
| GLM-5.3 | 8 / 256 | 3.512 | 3.512 | **2.646** | 4.422 | 2.000 |

Zipf sensitivity (MC, 1e5 samples, seed 1): `owner` 2.807 -> 2.802 (s=0.5) -> 2.724 (s=1.0) for
DSV4.1 and 3.512 -> 3.501 -> 3.400 for GLM-5.3; `least-loaded` r=2 moves < 1 %. A *more* skewed
prior does not raise E[max] here because the placement spreads expert ids over the nodes: what
changes is the *variance* of the per-token load (at s=1.0 the drawn set is nearly always the same
few hot experts, so the imbalance becomes systematic rather than noisy). A placement that co-locates
hot experts would be strictly worse - that is a rule for the planner (task 010).

Per-node bytes/token = `(dense + KV)/nodes + E[max] x (top-k expert bytes)`, i.e. dense weights are
replicated in RAM but row-split for compute (same convention as v1 `shard`). RAM/node =
`dense + r x experts/nodes + Engram table/nodes + KV/nodes` (the Engram table is stored **once**,
sharded: a x4 copy is what makes the full-replication plan not fit).

### 2. Sync term (`--barrier`, `--threads`, `--src1-pack-reuse`, `--tiny-node-fusion`)

Barrier **counts** come from `docs/research/op-inventory.md` §7 (mainline `ggml_barrier` calls with
one thread pool over 4 sockets) and live in `sync.json`:

| | node barriers | pack barriers | split end | total/token |
|---|---:|---:|---:|---:|
| DSV4.1 | 3 415 | 588 | 1 | **4 004** |
| GLM-5.3 | 4 057 | 1 062 | 1 | **5 120** |

Cost models: `flat(N threads) = N x line_handoff` = `N x 140 ns` (one serialized cross-socket line
transfer per arrival; op-inventory §7, target-hardware.md §1, `target.json`
`sync.line_handoff_hop1_ns`) -> 4.48 us at 32 threads, 8.96 us at 64; `hier = 1.25 us`
(`target.json sync.barrier_us`, target-hardware.md "hierarchical ... ~1-1.5 us").

| variant | DSV4.1 hier / flat(32) | GLM-5.3 hier / flat(32) |
|---|---:|---:|
| mainline | 5.00 / 17.94 ms | 6.40 / 22.94 ms |
| + src1 pack reuse (task 018) | 4.52 / 16.20 ms | 5.75 / 20.63 ms |
| + tiny-node fusion | 1.67 / 5.98 ms | 2.13 / 7.65 ms |
| + both | 1.51 / 5.40 ms | 1.92 / 6.88 ms |

The sync time is **added** to the memory time (a barrier is a serialization point, so there is no
overlap), and both are reported separately. `+ src1 pack reuse` uses
`pack_barriers_after_reuse` (200 / 546) = the number of *distinct* src1 tensors per layer from
op-inventory §5 (5 / 7 per layer) - an estimate, labelled as such in `sync.json`. `+ tiny-node
fusion` divides the whole count by `K` (default 3), which reproduces op-inventory §7's
"hierarchical + tiny-node fusion (/3 nodes)" row (1.7 / 2.1 ms) to within 2 %.

Not modelled: per-barrier load imbalance (op-inventory §7 says the slowest thread sets the pace but
gives no number), and the per-node worker-group design of task 015, which replaces these ~4 000
counts with one cross-node reduce per layer.

### 3. Compute per type (`--scales lut|fp32`)

`compute.json` holds, per ggml type, the cycles per 32 weights on one SNB core for the **batch-1
GEMV**, as a static uop count of the AVX1 branch in this tree over the SNB port table
(target-hardware.md §3), plus the fp16-scale LUT lookups per 32 weights (fp16-audit §5.1: one
256 KB table load per 32-value block, 2 per block). `fp32` = the D4 repack (fp32/bf16 scales,
nibbles pre-arranged, int16 accumulation), i.e. "today vs target". For this profile:

| type | block | cycles/32 w today | after repack | LUTs/32 w | weights/cycle | needed w/cycle | headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| mxfp4 | 32 | 4.00 | 2.75 | 1.25 | 5.7 | 2.43 | 2.34x |
| q8_0 | 32 | 4.50 | 3.00 | 2.00 | 4.5 | 1.22 | 3.70x |
| fp4_blk16 | 16 | 4.50 | 3.25 | 2.00 | 4.5 | 2.30 | 1.96x |
| q4_k | 256 | 5.40 | 3.50 | 0.25 | 5.6 | 2.30 | 2.43x |
| q6_k | 256 | 7.50 | 5.00 | 0.50 | 3.9 | 1.58 | 2.49x |
| bf16 | 32 | 4.00 | 4.00 | 0 | 8.0 | 0.65 | 12.4x |
| f32 | 32 | 4.00 | 4.00 | 0 | 8.0 | 0.32 | 24.8x |
| fp8 (F8_E4M3) | 32 | 48.0 | 48.0 | 0 | 0.7 | 1.29 | **0.51x** |
| f16 | 32 | 36.0 | 30.0 | 0 | 0.9 | 0.65 | 1.37x |

"needed w/cycle" = `30 GB/s per socket / 8 cores / (bits/8) / 2.9 GHz`, i.e. the rate a core must
consume weights at to stay memory-bound; "headroom" = achievable/needed, `< 1` means
**compute-bound per core**. Derived statements the model can make:

* `d26` is memory-bound on every type (1.96-24x headroom); the fp16-scale LUTs cost
  0.80 G lookups/token on DSV4.1 (fp16-audit §4 quotes 0.5-1.1 G) but only move the compute ceiling
  39.5 -> 55.8 t/s, i.e. they do **not** limit TG at these profiles (they are 44 % of the compute
  cycles while the memory bound sits 5x further away).
* `q4k` is memory-bound on its weights (q4_k 2.43x, q6_k 2.49x) but its **fp8 KV cache decode** is
  compute-bound per core (0.52x) - an independent argument for the Q8_0 KV default (task 013, D8):
  `--kv q8_0` moves that row to 3.70x headroom (the cache gets ~6 % *bigger*: 8.5 vs 8.0 bpw, so the
  win is the vector `vec_dot`, not the bytes). For DSV4.1, whose native KV is FP4 (4.5 bpw), Q8_0
  KV would double the cache - there fp4_blk16 already has 1.96x headroom, so compute is not an
  argument for changing it (quality, D8, is a separate one).
* **fp8 has no SNB vector decode path at all** (`ggml_vec_dot_f8_e4m3_f32` is AVX2+/AVX512-only,
  quants.c:1231; SNB falls through to the generic scalar loop, quants.c:1266), so the *native* FP8
  profiles are compute-bound per core (0.51x) and their TG ceiling collapses to 1.5 t/s (GLM-5.3
  `native`, 32 cores) against 2.0 t/s of memory time - which is why `d26`/`q4k` are the target
  profiles and why an fp8 GEMV is not worth writing (repack to Q8_0/Q4 at load instead, D4).
* Same shape of argument for `f16` weights (fp16-audit §5.3) - repack, never decode.

## Scenario table: the recommended target configuration (task 021 item 4)

Generated by `python tools/costmodel.py --scenarios` (grid in `scenarios.json`). Rows are
`{replicate dense + routed experts x r}` x `{owner, least-loaded}`; the four TG columns are
`{flat, hier} barrier` x `{fp16-scale LUT, fp32 repacked scales}`. `m` columns: `E[max]` experts per
node per layer, `RAM/node`, whether that fits 243 GB (1 TB x 95 % / 4, D20), bytes read per node per
token, the memory-only TG, the flat-barrier share of the token, and the bound. `*` marks the fastest
row whose RAM fits (ties -> fewer replicas, then fp32 scales, then the hierarchical barrier).

### dsv41 - profile `d26` - ctx 8,192

| r | routing | E[max] | RAM/node | fits | bytes/node | mem t/s | flat+lut | flat+fp32 | hier+lut | hier+fp32 | sync | bound |
|---:|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | owner | 2.81 | 133 GB | yes | 4.19 GB | 7.08 | 6.29 | 6.29 | 6.84 | 6.84 | 11 % | memory |
| 1 | least-loaded | 2.81 | 133 GB | yes | 4.19 GB | 7.08 | 6.29 | 6.29 | 6.84 | 6.84 | 11 % | memory |
| 1* | rows | 1.50 | 133 GB | yes | 3.21 GB | 9.26 | 7.94 | 7.94 | 8.85 | 8.85 | 14 % | memory |
| 2 | owner | 2.81 | 205 GB | yes | 4.19 GB | 7.08 | 6.29 | 6.29 | 6.84 | 6.84 | 11 % | memory |
| 2 | least-loaded | 2.09 | 205 GB | yes | 3.65 GB | 8.12 | 7.09 | 7.09 | 7.81 | 7.81 | 13 % | memory |
| 4 | owner | 2.81 | 349 GB | NO | 4.19 GB | 7.08 | 6.29 | 6.29 | 6.84 | 6.84 | 11 % | memory |
| 4 | least-loaded | 1.50 | 349 GB | NO | 3.21 GB | 9.22 | 7.91 | 7.91 | 8.82 | 8.82 | 14 % | memory |

- compute ceiling (32 cores, 2.9 GHz): 39.6 t/s with fp16-scale LUTs, 55.9 t/s after the D4 repack with fp32 scales. The scales axis moves compute only, so the lut/fp32 columns differ only when compute binds.
- Engram table 203 GB stored once (sharded 51 GB/node); a x4 copy would not fit
- NO = RAM/node exceeds 243 GB (1 TB x 95 % / 4, D20)
- **RECOMMENDED**: experts x1, row-sharded by node, hier barrier, fp32 scales -> **8.85 TG t/s**, 113.0 ms/token, 133 GB RAM/node, bound memory

### dsv41 - profile `d26` - ctx 131,072

| r | routing | E[max] | RAM/node | fits | bytes/node | mem t/s | flat+lut | flat+fp32 | hier+lut | hier+fp32 | sync | bound |
|---:|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | owner | 2.81 | 133 GB | yes | 4.19 GB | 7.08 | 6.28 | 6.28 | 6.84 | 6.84 | 11 % | memory |
| 1 | least-loaded | 2.81 | 133 GB | yes | 4.19 GB | 7.08 | 6.28 | 6.28 | 6.84 | 6.84 | 11 % | memory |
| 1* | rows | 1.50 | 133 GB | yes | 3.21 GB | 9.24 | 7.93 | 7.93 | 8.84 | 8.84 | 14 % | memory |
| 2 | owner | 2.81 | 205 GB | yes | 4.19 GB | 7.08 | 6.28 | 6.28 | 6.84 | 6.84 | 11 % | memory |
| 2 | least-loaded | 2.09 | 205 GB | yes | 3.65 GB | 8.11 | 7.08 | 7.08 | 7.80 | 7.80 | 13 % | memory |
| 4 | owner | 2.81 | 349 GB | NO | 4.19 GB | 7.08 | 6.28 | 6.28 | 6.84 | 6.84 | 11 % | memory |
| 4 | least-loaded | 1.50 | 349 GB | NO | 3.21 GB | 9.21 | 7.91 | 7.91 | 8.81 | 8.81 | 14 % | memory |

- compute ceiling (32 cores, 2.9 GHz): 39.5 t/s with fp16-scale LUTs, 55.8 t/s after the D4 repack with fp32 scales. The scales axis moves compute only, so the lut/fp32 columns differ only when compute binds.
- Engram table 203 GB stored once (sharded 51 GB/node); a x4 copy would not fit
- NO = RAM/node exceeds 243 GB (1 TB x 95 % / 4, D20)
- **RECOMMENDED**: experts x1, row-sharded by node, hier barrier, fp32 scales -> **8.84 TG t/s**, 113.2 ms/token, 133 GB RAM/node, bound memory

### glm53 - profile `q4k` - ctx 8,192

| r | routing | E[max] | RAM/node | fits | bytes/node | mem t/s | flat+lut | flat+fp32 | hier+lut | hier+fp32 | sync | bound |
|---:|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | owner | 3.51 | 114 GB | yes | 8.21 GB | 3.61 | 3.33 | 3.33 | 3.53 | 3.53 | 8 % | memory |
| 1 | least-loaded | 3.51 | 114 GB | yes | 8.21 GB | 3.61 | 3.33 | 3.33 | 3.53 | 3.53 | 8 % | memory |
| 1* | rows | 2.00 | 114 GB | yes | 5.80 GB | 5.10 | 4.57 | 4.57 | 4.94 | 4.94 | 10 % | memory |
| 2 | owner | 3.51 | 216 GB | yes | 8.21 GB | 3.61 | 3.33 | 3.33 | 3.53 | 3.53 | 8 % | memory |
| 2 | least-loaded | 2.65 | 216 GB | yes | 6.83 GB | 4.33 | 3.94 | 3.94 | 4.21 | 4.21 | 9 % | memory |
| 4 | owner | 3.51 | 420 GB | NO | 8.21 GB | 3.61 | 3.33 | 3.33 | 3.53 | 3.53 | 8 % | memory |
| 4 | least-loaded | 2.00 | 420 GB | NO | 5.80 GB | 5.08 | 4.55 | 4.55 | 4.92 | 4.92 | 10 % | memory |

- compute ceiling (32 cores, 2.9 GHz): 11.2 t/s with fp16-scale LUTs, 15.9 t/s after the D4 repack with fp32 scales. The scales axis moves compute only, so the lut/fp32 columns differ only when compute binds.
- NO = RAM/node exceeds 243 GB (1 TB x 95 % / 4, D20)
- **RECOMMENDED**: experts x1, row-sharded by node, hier barrier, fp32 scales -> **4.94 TG t/s**, 202.3 ms/token, 114 GB RAM/node, bound memory

### glm53 - profile `q4k` - ctx 131,072

| r | routing | E[max] | RAM/node | fits | bytes/node | mem t/s | flat+lut | flat+fp32 | hier+lut | hier+fp32 | sync | bound |
|---:|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | owner | 3.51 | 116 GB | yes | 8.29 GB | 3.57 | 3.30 | 3.30 | 3.49 | 3.49 | 8 % | memory |
| 1 | least-loaded | 3.51 | 116 GB | yes | 8.29 GB | 3.57 | 3.30 | 3.30 | 3.49 | 3.49 | 8 % | memory |
| 1* | rows | 2.00 | 116 GB | yes | 5.88 GB | 5.03 | 4.51 | 4.51 | 4.88 | 4.88 | 10 % | memory |
| 2 | owner | 3.51 | 218 GB | yes | 8.29 GB | 3.57 | 3.30 | 3.30 | 3.49 | 3.49 | 8 % | memory |
| 2 | least-loaded | 2.65 | 218 GB | yes | 6.91 GB | 4.28 | 3.89 | 3.89 | 4.16 | 4.16 | 9 % | memory |
| 4 | owner | 3.51 | 421 GB | NO | 8.29 GB | 3.57 | 3.30 | 3.30 | 3.49 | 3.49 | 8 % | memory |
| 4 | least-loaded | 2.00 | 421 GB | NO | 5.88 GB | 5.01 | 4.49 | 4.49 | 4.86 | 4.86 | 10 % | memory |

- compute ceiling (32 cores, 2.9 GHz): 11.2 t/s with fp16-scale LUTs, 15.8 t/s after the D4 repack with fp32 scales. The scales axis moves compute only, so the lut/fp32 columns differ only when compute binds.
- NO = RAM/node exceeds 243 GB (1 TB x 95 % / 4, D20)
- **RECOMMENDED**: experts x1, row-sharded by node, hier barrier, fp32 scales -> **4.88 TG t/s**, 205.1 ms/token, 116 GB RAM/node, bound memory

**Target configuration for the plan (task 032, M2 decision PLAN §2.1): dense replicated x4 + routed experts
x1 row-sharded by node (`rows`) + hierarchical barrier + fp32 scales after the D4 repack.** Task 021's
recommendation (experts x2 + `least-loaded`) stays the fallback; `rows` replaces it because it reaches the
x4 bytes/node at x1 RAM.

* DSV4.1 `d26`: **8.84 t/s** at ctx 128K (8.85 at 8K), 113.2 ms/token, 133 GB RAM/node, 3.21 GB read per node
  per token - vs **7.80 t/s** / 205 GB for x2 `least-loaded` (+13 %, -72 GB/node).
* GLM-5.3 `q4k`: **4.88 t/s** at ctx 128K (4.94 at 8K), 116 GB RAM/node - vs **4.16 t/s** / 218 GB for x2
  `least-loaded` (+17 %).
* Why `rows` beats every whole-expert placement: node k holds rows R_k of *every* expert and computes them, so
  each node reads exactly `experts/N` of every active expert from local DRAM - `E[max] = top-k/N` by
  construction (1.50 of 6, 2.00 of 8), the same bytes/node as x4 `least-loaded` (which does not fit). The
  price is a small cross-node term: `down` (split by its output rows) reads the whole SwiGLU vector
  (`top-k x moe_inter x 4 B` per MoE layer = 2.21 MB/token DSV4.1, 4.92 MB/token GLM-5.3), (N-1)/N of it
  remote, after the barrier that already separates the two MUL_MAT_IDs; the expert all-reduce of the
  whole-expert placements disappears (each node's output rows are complete).
* x2 `least-loaded` still needs no kernel split and keeps working with `--numa replicate
  GGML_NUMA_SHARD_EXPERTS=0` + a holder-aware dispatch (task 024); it is the fallback if the SwiGLU exchange
  turns out slower on the box than modelled (the box run is the only way to know, D25/D12).
* The barrier stays the second lever (14 % of the token at the flat mainline barrier for `rows`, 4 % hier).
* Earlier text (task 021): "experts x2 + least-loaded -> 7.80 / 4.16 t/s" - same numbers as the x2 rows above.

## Speculative decoding (task 031): `--spec D,A`, `--spec-grid`

```
python tools/costmodel.py --model dsv41 --spec 3,0.7                  # DSpark, d26, ctx 128K
python tools/costmodel.py --model glm53 --spec 2,0.85 --ctx 8192      # MTP, q4k
python tools/costmodel.py --model dsv41 --spec 4,0.5 --spec-method ngram --spec-expert-reuse 0.5
python tools/costmodel.py --spec-grid                                 # all task-031 tables (~8 min, MC)
```

Always at the recommended target configuration (dense x4 row-split, routed experts x2
`least-loaded`, hierarchical barrier, fp32 scales). One speculative **step** = one drafter call +
one target forward over the verification batch of `n = 1 + d` tokens:

* **tokens/step** = `1 + a + ... + a^d` (per-position acceptance `a`, i.i.d.; the first rejected
  draft ends the step, the target's own token always counts).
* **verify(n)** (`spec_verify_step`): dense weights + head read **once** (the SNB GEMV paths read a
  weight once for all n columns; since task 031 no batch of <= 16 tokens takes a GEMM path, which is
  also what makes the verification lossless); routed experts = the **union** of the n tokens' top-k
  per layer, `E(1 - (1 - k/E)^n)` for independent routing, placed with the same `E[max node load]`
  machinery as v2 (MC for large unions); KV and index-K bytes once per step (FA and the fused indexer
  loop the n queries over the same per-thread KV slice, which stays in L3); Engram rows and the
  cross-socket activation exchange x n; barriers once per step; compute x n.
* **draft** (`spec_draft_step`): DSpark = one forward over `d + 1` block positions through 3 full DSV4
  blocks (each with top-3 of 128 MXFP4 experts), the target's LM head (read once), the Markov head
  (`markov_w2`, one GEMV per chained position) and the fc injection; drafter replicated x4. MTP = `d`
  sequential passes through the NextN block (+ `eh_proj`) and the LM head, the first one also catching
  up the accepted tokens. n-gram = free.
* `--spec-expert-reuse R` blends independent routing (0, default: the upper bound on the union) with
  fully shared experts (1). Real text has some token-to-token expert locality; how much is not known
  for these models (field-kit item).

Main result: on these MoE models the verify batch is **not** almost free - at n = 4 the expert union is
~3.9x (DSV4.1) / ~3.8x (GLM-5.3) the batch-1 experts per layer, so a verify step costs 1.9x (DSV4.1)
/ 2.3x (GLM) a batch-1 token. Speculation pays from a per-position acceptance of ~0.43-0.56 (DSpark
d = 1..3) / ~0.49-0.67 (MTP d = 1..3) with independent routing. Tables and the proposed defaults:
`docs/research/spec-decoding-snb.md`.

## v3 (task 036): parallel streams in one decode step (`--streams`)

`llama-server -np N` puts one token of every active slot into **one ubatch**, so a decode step of
`s` streams is one graph with `n = s` columns - not `s` graphs. `--streams 1,2,3` (or `all`) adds
section 9 to the report: one row per `s` with the per-step bytes, the memory/sync/compute terms and
the **aggregate** t/s (`s / step time`), plus the per-stream rate for latency.

How the step is costed (`tg_placement_v2(..., streams=s)`):

| term | per step of `s` tokens | why |
|---|---|---|
| dense weights | **once** | one GEMV with `s <= 4` columns reads each weight once (kernel-mxfp4-tg.md §3) - true for the repacked types only |
| routed experts | once per **distinct** active expert, `E x (1 - (1 - topk/E)^s)` per layer | `MUL_MAT_ID` groups the `s x topk` (token, expert) pairs per expert and calls the GEMV once per active expert with `c <= s` columns |
| KV + indexer + Engram random rows | **`s x`** | every stream reads its own prefix |
| FLOPs | **`s x`** | every column runs its own dot products, so the aggregate compute ceiling does not move |
| barriers, QPI | one barrier per node per *step* (QPI `x s`, the activations are `s` rows) | a barrier is one serialization point per node per step |
| per-node expert imbalance | one-token `E[max]` factor held constant | conservative: more draws per step balance better, which the model does not claim |

`streams = 1` reproduces the per-token numbers bit for bit (`--selftest` checks bytes/node and TG),
so v1/v2 output is unchanged when the flag is absent.

Results at ctx 128K with the recommended configuration (experts x2, least-loaded, hier barrier):

| model/profile | 1 stream | 2 streams | 3 streams |
|---|---:|---:|---:|
| `dsv41` d26 | 7.80 t/s | 11.02 t/s (1.41x) | 12.83 t/s (1.65x) |
| `glm53` q4k | 4.16 t/s | 5.21 t/s (1.25x) | 5.74 t/s (1.38x) |

Aggregate, not per-stream: at 3 streams each request runs at 4.28 t/s (DSV4.1) / 1.91 t/s (GLM).
The gain is well below `s` because the routed experts dominate these profiles and each extra stream
activates ~6-8 *new* experts, which costs a full expert read each; only the dense part amortizes, and
only where a multi-column kernel exists (MXFP4 today; Q8_0/Q4_K/Q6_K/IQ4 are tasks 020/025/034/035).
Details, the traced op/n/path table and the serving recommendations:
`docs/research/multi-stream-serving.md`.

`--json` carries the same rows under `streams[]` (plus `streams_config`); the markdown section uses
the configuration section 6 recommends, the JSON rows use `--expert-replicas`/`--routing`'s last
value, so pass the same flags to both if you diff them.

## Assumptions (and who says so)

1. **1 MAC per weight byte-group per token**, i.e. a GEMV with perfect 100 % utilisation of the
   int8/FP32 pipe; this is the roofline assumption of `docs/research/target-hardware.md` §4.
2. **Target bandwidth**: 30 GB/s per socket / 120 GB/s total realistic read (target-hardware.md
   "Numbers the plan should use"; measured STREAM triad 83-95 GB/s). Theoretical is 170.7 GB/s.
   *This single number scales every TG estimate.*
3. **Remote**: 4.4 GB/s per 8-thread stream, 12.5 GB/s per source node when all 32 cores hammer one
   node (target-hardware.md §0/§1, S5). `naive` uses the 12.5 GB/s figure as the per-source
   serving limit, which is why it lands ~1.8x below `ideal` ("cross-socket roughly halves",
   models.md §4.1).
4. **Compute**: int8 realistic 186 GMAC/s/socket, FP32 peak 185.5 MAC/s/socket (= 371 GFLOPS),
   744 vs 742 GMAC/s total (target-hardware.md §4).
5. **Cluster/barrier**: hierarchical 4-socket barrier 1.25 us; activation exchange only
   (target-hardware.md §1). v1 only costs the 2-3 *placement* syncs per layer (100-150 us/token);
   the real per-token barrier budget from the op inventory is 4 000-5 100 barriers and is modelled
   separately in the v2 part below (5.0 ms hierarchical to 17.9 ms flat at 32 threads).
6. **KV bytes read** assume no cross-layer L3 reuse: a DSV4.1 token has up to 8 consecutive layers
   reading the *same* 4-source latents, and 512 latents x 512 B = 262 kB fits in the 20 MB L3, so
   the true read traffic is lower - treat the KV row as an upper bound.
7. **DSV4.1 Engram**: 48 random rows x 256 B per token (models.md §1.4, from DS-rep); at `mxfp8`
   (264 B/row) that is 98.3 kB/token, i.e. bandwidth-negligible but latency-visible.
8. **DSV4.1 indexer scan**: every index-source layer (8) scans its own pool
   (`ctx / compress_ratio`, capped at the 16384-position candidate pool for layers >= 20):
   18.9 MB/token at 128K. `models.md` §1.5 quotes 4.4 MB for the layer-2 source alone; both are
   negligible against 13 GB of weights.
9. **GLM-5.3 indexer**: all 21 "full" layers scan the whole prefix (models.md §2.5) -> 352 MB/token
   at 128K FP8.
10. **RAM**: D20 (1 TB x 95 %), Engram table at `engram_table` type, KV at `--ctx`.
11. **Not modelled**: speculative decoding in the default report (see "Speculative decoding
    (task 031)" above, `--spec` / `--spec-grid`), prefill specialities of DSV4.1's CED encoder (`prefill ~ O(NL/2)`, models.md §1.2 -
    so DSV4.1 PP here is conservative), disk->RAM streaming and mmap paging (D30), kernel
    efficiency (that is what uiCA/llvm-mca budgets are for).

v2 additions (task 021) - each is also written down next to its value in `sync.json` /
`compute.json`:

12. **Expert placement is deterministic and balanced** (`e % nodes` + round-robin replicas). A real
    planner (task 010) may place by measured expert frequency; the model only says what a balanced
    placement gives. Routing is per token, on whole experts (no intra-expert split except at
    `r == nodes`, where the natural implementation row-splits and the model says so).
13. **Routing prior**: uniform by default; Zipf is a sensitivity. No published expert-frequency
    data exists for either model (models.md §1.8/§2.8), so this is the honest default rather than a
    modelled fact. The token's home node in `local-first` is round-robin (uniform); the benefit of
    keeping the activation local is *not* modelled beyond the fixed activation term.
14. **Barrier counts are mainline's** (one thread pool over 4 sockets, op-inventory §7) - i.e. they
    describe today's engine, not the per-node worker groups task 015 will build. The two reduction
    options (src1 pack reuse, tiny-node fusion) are the ones with a published count; the pack-reuse
    count (5 / 7 distinct src1 tensors per layer) is an *estimate* derived from op-inventory §5, and
    says so in `sync.json`.
15. **The sync term is additive** - every barrier is a serialization point, so sync is added to the
    memory time instead of overlapping with it (task 021 spec). Per-barrier load imbalance is not
    modelled (op-inventory §7 gives no number).
16. **Cycles/weight are static uop counts**, not measurements: the AVX1 branch of the kernel in this
    tree, over the SNB port table (target-hardware.md §3), with the fp16-scale LUT at 1.3 cycles per
    lookup calibrated to the audit's 0.5-1.1 G lookups/token. Only `f16` uses a quoted uiCA/
    llvm-mca figure (fp16-audit §6.3). Every other row in `compute.json` carries `"assumed": true`
    and a derivation - treat it as an estimate with a date, and replace it with a uiCA run when the
    kernel exists (tasks 008/017/019/020).
17. **`fp8` costs the scalar generic path** because that is what SNB executes today
    (quants.c:1266); `repacked` is deliberately kept equal to `today` because no SNB-viable fp8
    decode exists in the tree - the recommendation is to repack fp8 checkpoints to Q8_0/4-bit at
    load (D4), which is a modelling statement, not a kernel plan.

## Validation

`--selftest` runs 81 numeric checks plus 31 structural ones:

* 53 hand numbers from `docs/research/models.md` §1.4/§1.5/§2.4/§2.5 (tolerances printed per row,
  3 % unless stated) plus structure (RAM fit, TG ordering, KV sharing) - the v1 set, unchanged;
* **v2 item 1**: `E[max]` against brute-force enumeration of all expert subsets for a small model
  (`E=8,k=3` and `E=16,k=4`) and Monte-Carlo against the exact value for the real shapes;
  invariants: r=1 == any policy, `owner` invariant in `r`, `r=nodes` + `least-loaded` == `topk/nodes`,
  `E[max] >= topk/nodes` for every prior, MC deterministic for a fixed seed, ZIPF within 15 % of
  uniform;
* **v2 placement vs v1**: r=1 + `owner` reproduces v1 `shard` (bytes/node, QPI bytes, memory t/s)
  and r=4 + `least-loaded` reproduces v1 `replicate` (bytes/node and TG within 0.8 %), so the new
  model is a strict generalisation;
* **v2 item 2**: barrier totals against op-inventory §7, the hier/flat/tiny-fusion milliseconds
  against its published rows (2 % / 15 % / 2 %), and "pack reuse removes exactly the pack
  barriers";
* **v3 item 4 (task 036)**: `expert_union` against hand values (`384 x (1 - (378/384)^s)` etc.),
  `streams = 1` identity with the per-token placement (bytes/node and TG, 1e-9), and the stream
  invariants (aggregate TG rises sub-linearly, per-stream TG falls, only the KV/random term scales
  with `s`, 3-stream expert bytes < 3x one token);
* **v2 item 3**: fp16-scale lookups/token against fp16-audit §4 (0.5-1.1 G for DSV4.1, ~0.3 G for
  GLM-5.3) and a synthetic all-4-cycles/32-w profile that must reproduce v1's int8 compute ceiling
  (41.7 t/s) - i.e. the two compute models agree where they overlap.

Also, when a GGUF header is present in `tmp/`, the GGUF path and the config path are cross-checked
for the same model (Qwen2.5-0.5B: params and KV identical to 0.1 %).

```
python tools/costmodel.py --selftest
```

The current agreement with the docs' hand numbers is <= 3 % on every row (most <= 1 %).
`--no-v2` prints exactly v1's report (diffed against `main`: byte-identical apart from the corrected
`E[max]`/`shard` row).

Two things worth knowing when comparing:

* `models.md`'s "total /token" columns are **weight bytes only** (their tables have no KV row);
  the tool reports both (`totals.weight_bytes` and `totals.bytes_per_token`), and the table's
  total is the full per-token read that TG divides by.
* `models.md` §1.2/§1.3 describe the DSV4.1 gate as having "two F32 biases"; the safetensors
  headers show `ffn.gate.bias` / `bias_vl` are `[384]` vectors, not `[384,5120]`, so the doc's
  7.8 MB/layer figure is right and the shape description is a typo.

## Adding a model

* Standard GQA / MoE arch: put the HF `config.json` in `tools/costmodel/configs/`, add an alias in
  `MODEL_ALIASES` - the generic model reads `hidden_size`, `num_hidden_layers`,
  `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`,
  `n_routed_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `tie_word_embeddings`.
* New architecture family: add a `*_from_config()` that returns a `Model` (one `Comp` per cost
  component, one `KvSpec` subclass for the positional/KV scheme). `Comp.params` is the *logical*
  weight count read per token, `store_params` the count that must exist in RAM.

## Prefill (task 039): `--prefill N[,N...]|all`

```
python tools/costmodel.py --model dsv41 --prefill all          # d26, 8K/32K/128K/256K
python tools/costmodel.py --model glm53 --prefill 131072 --ubatch 2048
python tools/costmodel.py --model glm53 --prefill all --json   # per component, both FA paths, levers
```

Time per **prompt token** of prefilling an N-token prompt from an empty cache, per component
(weight GEMMs by type, routed experts with the per-expert column distribution of one ubatch, the
flash-attention op over the visible keys and the mask walk, attention masks, indexer score pass and
top-k, barriers per ubatch, QPI activation exchange), each costed as `max(compute, DRAM)` on 32 cores,
for the FA per-row path of main (`old`) and the task-039 path (`new`), plus a lever table on top of each.
Kernel rates (uiCA SNB where available, `"assumed": true` otherwise) and their sources live in
`tools/costmodel/prefill.json`. DSV4.1 runs only its CED encoder layers (0..20) on every prompt token
(`src/models/deepseek41.cpp` pruning); GLM-5.3 runs all 78. Write-up: `docs/research/prefill-snb.md`.
`--selftest` includes 10 prefill checks.
