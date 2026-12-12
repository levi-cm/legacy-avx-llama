# Sandy Bridge gate coverage for DeepSeek V4.1 and GLM-5.3

Task 099, baseline `2ba7d5b`. This map is about which branches the tests and
small fixtures exercise. It makes no inference about throughput on the target.
See [the op inventory](op-inventory.md) for the real-model layer roles and the
target shapes behind the small cases.

## Reading the coverage

- **Kernel** means a gate test compares that path with a scalar or independent
  reference. **Graph** means a graph block is recomputed from published formulas,
  or a model test checks a stated invariant across two executions.
- **Exercise** means an execution under the oracle is incidental to another
  assertion. A kernel can run in both sides of a comparison and have a shared bug.
- **Native** means an applicable case exists in the full backend-ops suite or
  a standalone harness outside the routine gate. It needs its own invocation.
  **Gap** means there is no evidence for that combination in the mapped checks.
- **TG** is one token; **SV** is a multi-token speculative verification batch;
  **PP** is prompt processing. For a matmul, dispatch is determined by the
  actual activation dimensions, including the group/expert dimensions. In
  particular the `n=` field in the kernel trace for `MUL_MAT_ID` is flattened;
  it does not measure how many tokens each expert receives.

## Reproducing the model traces

The trunk fixtures are `tiny-deepseek41-f32-mxfp4-moe.gguf` (D26 mixture) and
`tiny-glm-dsa-f32-q4_k.gguf` (deployment-style weight quantization). Run each
with and without fake NUMA in a fresh process. To capture the target features
of real speculative decoding, use `--layer-inp 1,3` on DeepSeek and
`--nextn` on GLM in the verification test. The test intentionally submits
every width from 2 through 5, even when a random-weight drafter would propose
no useful tokens. It also checks the n=1 execution before and after rejecting
drafts.

```bash
BIN=.dev/build-snb/bin
TINY=C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/models/tiny
PROMPT='The quick brown fox jumps over the lazy dog while the small cat sleeps on the warm windowsill and dreams about fish, birds and long summer days.'

export LLAMA_OP_DUMP=1 GGML_KERNEL_PATH=1 GGML_FA_HC_DEBUG=1 GGML_FA_PREFILL_SNB_DEBUG=1
# For a second process with fake NUMA, also export the following and add
# --numa replicate to the end of each command.
# GGML_NUMA_FAKE_NODES=2 GGML_NUMA_TRACE=1 GGML_NUMA_REPACK=1
# GGML_NUMA_SHARD_EXPERTS=1 GGML_NUMA_REPL_EXPERTS=0 GGML_NUMA_REPL_MAX_MIB=4096

# Substitute the GLM path for the second trunk. Keep both streams in the
# same log so kernel events can be matched with the preceding graph header.
MODEL="$TINY/tiny-deepseek41-f32-mxfp4-moe.gguf"
bash scripts/oracle-run.sh --timeout 120 -- "$BIN/llama-cli.exe" -m "$MODEL" -p "$PROMPT" \
    -n 4 -t 2 -tb 2 -c 256 --temp 0 --ignore-eos --no-warmup -st
bash scripts/oracle-run.sh --timeout 120 -- "$BIN/test-spec-batch-invariance.exe" -m "$MODEL" \
    -t 2 --n-max 5 --steps 5 --prompt 36 --one-batch --layer-inp 1,3
# Use --nextn in place of --layer-inp 1,3 for the GLM verification trace.
```

`LLAMA_OP_DUMP` prints node shapes and the first two input types. Drop the
lines marked `(skipped)`. `GGML_KERNEL_PATH` identifies plain, extra-buffer
and fused gate/up dispatch for the traced ops. For attention it prints row
indirection, while `GGML_FA_HC_DEBUG` and `GGML_FA_PREFILL_SNB_DEBUG` can
identify the inner Q8 kernels. The NUMA trace reports both tensor placement
and counts of kernels actually executed. The dump itself describes the
scheduled graph before run-time fusion. It cannot certify that each named
node executed independently. Internal branches excluded from these traces
can be inferred from dimensions and dispatch predicates where the inputs
are known.

### Observed traces

The 12 native runs on PCAlina exited 0. Both fixtures gave bit-identical
verification logits at n=2–5 with NUMA off and with two fake nodes. The
73-token DeepSeek prompt had 348 compute-marked nodes, and its steady
single-token decode graphs had 379. GLM's 78-token prompt and steady
single-token graphs each had 193. The verification harness used a separate
35-token prefill before each n=2–5 test. Counts are before CPU graph fusion.

| Model and shape class | Observed types and dispatch | Fake-node execution trace |
|---|---|---|
| DeepSeek TG, SV, PP dense | F32 plain plus Q8_0 R4, including `attn_wo_a` with two groups and 32 output rows per group. | `CPU_NUMA_REPL_PACKED q8_0_r4_snb` for MUL_MAT and GET_ROWS. |
| DeepSeek TG, SV, PP routed | MXFP4 × F32, ordinary repack and `repack+glu` both reported. | `CPU_NUMA_SHARD mxfp4_r4_snb` ran MUL_MAT_ID and SWIGLU_CLAMP. |
| GLM TG, SV, PP dense | F32, Q5_0, Q5_K plain; Q4_K plain and R4; Q6_K and Q8_0 R4. These are the tensor types in the mixed Q4_K fixture. | `CPU_NUMA_REPL_PACKED` Q4_K, Q6_K and Q8_0 layouts ran MUL_MAT. |
| GLM TG, SV, PP routed | Q4_K and Q6_K × F32, ordinary repack. | `CPU_NUMA_SHARD` Q4_K and Q6_K layouts ran MUL_MAT_ID. |
| Both indexers | F32 Q, Q8_0 cache, F32 scores, with 256 candidate columns in the sample. Inferred from dispatch: singleton row scan can use six-row tiles when the visible run is long enough; verification uses row scan; prompts use the prefill tile. | The operator was present in both modes. The NUMA extra-buffer summary does not identify the indexer's inner loop. |
| DeepSeek flash attention | Q8_0 K=V, DK/DV 64/64, four query heads. Direct FA after upstream row gathering at decode sizes. `fa-hc` reported singleton and short-query execution, including a 264-column gathered cache. `fa-prefill-snb` reported n=73 and 256/512 cache rows. | Same attention paths in both modes. The trace's `kv_rows=-1` is consistent with the separate graph gather. |
| GLM flash attention | Q8_0 shared K backing, DK/DV 64/32, four query heads, 256 cache rows. `fa-hc` reported n=1–4; n=5 is past its dispatch limit. `fa-prefill-snb` reported n=78 in the CLI and n=35 in the test. | Same attention paths in both modes. The graph supplies a TOP_K_MASK and a column bound, with `kv_rows=-1`. |

The native speculative CLI runs also loaded the random-weight fixtures from
`gen_spec_tiny.py --src-dir "$TINY" --out-dir tmp/coverage/drafters`. DeepSeek
used `--spec-type draft-dspark -md tmp/coverage/drafters/tiny-dspark-dsv41-f32.gguf`.
The trace showed the F32 drafter/Markov graphs and four-token target
verification. GLM used the generated `tiny-glm-dsa-mtp-f32.gguf` with
`--spec-type draft-mtp` and showed the `mtp_*` layer, including the F32
embedding gather, concatenation and `eh_proj` matmul. Both were run at
`-n 12 -t 2 -tb 2 -td 2 -tbd 2 --spec-draft-n-max 3 --spec-draft-p-min 0`,
with the CLI flags above and each NUMA setting. The F32 GLM draft run
supplements the Q4_K trunk trace. These draft runs establish path execution,
while the separate fixed verification batches provide the bitwise oracle.

## Model graph coverage matrix

The shape classes below describe the graph paths. Quantized inputs generally
accumulate to F32. Layout-only nodes such as VIEW, PERMUTE, TRANSPOSE and
RESHAPE are excluded. Results for one path and shape class apply only to that
combination.

| Op and types | Shape and CPU path | SDE coverage and gaps |
|---|---|---|
| MUL_MAT, Q8_0 × F32 | DeepSeek dense and shared projections, including grouped 3-D `wo_a`. R4 and plain fallbacks, singleton, small batch and PP. | **Kernel** TBO Q8 repack including grouped/permuted A/B shapes, the dedicated Q8 unit, packed NUMA probes and mixed-DSV4.1 NUMA **graph** check. |
| MUL_MAT, Q4_K/Q6_K × F32 | GLM K-quant dense, shared FFN and output projections, subject to shape eligibility. R4 per-column and PP or plain fallback. | **Kernel** TBO K-quant R4/standard groups. DSV4.1 mixed fixture also uses these in NUMA; no GLM Q4_K whole-graph check under SDE. |
| MUL_MAT, Q5_0/Q5_K × F32 | GLM Q4_K fixture's mixed-weight projections. Plain dispatch in TG, SV and PP. | **Native** TBO cases, omitted by the routine TBO type set. Native model traces cover execution. |
| MUL_MAT, F32/BF16/F16 × F32 | Plain router, light projections and GLM absorbed MLA. Includes strided per-head and small-output classes as well as regular projections. | **Kernel** canonical plain TBO and tiled/FP conversion units. **Graph** reference variants for model projections; other strided/type combinations are **native**. |
| MUL_MAT, Hadamard hint, F32 × F32 | Cache rotations in DeepSeek Q8 attention and GLM indexer. A power-of-two transform lowered to FWHT inside the CPU matmul dispatcher. | **Graph** default Q8 KV and GLM indexer formulas. Canonical TBO MUL_MAT alone does not test the Hadamard hint. |
| MUL_MAT_ID / GLU, MXFP4 × F32, I32 IDs | DeepSeek expert gate/up/down, singleton, small batches and PP. Fused clamp SwiGLU when the graph and buffer permit; R4 or plain fallback for routed projections. | **Kernel** MXFP4 matmul-ID and fused-GLU unit; **graph** bitwise DSV4.1 verification with ordinary and fake-NUMA buffers. |
| MUL_MAT_ID / GLU, K-quants × F32, I32 IDs | GLM router-selected experts; per-expert columns and route skew determine GEMV vs GEMM. Separate F32 SwiGLU. | **Kernel** compact repack tests include repeated/strided/negative IDs and diverse expert counts. **Graph** GLM F32/Q8 formulas. GLM's Q4_K expert distribution is outside the SDE model tests. |
| LIGHTNING_INDEXER, F32 Q, typed K, F16 mask | Both models. Singleton six-row TG tile if eligible, row scan for verification below 17 queries, prefill tile from 17. Score output F32. | **Kernel** singleton tile unit (F16/BF16/Q8); six-/four-row tails and strided Q. **Graph** indexer formulas; 099 adds explicit F16 cutoff and Q8 scatter. |
| TOP_K, ARGSORT, F32 → I32; TOP_K_MASK, F16/F32 masks | Expert logits and index selection. DeepSeek sorts gathered positions before short-batch FA; GLM masks MLA cache and reuses picks across IndexShare layers. | **Kernel** selection and cell-mask unit. **Graph** top-k and IndexShare, gathered-vs-full check. Block candidate selection has **native** op cases and no same-arch fixture. |
| FLASH_ATTN_EXT, F32 Q and F16/F32/Q8 K/V | DeepSeek SWA and compressed-KV selection. K=V, attention sinks and singleton/short-query gather upstream. Longer prefill selects keys with a mask. GLM MLA uses a V prefix of K, asymmetric head widths and the sparse column hint. | **Kernel** dense TBO, specialized Q8 decode/prefill, NUMA KV placement, 099 sparse Q8 tests. **Graph** F32/default-KV PP numerics and F32 ubatch equivalence. Long sparse TG and a physical NUMA topology remain gaps. |
| GET_ROWS, F32/F16/Q8/quantized rows or I32 positions, I32/I64 IDs | Token and Engram lookups, routed weights and sparse cache/mask gathering. Plain gather, packed Q8 lookup, NUMA-row table, and exact I32 row reordering. | **Kernel** TBO lookup, MXFP8 and NUMA KV/repack units. **Graph** Engram hash/state and sparse row positions. Canonical gather filters cover fewer stride combinations than native TBO. |
| SET_ROWS, F32 activations → F32/F16/Q8 KV, I64/I32 IDs; CPY | Cache writes, compressor state restore and F32↔cache casts. PP/SV batches write multiple positions. | **Kernel** canonical TBO, FP conversion/quantizer and NUMA KV write tests. **Graph** DSV4.1 history/rollback. General overlapping/permuted CPY cases have **native** tests. |
| DSV4_HC_MIX/PRE/COMB/POST, F32 | DeepSeek only, four residual streams; fused F32 mix versus matmul plus explicit combine, 20 Sinkhorn iterations, per-token reduction and mix. | **Kernel** tiny-ops and TBO HC_MIX. **Graph** F32 mHC and D26 alternative, including planted formula errors. |
| ROPE, ROPE_BACK, F32; RMS_NORM, NORM, F32 | Both models use interleaved RoPE and F32 activations. DeepSeek uses partial tail rotation, inverse attention rotation and compressed RoPE bases. GLM uses input/indexer and distinct MLA latent normalization. | **Kernel** rope layouts, offsets/inverse and norm units; **graph** architecture-specific formula stress. The tiny variants have no DeepSeek long-context YaRN. |
| ADD, MUL, DIV, SUM_ROWS, SCALE, CLAMP, SQRT, UNARY, SOFT_MAX, F32 | Per-token broadcast/output operations, routing, mHC, compressor and Engram branches; masked/softmax rows in the compressor. | **Kernel** arithmetic and reductions in tiny-ops and filtered TBO. **Graph** routing, mHC, compressor and Engram; individual layout/path combinations vary. |
| CONT, CONCAT, REPEAT, FILL | F32 activation/state tensors, I32 contiguous indices, F16 masks, Q8 cache rows. DeepSeek uses quantized concatenation to broadcast the window in short verification batches and gather compressed rows. | **Kernel** canonical CONT, **graph/exercise** cache and feature assembly. Quantized/strided CONCAT and other noncanonical copies have **native** cases where supported. |

## Gate steps

This is the Windows SDE `-snb` gate. The Linux gate uses QEMU SandyBridge and
a strict ELF instruction scan. At this baseline its generic backend-ops
invocation omits `-b CPU` and reports a skip. The Windows TBO rows below
therefore establish SDE coverage only.

| Step in [gate.sh](../../scripts/gate.sh) | Evidence for the target graphs |
|---|---|
| SNB build, project object scan, linked-image scan, Linux syntax check | ISA/build evidence. The Windows image scan permits CRT/STL warnings; the object scan checks project objects. The Zig syntax check exercises Linux compilation only. |
| `test-backend-ops`, [tbo.sh](../../scripts/tbo.sh) | See the group mapping below. Only this Windows invocation selects `-b CPU` and compares the optimized CPU graph with CPU `use_ref`. |
| `test-quantize-fns`, `test-fp16-snb`, `test-bf16-snb`, `test-mxfp8` | Quantization/dot and conversion primitives, BF16 paths, MXFP8 conversion and row gathers. Useful below the graph dispatch level. |
| `test-tiled-mulmat`, `test-src1-pack-reuse`, `test-q8-0-tg-snb` | Plain tiled matmul, activation-pack sharing, Q8 R4 kernels against dedicated references. |
| `test-mxfp4-repack`, `test-q4k-repack`, `test-iq4-q4_0-repack`, `test-q6_K-repack`, `test-mxfp4-moe-glu` | Format/layout checks and per-format kernel cases; MXFP4 fused gate/up + clamped SwiGLU compared with the unfused result. |
| `test-fa-q8_0-hc`, `test-fa-prefill-snb` | Q8 heads-as-columns and split/reduction arithmetic; dedicated Q8 prefill including DK ≠ DV and V sharing storage with K. Kernel-level coverage of these primitives does not establish indexed attention dispatch. |
| `test-snb-tiny-ops` | Binary/unary ops, RMS/normalization and reductions, RoPE, mHC PRE/POST/COMB/MIX, router sort/top-k, F16/F32 cell TOP_K_MASK, and F16/BF16/Q8 indexer TG (including strided queries and tails). |
| `test-moe-cache-ops`, `test-mla-kshift` | MoE/cache primitives and MLA cache shift invariants. Cache shifting is tested outside DSV4.1/GLM's cache-reuse refusal paths. |
| `test-numa-plan`, `test-numa-repl`, `test-numa-shard`, `test-numa-repack`, `test-numa-kv`, `test-barrier-hier` | Fake-topology layout and execution checks. Dense replicas, expert shards, packed token lookup and grouped Q8 weights, KV writes/reads and buffer-local placement. NUMA KV tests compare with the ordinary buffer path and poison remote replicas. Fake nodes do not exercise Linux physical allocation or pinning. |
| `test-spec-batch-invariance` | DSV4.1 D26, native buffer topology, SDE, Q8 KV. Checks all logit rows bitwise for n=2–5 against n=1 while accepting/rejecting draft prefixes. |
| [numa-spec-invariance.sh](../../scripts/numa-spec-invariance.sh) | Mixed DSV4.1 fixture, 2/4 fake nodes, verification n=1–16 and rollback. Requires execution counts for packed dense MXFP4, Q8_0, Q4_K, Q4_0, IQ4_NL, IQ4_XS, Q6_K; expert shards for all those except Q8_0; also packed Q8 lookup and sharded MXFP4 fused GLU. Fixture quantization and router pinning run natively on Windows under the run lock. |
| `test-engram-mxfp8` | DSV4.1 conversion and model equivalence for synthetic Engram tables, including fake-node placement. The D26 tiny model alone does not establish MXFP8 Engram coverage. |
| [graph-ref-check.sh](../../scripts/graph-ref-check.sh) | Reference formulas and chunked-vs-full prompt checks, detailed below. Eval callbacks split execution, so they cannot prove multi-node CPU fusions. |
| `test-backend-tensor`, `test-gguf`, `test-tune-profile`, `test-sleep`, binary version smokes, `server-lan-check` | Generic tensor/format/tuning/runtime/smoke coverage. LAN check uses tiny Llama and tests authentication and serving behavior. These add no target-specific kernel comparison. |

### Backend-ops groups

| Group(s) | Shape, type and path checked |
|---|---|
| `dsv4_hc_mix` | F32 mHC MIX, n=1 and multiple tokens, including odd widths and the model hidden width. |
| `mul_mat`, `mul_mat_id_moe/pp/tg` | Plain CPU matmul, canonical dense n=1/4, format-specific expert picks. Includes F32/BF16/F16 and quantized types where supported; see the actual regex for the operand types and widths. The PP group covers ordinary Q8_0 experts; it does not establish Q8_0 expert TG. |
| Nine `*_repack*` groups | Dense and routed MXFP4, Q4_K, Q6_K, Q4_0/IQ4_NL/IQ4_XS, dense-only Q8_0. Tagged shapes cover n=1–4, 5–16, >16, block/row/column tails, and routed ID layouts. Dense Q8 includes grouped/permuted B, including the DSV4.1 output projection. These are CPU format buffers, with the NUMA counterparts checked separately. |
| `flash_attn_kv/prefill/bf16` | Dense F16/Q8 KV at singleton and prefill sizes, plus BF16 singleton and three-query masks/sinks. The filters require the ordinary FA fixture variables, so they exclude the indexed-row fixtures. |
| `flash_attn_edges` (074, 104) | Q8_0 all-masked decode, a short singleton mask that exceeds its sparse hint, the 16-query side of the prefill cutoff, and 17-query prefill with a V view starting one quantization block into K. Disabled-sink cases require exact zeros for fully masked query rows in per-row, heads-as-columns and Q8_0 prefill attention. |
| `sparse_attention` (099) | Q8 GLM-style sparse MLA singleton and indexed K/V alias at n=1 and 4; F16 indexer at n=16 and 17, and Q8 scatter at n=17. |
| `get_rows`, `cpy`, `set_rows`, `cont` | Canonical lookups, contiguous copies, KV quantized writes and contiguous materialization. A shared type does not imply the strided, aliased or grouped forms are selected. |
| `rms_norm`, `rope`, `mul_add`, `soft_max`, `glu`, `argsort_top_k`, `scale` | Canonical norms, interleaved RoPE, arithmetic, softmax, SwiGLU/GEGLU, selection and scaling. Other RoPE shapes and clamped/fused GLU get separate unit/graph coverage. |

### Graph reference variants

| Variant | Assertion and path |
|---|---|
| `ds41`, `ds41-stress` | F32 KV/base weights, top-3 router, D26 scale and 20 Sinkhorn iterations. Stress uses the compressor's 160000 RoPE base. Checks mHC, compressor, indexer, attention, router/experts and Engram. Stress ubatch 8 vs full also checks the gathered decode-sized path and history/state reuse. |
| `ds41-d26`, `ds41-d26-n13` | Q8 dense and MXFP4 experts, published formulas within quantization tolerance; default KV for full prompt, F32 KV for n=13 and the ubatch-4/full comparison. These bridge the PP and per-column weight paths without a Q8-KV decode-vs-PP numerics claim. |
| `glm`, `glm-lnvar`, `glm-latvar` | F32 KV/base weights, router scale/top-3, IndexShare, absorbed MLA and indexer LayerNorm/MLA latent epsilon stress. GLM ubatch 8 is compared with a full prompt. |
| `glm-q8`, `glm-q8-n13` | Q8 weights at full prompt/default KV and n=13/F32 KV. Checks each against formulas within quantization tolerance. The GLM deployment-style Q4_K model and native MTP draft block are outside this harness. |
| `--gate-controls` | The checker must reject planted formula mistakes spanning mHC, routing, Engram, compressor/RoPE, sparse attention and GLM normalization/indexer. |

## Ranked remaining gaps and additions

1. **Sparse Q8 flash attention with aliased K/V.** Plain FA, head-block math
   and NUMA placement comparisons can all pass with an incorrect column walk.
   The GLM-shaped case combines a sparse mask, DK/DV 576/512 and a V prefix
   sharing the strided K backing. Two additional cases compose the Q8
   heads-as-columns kernel with shuffled physical row IDs and shared K/V.
   The singleton has an empty slice and uses the sparse-column list; the
   four-query case uses different masks and reaches the last heads-as-columns
   width. All three compare against `use_ref`. The two target graph builders
   use sparse masks or explicit gathers upstream of FA; the indexed FA cases
   cover the related kernel path that accepts row IDs directly. The new
   shapes fit inside one KV chunk.
2. **Indexer at the verification/prefill boundary with ragged masks.** Existing
   unit cases isolate the singleton tile. Graph-ref checks prompt formulas
   and short ubatches, but its input does not force both sides of the 16/17
   dispatch boundary or a scattered Q8 mask with no common full row block.
   The new cases check both sides with F16 causal masks and the scattered Q8
   path at n=17. At n=17 the final prefill query tile has one row.
3. **Real long-context sparse masks and draft integration.** The fixtures cannot
   stand in for GLM top-2048 at 128–256K, DSV4.1 candidate blocks and YaRN,
   physical NUMA allocation, or a full DSpark/MTP acceptance
   distribution. Standalone `spec-lossless.sh` covers draft/token equivalence
   on tiny models. Task 084 owns the MTP indexer and task 091 owns GLM sparse
   prefill. Keep long-context shape and graph results distinct from unit-kernel
   coverage.
4. **GLM Q4_K with NUMA and drafting.** Q4_K R4 kernel cases and the mixed
   DeepSeek NUMA fixture cover the arithmetic and placement components; the
   gate has no same-arch GLM Q4_K NUMA model oracle. The native verification
   passed, while plain Q5_0/Q5_K projections in that fixture remain outside the
   routine SDE filters. Other native shape coverage includes wider expert
   routing maps, grouped mask selection and noncanonical copies.
