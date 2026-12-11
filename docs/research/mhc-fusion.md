# DSV4.1 mHC mixes fusion (task 059)

## Operator and numerics

`DSV4_HC_MIX` replaces the RMS norm, plain F32 `hc_fn` matmul, pre/post
affine + sigmoid + scale and `DSV4_HC_COMB` with a single computed graph
node. The packed F32 `[24, n_tokens]` output has 4 pre weights, 4 post
weights and 16 comb weights per token. The existing HC_PRE and HC_POST
consume views with the correct token stride; HC_PRE is kept separate since
it produces a wide embedding and would require another parallel phase.

- The normalization uses the same sum-of-squares and scale as RMS_NORM;
  the normalized inputs are rounded to F32 before the dot, not scaled
  afterwards. The non-AVX/reference path uses scalar accumulation.
- For a small batch, first normalize once per token, then distribute 48
  independent dot jobs per token (two groups of AVX accumulators per row,
  not a contiguous split-K). Each group owns two of the four accumulators
  of `ggml_vec_dot_f32`. The same final reduction and scalar tail preserve
  the dot order as thread count/batch size changes. There are two internal
  barriers for this path. Weight reads use the existing NUMA replica hook.
- For a prompt batch with at least as many tokens as threads, each thread
  owns independent tokens, using the same dot and private normalization
  scratch. There are no internal barriers. The unfused large-batch matmul
  can select a different GEMM reduction order; no PP throughput claim is
  made without a target kernel budget/measurement.
- Affine rounding, scalar IEEE sigmoid, epsilon addition, post scaling,
  and the exact existing HC_COMB softmax/Sinkhorn order are retained.
  `use_ref` uses the scalar RMS and dot stages and scalar Sinkhorn.
- `LLAMA_DSV4_HC_MIX=0` disables just the new fusion. The probe also permits
  fallback. Only a plain F32 matmul is replaced; non-F32 weights, adapters,
  transformed inputs and extra matmul scales retain the existing graph.
  In particular, the shared `tiny-deepseek41-f32-q8_0.gguf` quantizes
  `hc_fn` to Q8_0. That model must remain on the fallback, not be silently
  changed/dequantized at inference. An F32-`hc_fn` Q8_0 variant is needed to
  exercise the new path with quantized surrounding weights.

## Node/barrier budget

The original mixes chain has 11 computed nodes per mHC block:
RMS_NORM, MUL_MAT, four pre ops, four post ops and HC_COMB. The two mHC
blocks per layer become one node each. HC_PRE and HC_POST are unchanged.
Views do not count as computed nodes. The new op does not pack src1 (F32).

At 40 layers and 32 threads (the real target; extrapolated, not measured):

| | Before | Fused | Delta |
|---|---:|---:|---:|
| computed mixes nodes per block | 11 | 1 | -10 |
| TG barriers per block including internal sync | 11 | 3 | -8 |
| PP barriers per block (ubatch 512) | 11 | 1 | -10 |
| computed graph nodes per TG token (inventory estimate) | 3415 | 2615 | -800 |
| total TG barriers (inventory + internal sync) | 4004 | 3364 | -640 |

At PP ubatch 512 the node reduction is 800 per graph (~1.56 per prompt
token), not 800 per prompt token. The two internal barriers at TG are
explicitly counted, not hidden by the graph node reduction. The initial
baseline dump from shared build `ca05ff7` on the Q8_0 tiny GGUF has 8
HC_COMB nodes (4 layers, 2 blocks/layer), 379 computed nodes on the decode
graph and 383 on the 4-token prompt graph; those weights are quantized,
so these figures are only a baseline sanity check, not a measured fused
comparison.

Cost model, using the inventory counts rather than dividing all barriers
by an arbitrary fusion factor. D26, 128K context, row-sharded experts,
32 threads, hierarchy, default scale budget:

```sh
python tools/costmodel.py --model dsv41 --profile d26 --ctx 131072 --threads 32 --barrier hier --routing rows --expert-replicas 1 --sync-counts 3415,588
python tools/costmodel.py --model dsv41 --profile d26 --ctx 131072 --threads 32 --barrier hier --routing rows --expert-replicas 1 --sync-counts 2775,588
```

The second count is 2615 graph-node barriers + 160 internal mix barriers;
pack and split-end budgets are unchanged. Both model commands exited 0.
Hierarchical barrier time: 5.00 -> 4.21 ms/token, a 0.80 ms/token saving.
The row-sharded configuration models 113.2 -> 112.4 ms/token,
8.84 -> 8.90 t/s (+0.7%, rounded). This only models the sync change: it
does not credit activation traffic savings, quantify PP GEMM differences,
or model load imbalance within an op. No PCAlina timing is used as a
target speed claim.

## Tiny-model oracle and graph measurement

PCAlina MSVC `/arch:AVX` build; all runs use the run-slot wrapper,
maximum two threads. The F32 Engram loader fix `b1481db` is included
as a prerequisite cherry-pick, so the F32 fixture loads. `B` below is
`.dev/build-snb/bin`, `M` is the shared `.dev/models/tiny` directory.

```sh
for on in 0 1; do
  LLAMA_DSV4_HC_MIX=$on LLAMA_OP_DUMP=tmp/059-tg-$on \
    bash scripts/oracle-run.sh --timeout 300 -- "$B/llama-cli.exe" \
    -m "$M/tiny-deepseek41-f32.gguf" -p Hello -n 2 -t 2 --threads-batch 2 --no-warmup --temp 0
  LLAMA_DSV4_HC_MIX=$on LLAMA_OP_DUMP=tmp/059-pp-$on \
    bash scripts/oracle-run.sh --timeout 300 -- "$B/llama-perplexity.exe" \
    -m "$M/tiny-deepseek41-f32.gguf" -f scripts/tiny-models/kld-text.txt \
    -c 512 -b 512 -ub 512 --chunks 1 -t 2 --threads-batch 2
done
```

All four commands exited 0. The two greedy generations both produced
`gover author`. The representative inference graph counts (not reserve or
warm-up graphs):

| graph | Fused off n_compute | Fused on n_compute | HC_COMB off / HC_MIX on | Net mHC barriers removed |
|---|---:|---:|---:|---:|
| TG, one token (`059-tg-*.004.txt`) | 379 | 299 | 8 / 8 | 64 |
| PP, four tokens (`059-tg-*.003.txt`) | 383 | 303 | 8 / 8 | 80 |
| PP, 512 tokens (`059-pp-*.001.txt`) | 371 | 291 | 8 / 8 | 80 |

For the 32-thread target the TG graph delta is 80 external graph-node
barriers minus 16 internal barriers = 64 on this four-layer fixture.
The PP ubatch 512 has all token-local mixes and removes 80 barriers per
graph. The four-token PP graph measurement ran with two threads; at 32
threads the small-batch path would have 16 internal barriers instead.
These are *deltas* from the mHC chain only (other pack barriers, split
ends and compute-time fusions are not counted by `LLAMA_OP_DUMP`).

The shared Q8_0 fixture has Q8_0 `hc_fn` weights. To validate actual
fusion with Q8_0 surrounding weights, generate a tiny variant in the
worktree, not in the shared model directory:

```sh
bash scripts/oracle-run.sh --timeout 300 -- "$B/llama-quantize.exe" \
    --tensor-type 'hc_(attn|ffn)_fn=f32' "$M/tiny-deepseek41-f32.gguf" \
    tmp/tiny-deepseek41-f32-q8_0-hc-f32.gguf Q8_0 1
```

Exit 0; quantizer reports all eight fn tensors F32 and size 11.02 MiB.
The two KLD runner directories contain shell wrappers around the *same*
`llama-perplexity.exe`, setting `LLAMA_DSV4_HC_MIX=0` and `=1` respectively.
No other flags differ between ref/test. Commands for each model `F`:

```sh
bash scripts/oracle-run.sh --timeout 1000 -- bash scripts/kld.sh \
    --ref-bin tmp/059-kld-off --test-bin tmp/059-kld-on --model "$F" --mode bitexact --threads 2
# for the two actual fused models (bitexact PPL check failed):
bash scripts/oracle-run.sh --timeout 2700 -- bash scripts/kld-truth.sh \
    --ref-bin tmp/059-kld-off --test-bin tmp/059-kld-on --quantize-bin "$B" \
    --model "$F" --embd-type "$EMBD" --threads 2
```

`EMBD=f32` for the F32 fixture, `q8_0` for the mixed Q8_0 fixture. Bitexact
uses ctx 128 x 4 chunks; truth uses ctx 128 x 16 chunks, F32 KV and
dequantized weights for the truth run; the ref/test use the ordinary Q8_0
KV path. Results:

| fixture | B/E mean KL (off vs on) | B/E max KL | B/E top-1 | B/E gate | ref → truth mean KL | fused → truth mean KL | truth gate |
|---|---:|---:|---:|---|---:|---:|---|
| F32 | -0.000001 | 0.000041 | 100% | FAIL (PPL) | 0.126606 | 0.126609 | PASS (1.000x) |
| shared Q8_0 (fallback) | -0.000001 | 0.000035 | 100% | PASS | n/a | n/a | n/a |
| Q8_0, F32 fn | 0.042830 | 3.83608 | 96.429% | FAIL | 0.197796 | 0.199786 | PASS (1.010x) |

F32's bitexact KL is at the log-probability storage floor, but its PPL
6432103.9764 vs 6432184.353496 does not meet the exact PPL gate. Large
batch GEMM reduction differs, so the truth test is the appropriate proof
on random weights (see task 050); Q8_0 activation/cache rounding and MoE
routing amplify the differences. Truth top-1 agreement was 92.163% for
both F32 runs, and 87.996% vs 88.194% for the mixed Q8_0 runs. No additional
lossy approximation is introduced by the new op.

The independent pre-fusion graph checks in `test-snb-tiny-ops` passed under
SDE `-snb` (exit 0): width/tokens/threads 33/1/1, 33/1/2, 128/2/2,
128/7/1, 128/64/2 and 5120/1/2. For batches ≤16 these check bit identity;
for the 64-token GEMM they allow a small absolute error (2e-5).

```sh
TEST_ARG_HARDWARE_CONCURRENCY=2 TEST_ARG_PARALLEL_WORKERS=1 \
  bash scripts/oracle-run.sh --sde --timeout 600 -- "$B/test-backend-ops.exe" -b CPU -o DSV4_HC_MIX
bash scripts/oracle-run.sh --sde --timeout 600 -- "$B/test-snb-tiny-ops.exe"
LLAMA_DSV4_HC_MIX=1 LLAMA_OP_DUMP=tmp/059-mixed-sde \
  bash scripts/oracle-run.sh --sde --timeout 300 -- "$B/llama-cli.exe" \
  -m tmp/tiny-deepseek41-f32-q8_0-hc-f32.gguf -p Hello -n 2 -t 2 --threads-batch 2 --no-warmup --temp 0
```

All three commands exited 0. TBO: 9/9 CPU tests passed (33/128 widths
at tokens 1, 2, 7, 64 and 5120 at token 1), vs the scalar `use_ref`
path. The mixed Q8_0 SDE run produced `gover author`; its decode dump
has eight actual HC_MIX nodes and 299 computed nodes, confirming that
the quantized surroundings don't mask the new op.
