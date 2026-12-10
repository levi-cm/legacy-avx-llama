# ik_llama.cpp vs mainline llama.cpp: CPU paths, and how to make them work on Sandy Bridge (AVX1)

Scope: code-level analysis of the CPU inference paths in both projects. It covers why ik's fast paths need AVX2 and how each one can be ported or redesigned for the target: 4x E5-4650 Sandy Bridge-EP, with AVX (256-bit float only), 128-bit integer SSE4.2/SSSE3, no FMA, no F16C and no BMI.

Evidence tags:
- **[code]**: read in the source at the commit below.
- **[built]**: reproduced by a syntax-only compile on this box (`g++ -march=sandybridge -fsyntax-only`).
- **[mca]**: measured with `llvm-mca -mcpu=sandybridge`. The asm is in `tmp/mca/*.s`.
- **[uops]**: from the uops.info XML (`tmp/snb_uops.txt`, parsed by `tmp/scripts/snb_uops.py`).
- **[PR]**: from a PR description.
- **[inferred]**: reasoning or estimate.

## 0. Analyzed commits

| repo | commit | date | path |
|---|---|---|---|
| ikawrakow/ik_llama.cpp | `b8ca6dabb7fb68594868672a3cb6e9db96194961` | 2026-12-10 | `ref/ik_llama.cpp` |
| ggml-org/llama.cpp | `39e0748777b8a47d1cf513f5f094fe7fc27f62df` ("hexagon: vectorize scale loads", #34257) | 2026-12-10 | `ref/llama.cpp` |

Below, `ik:` means `ref/ik_llama.cpp/` and `ml:` means `ref/llama.cpp/`.

Key ik PRs (all verified via `gh pr list/view`):

| topic | PR |
|---|---|
| IQ4_K, the first `_K` SOTA quant | https://github.com/ikawrakow/ik_llama.cpp/pull/6 |
| IQ4_KS | https://github.com/ikawrakow/ik_llama.cpp/pull/83 |
| `_R4` row-interleaved quants (Zen4/AVX2) | https://github.com/ikawrakow/ik_llama.cpp/pull/139 , https://github.com/ikawrakow/ik_llama.cpp/pull/146 , https://github.com/ikawrakow/ik_llama.cpp/pull/149 , https://github.com/ikawrakow/ik_llama.cpp/pull/150 , https://github.com/ikawrakow/ik_llama.cpp/pull/153 to https://github.com/ikawrakow/ik_llama.cpp/pull/162 |
| Q8_K_R8, the int8 GEMM workhorse | https://github.com/ikawrakow/ik_llama.cpp/pull/141 |
| `-rtr` run-time repack | https://github.com/ikawrakow/ik_llama.cpp/pull/147 (disables mmap) |
| repack experts | https://github.com/ikawrakow/ik_llama.cpp/pull/210 |
| rename `_r4` to `_r8` | https://github.com/ikawrakow/ik_llama.cpp/pull/189 |
| MLA | https://github.com/ikawrakow/ik_llama.cpp/pull/188 , https://github.com/ikawrakow/ik_llama.cpp/pull/195 , https://github.com/ikawrakow/ik_llama.cpp/pull/205 |
| FlashMLA (CPU) | https://github.com/ikawrakow/ik_llama.cpp/pull/240 , https://github.com/ikawrakow/ik_llama.cpp/pull/253 |
| FlashMLA-3 (`mla=3`, CPU first) | https://github.com/ikawrakow/ik_llama.cpp/pull/273 |
| `mla=3` default | https://github.com/ikawrakow/ik_llama.cpp/pull/943 |
| Q8_KV | https://github.com/ikawrakow/ik_llama.cpp/pull/208 |
| SER, `-ser Kmin,t` | https://github.com/ikawrakow/ik_llama.cpp/pull/239 |
| fused MoE up/gate, `-fmoe` | https://github.com/ikawrakow/ik_llama.cpp/pull/229 (+3-4% PP, +1-2% TG on CPU per the PR) |
| fused FFN up+gate op | https://github.com/ikawrakow/ik_llama.cpp/pull/741 |
| FA + fmoe on by default | https://github.com/ikawrakow/ik_llama.cpp/pull/863 |
| fused matmuls sharing src1 | https://github.com/ikawrakow/ik_llama.cpp/pull/796 |
| `-muge` merge up/gate experts | https://github.com/ikawrakow/ik_llama.cpp/pull/1137 |
| KT trellis quants (IQ2/3/4_KT) | https://github.com/ikawrakow/ik_llama.cpp/pull/529 |
| IQ1_KT | https://github.com/ikawrakow/ik_llama.cpp/pull/616 |
| dequant-to-Q8_0_R8 GEMM for IQ3_XXS (~3x PP) | https://github.com/ikawrakow/ik_llama.cpp/pull/516 |
| CPU FA | https://github.com/ikawrakow/ik_llama.cpp/pull/797 |
| DeepSeek FA opts | https://github.com/ikawrakow/ik_llama.cpp/pull/929 |
| Hadamard K-cache | https://github.com/ikawrakow/ik_llama.cpp/pull/1033 |
| better barrier | https://github.com/ikawrakow/ik_llama.cpp/pull/1456 (OpenMP barrier cost >30% of PP time at ubatch 2048 on 64 cores) |
| fused indexer top-k (CPU) | https://github.com/ikawrakow/ik_llama.cpp/pull/2098 |
| repacked indexer cache | https://github.com/ikawrakow/ik_llama.cpp/pull/2285 |
| chunked experts (CPU) | https://github.com/ikawrakow/ik_llama.cpp/pull/2202 |
| MXFP4_R8 | https://github.com/ikawrakow/ik_llama.cpp/pull/2196 , https://github.com/ikawrakow/ik_llama.cpp/pull/2471 |

Mainline:
- MXFP4 AVX path: `ml:ggml/src/ggml-cpu/arch/x86/quants.c:1047`.
- tiled K-quant matmul: `ml:ggml/src/ggml-cpu/tiled/` (PR number not looked up).

---

## 1. Map of ik's CPU code

ik keeps the old monolithic `ik:ggml/src/ggml.c` (35k lines) with no ggml-cpu split. All the speed lives in `ik:ggml/src/iqk/`:

| file | lines | role |
|---|---|---|
| `iqk_config.h` | – | `IQK_IMPLEMENT` only if `__AVX2__ \|\| __ARM_FEATURE_DOTPROD` (:13-15). `HAVE_FANCY_SIMD` = AVX512F+VNNI+VL+BW+DQ (:46-48). `HAVE_VNNI256` (:52-63). |
| `iqk_common.h` | 1123 | Whole body under `IQK_IMPLEMENT` (:16). `DataInfo` (:93): output ptr/stride, y ptrs, `row_mapping` for MoE. `mul_mat_t` signature (:146). `IQK_MAX_NY 8` (:148). AVX2 helpers (:229+). |
| `iqk_mul_mat.cpp` | 3053 | Dispatch, tiling, MoE, fused up/gate, FA glue, delta-net. Non-IQK stubs at :3004-3053. |
| `iqk_gemm_kquants.cpp` | 5337 | Q2..Q6_K, `_R4`, Q8_K_R8/R16, Q8_KV(_R8), IQ4_XS_R8. |
| `iqk_gemm_iqk_quants.cpp` | 5692 | IQ2..IQ6_K, `_KS`, `_KSS`, `_R4`. |
| `iqk_gemm_legacy_quants.cpp` | 5985 | Q4_0..Q8_0, Q6_0, IQ4_NL, `_R8`, MXFP4. |
| `iqk_gemm_iquants.cpp` | 4403 | IQ2_XXS..IQ3_S (+`_R4`). |
| `iqk_gemm_1bit.cpp` | 3655 | IQ1_S/M (+`_R4`), Bitnet/TQ. |
| `iqk_gemm_ktquants.cpp` | 4492 | IQ1..IQ4_KT trellis. |
| `iqk_gemm_floats.cpp` | 1557 | f16/bf16/f32 (+bf16_r16). |
| `iqk_flash_attn.cpp`, `fa/iqk_fa_templates.h` | 945, 2362 | FA. `fa/iqk_fa_{64_64,96_96,128_128,192_128,192_192,256_256,320_256,512_512,576_512}.cpp`. 576_512 = DeepSeek MLA. |
| `iqk_cpu_ops.cpp` | 1419 | Fused ops: topk_moe, grouped topk, argsort, rms+rms+add, mul_multi_add, hadamard, ssm_conv, delta_net, indexer_topk. |
| `iqk_quantize.cpp` | 13030 | Quantize/dequant/repack (`iqk_repack_tensor` :9766), `vec_dot_*` wrappers. |

### 1.1 Dispatch: GEMV vs GEMM

The entry point is `ggml_compute_forward_mul_mat` (`ik:ggml/src/ggml.c:19380`):
1. It tries `iqk_mul_mat_4d` (:19425, which handles the GQA broadcast specially), then `iqk_mul_mat`.
2. Activations are quantized once to the kernel's `vec_dot_type` via `iqk_quantize_any` (:19456).
3. **Fused next-matmul loop** (:19526): consecutive MUL_MATs with the same src1 (e.g. Q, K and V, or up and gate) reuse one quantized activation buffer (PR #796).

Inside `iqk_mul_mat` (`ik:.../iqk_mul_mat.cpp:696-870`, `iqk_mul_mat_aec`):
- **`MulMat::prepare`** (:1135-1253) picks `funcs[ny-1]` for ny = 1..8 activation columns, plus `func16` for 16 columns. **GEMV and GEMM use the same kernels**: GEMV is just `nrc_y=1`.
- **`mul_mat_NxM`** (:63-244) walks x in strips of `k_x_step = 64` rows. For each strip it loops over y in chunks of up to 8 or 16 columns and splits remainders evenly. A decoded A block (quants plus scales in registers) is reused across all ny columns. **This is the core PP win** over mainline's per-(row, col) `vec_dot`.
- **Dequant-to-int8 path** (:262-410 `is_dequant_better`, :526-632 `iqk_convert_repack`):
  - Trigger: the batch is large enough (ny ≥ 16/32/64 depending on type).
  - A strip (32 rows) is converted on the fly into a thread_local, cache-aligned buffer as `Q8_K_R8`, `Q8_0_R8`, `Q8_1`, `Q8_K_R16`, `Q8_0_R16` or `Q8_K128_R16`.
  - One highly tuned int8 GEMM then runs.
  - This is why IQ3_XXS PP went ~3x faster (PR #516): exotic decode is paid once per row strip, not once per column.
- **Thread split:** `split_units_and_columns` (:639).
  - Nx/nth < 32 → tile conversion.
  - Ny ≤ 16 → row split.
  - Otherwise the dequant path, with a row split or Ny halving.

### 1.2 Repack layouts (`_R4`, `_R8`, `_R16`)

- **Layout:** N rows are interleaved at 4-byte (or 8-byte) granularity. One 256-bit load returns 8 rows × 4 k-values. Per-row block scales are stored contiguously, as `d[8]` per block.
- **Effect** (`mul_mat_q8_k_r8_q8_k`, `ik:ggml/src/iqk/iqk_gemm_kquants.cpp:1797-1858`):
  - Each int32 lane of the accumulator is one output row, so **no horizontal sums**.
  - Per-row scales are a single vector load.
  - The y values are broadcast with `shuffle_epi32` (4 bytes).
- **Inner op (AVX2):** `madd(ones, maddubs(sign(qx,qx), sign(bcast(y), qx)))`. The block result is `fmadd(cvtph_ps(d8)*dy, cvtepi32_ps(isum), acc)`.
- **Repack modes:**
  - Offline: `llama-quantize` produces `*_R4/_R8` types.
  - Online: `-rtr` (`ik:src/llama.cpp:5885-5900` → `iqk_repack_tensor`, `iqk_quantize.cpp:9766`).
    - Repacks in place using `hardware_concurrency()/2` **unpinned** std::threads.
    - Disables mmap (PR #147).
    - NUMA placement is therefore whatever the loader's first touch produced [code].

### 1.3 MoE

- **`iqk_mul_mat_moe`** (`iqk_mul_mat.cpp:978`): indirect rows are passed through `DataInfo::row_mapping` (`mmid_row_mapping {i1,i2}`, `ik:ggml/src/ggml.c:19731`), so no gather copy is needed.
- **`iqk_moe_fused_up_gate`** (:1054), `-fmoe`, now the default (#863):
  - Per 64-row tile: gate GEMM, then activation (silu/gelu/relu/swiglu_oai, clamp limit, biases) into tmp, then up GEMM, then multiply.
  - Both GEMMs go through the same dequant/convert logic.
  - The router search runs once, src1 is quantized once, and two barriers disappear (PR #229).
  - Called from `ggml.c:20207/20261/20342`.
- **`-muge`** (#1137): merges `ffn_up_exps` and `ffn_gate_exps` into one tensor, giving one GEMM with 2× the rows.
- **`-ser Kmin,t`** (#239): drops low-probability experts at runtime. Graph-level only, so ISA-independent.
- **Fused routing ops:** `iqk_topk_moe` (`ggml.c:29200`) and grouped top-k (#836).

### 1.4 Attention / MLA

- **`mla` modes** (#188, #195, #273):
  - `mla=1`: absorbed. Q is projected into the 512-d latent, and attention runs over the latent cache with 576 = 512 + 64 rope. Best TG.
  - `mla=2`: decompress K/V via `wkv_b`. Better PP.
  - `mla=3`: PP uses mla=2 math, TG uses mla=1. The default since #943.
- **FA:** `iqk_flash_attn_noalibi` (`iqk_mul_mat.cpp:1601+`, AVX2 K repack at :1645). Templated on head dims. The `576_512` instance is FlashMLA.
  - K/V types: f16, bf16, q8_0, q6_0, q4_0, iq4_nl and q8_KV. All enabled (#1549, #1641).
  - In TG, MLA attention is a **GEMM with heads as columns**: 64 heads × the latent rows of the KV cache. ik exploits this.
- **`-amb`:** caps the attention compute buffer.
- **Hadamard on K/V** (#1033, #1527): makes low-bit KV safe.
- **DSA indexer:** fused top-k (#2098) and a repacked quantized indexer cache (#2285).

### 1.5 Threads / NUMA

- **Same base as mainline:**
  - `ggml_barrier_impl`, an atomic counter spin with `_mm_pause` and `sched_yield` after 100k spins (`ik:ggml/src/ggml.c:5156-5189`).
  - With OpenMP, `#pragma omp barrier` is used only when `n_batch ≤ 32`, else the spin barrier (:5191-5200, PR #1456).
- **NUMA:** strategies distribute/isolate/numactl (`ggml.c:31060-31080`). mmap gets `MADV_RANDOM` and no prefetch under NUMA (`ik:src/llama-mmap.cpp:337`).
- **No weight replication. No node-aware expert placement.**

---

## 2. Where ik needs AVX2/FMA/F16C/AVX512, and what happens on AVX-only

### 2.1 Gate structure

| gate | where | consequence on SNB |
|---|---|---|
| `IQK_IMPLEMENT` = `__AVX2__ \|\| __ARM_FEATURE_DOTPROD` | `ik:ggml/src/iqk/iqk_config.h:13-15` | Every iqk GEMM/GEMV, FA, fused op and repack kernel is compiled out. |
| `__AVX2__ && __FMA__` | `iqk_mul_mat.cpp:1452` (gelu/silu vector) | Scalar fallback. |
| `HAVE_FANCY_SIMD` (AVX512 VNNI etc.) | `iqk_config.h:46` | Zen4/SPR fast paths. Irrelevant here. |
| `HAVE_VNNI256` | `iqk_config.h:52-63` | dpbusd variants. Irrelevant. |
| `_mm256_cvtph_ps` (F16C) | all `_R8` kernels (row scales are fp16) | Needs a scale-format change. |
| 256-bit integer ops | every kernel (`_mm256_maddubs_epi16`, `_mm256_sign_epi8`, `_mm256_shuffle_epi8`, `_mm256_madd_epi16`) | Must be split into 2×128-bit. SNB has no 256-bit integer ops. |
| `GGML_IQK_FLASH_ATTENTION` + `IQK_IMPLEMENT` | `fa/iqk_fa_templates.h:15`, `#ifdef __AVX2__` at :37/127/274/347/371/500/565 | FA is gone, and mainline FA is used instead (see 3.4). |

### 2.2 Does ik build with `-march=sandybridge`? No. [built]

Running `g++ -std=c++17 -march=sandybridge -fsyntax-only -DGGML_USE_IQK_MULMAT -DGGML_IQK_FLASH_ATTENTION` over `ggml/src/iqk/*.cpp` fails as follows.

| file:line | error | cause |
|---|---|---|
| `iqk_mul_mat.cpp:3018,3033` | `'iqk_exact_cols' does not name a type` | `#else // IQK_IMPLEMENT` stubs (:3004-3053) were not updated: missing include, stale signatures. `iqk_mul_mat(int,long,long,long,...)` has an extra arg, and `iqk_moe_fused_up_gate` lacks `up_b`/`gate_b`. |
| `iqk_mul_mat.cpp:3045` | `'barrier_t' has not been declared` | same |
| `iqk_cpu_ops.cpp:903+` | `'ggml_half' does not name a type`, `GGML_FP16_TO_FP32`/`GGML_BF16_TO_FP32`/`MIN` not declared | headers are included only under `IQK_IMPLEMENT` |
| `iqk_quantize.cpp:1158` | `hsum_i32_8` not declared | the x86 `#else` branch of `quantize_row_q8_1_x4_T` (:1030, :1097+) uses AVX2 helpers |
| `iqk_quantize.cpp:8486` | `'y' was not declared` | broken scalar "TODO" path |
| `iqk_flash_attn.cpp` | clean | everything is `#if`'d out |

Missing stubs: `iqk_flash_attn_noalibi`, `iqk_topk_moe`, `iqk_fa_work_buffer_size`, `iqk_dequant_type`.

**Even if patched to compile, it would abort at runtime:**
- The stubs `GGML_ABORT("Unsupported CPU")`.
- `ik:ggml/src/ggml.c:19499` calls `iqk_mul_mat_4d` **without** a `GGML_USE_IQK_MULMAT` guard.
- ik-only types have **no scalar `vec_dot`**: `vec_dot_q8_k_r8_q8_k` (`iqk_quantize.cpp:8305`) and `vec_dot_iq2_kt_q8_k` (:11389) do nothing outside iqk. `_R4/_R8/_KT/_KS` models cannot run. Only types that mainline also has would work, through ggml's generic paths.
- Building with `-DGGML_IQK_MUL_MAT=OFF` (`ik:ggml/CMakeLists.txt:118`) gives roughly mainline-2024 CPU code with none of ik's wins. This matches the reported "did not compile on target".

**Verdict:** ik's fast paths are not "AVX2-tuned code with a fallback". They are AVX2-or-nothing. The algorithms (sections 1.1 to 1.4) are portable; the kernels must be rewritten.

### 2.3 Why AVX2 specifically

1. **256-bit integer SIMD.** Each AVX2 `vpmaddubsw` does 32 MAC. SNB needs two 128-bit ops. However, SNB has the same p0 throughput per 128-bit op as Haswell's 256-bit one, so peak int MAC/cycle is **half** of Haswell [uops].
2. **FMA.** Every float accumulation is `fmadd`. On SNB it is `vmulps` (p0) + `vaddps` (p1). Port-balanced, but +1 uop, and the mul competes on p0 with `pmaddubsw`.
3. **F16C.** fp16 row scales and fp16/bf16 KV in FA. No hardware conversion on SNB.
4. **`_mm256_shuffle_epi8`/`permutevar8x32`/`broadcastsi128`** for in-lane LUT decode and layout tricks. SNB has only 128-bit `pshufb`. That is fine for 16-entry LUTs, but cross-lane needs `vinsertf128` (p5).
5. **Variable shifts (`sllv/srlv`)** in some KT/scale decoders. Absent on SNB.

---

## 3. Mainline ggml-cpu on AVX1 (what runs today on the target)

Mainline ships an explicit `sandybridge` backend variant: `ggml_add_cpu_backend_variant(sandybridge SSE42 AVX)`, `ml:ggml/src/CMakeLists.txt:498`.

### 3.1 Per-type coverage

| path | AVX1 support | file:line | notes / SNB inefficiency |
|---|---|---|---|
| `vec_dot` (GEMV, nrc=1) Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 | yes | `ml:.../arch/x86/quants.c` q4_0 :824-855, q5_0 :1311, q5_1 :1394, q8_0 :1472 | 2 blocks per iteration, `mul_add_epi8_sse` (sign trick), `quad_fp16_delta_float` (fp16 → table lookup), 256-bit mul+add. Decent. |
| MXFP4 / NVFP4 | yes | :1047, :1147 | `pshufb` LUT, e8m0 scale. Good; matches DS V4.1's native expert format. |
| Q2_K..Q6_K | yes | q2_K :1781, q3_K :2015, q4_K :2251, q5_K :2443, q6_K :2639 | Scale unpacking per 256-block is scalar-heavy. Uses `pmaddwd` with int16 sub-scales, which is the right idea. |
| IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M | yes | :2844, :3038, :3289, :3448, :3609, :3786, :3954 | Grid gathers with scalar index loads plus `_mm_set_epi64x`. Compute-bound (see 5.4). |
| IQ4_NL / IQ4_XS | yes | :4095, :4183-4229 | `pshufb` LUT plus `pmaddwd` with int16 scales. Good. |
| TQ1_0/TQ2_0/Q2_0 | AVX2 only | – | scalar |
| `repack.cpp` (Q4_0_8x8, Q4_K_8x8, IQ4_NL_8x8 GEMM/GEMV) | **AVX2-gated** | `ml:.../repack.cpp:4930` (`ggml_repack_get_optimal_repack_type`), gates :4980/5021/5087/5109, AVX512 :5048 | Not used on SNB. |
| llamafile sgemm F32 | yes | `ml:.../llamafile/sgemm.cpp:4381` (`tinyBLAS<8,__m256>`) | `madd` = `add(mul)` without FMA (:138). OK. |
| llamafile sgemm F16/BF16 | F16 needs F16C (:4524) | – | no |
| llamafile Q8_0/Q4_0/Q5_0/IQ4_NL | yes, `tinyBLAS_Q0_AVX` | :1896-2340, inner loop :2196-2225, dispatch :4606-4860 | 128-bit ints. A is **re-decoded per (i, j)**. Per-block `cvt` + mul + add. `unhalf` via table. `gemm4xN` path is AVX2+F16C only. |
| llamafile K-quants | x86: no (VXE only, :4769+) | – | – |
| **`tiled/`** K-quant + i-quant GEMM (new) | **yes, explicit AVX1 microkernel** | `ml:.../tiled/tiled.cpp:573` (`GGML_CPU_TILED_MM`, on by default; `_FORCE`), support gate incl. `__AVX__` :597, types :616; `tiled-kernel.cpp:404-504` (`tiled_run_microtile_avx`) | Types: Q2_K..Q6_K, IQ4_XS, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M. Tile = 256 rows × one 256-K block, 16×16 microtile, 512 KB workspace per thread. A is unpacked to u8 with int32 scales/mins; B is q8 + bsums. Inner op: `madd(scales16, maddubs(a, q))`. Mins via `mullo_epi32(bsums, mins)`. **SNB issues:** 1 row × 4 columns per step (only 4 accumulators), a horizontal sum per output, `pmaddwd` per `pmaddubsw`, and `tiled_repack_src0/src1` are AVX2-or-**scalar** (:638-714). **The best existing AVX1 PP path, and a good scaffold.** |

### 3.2 fp16 without F16C (major SNB trap)

- `GGML_CPU_FP16_TO_FP32` looks up `ggml_table_f32_f16[1<<16]` (256 KB, exceeding L1 and L2) (`ml:.../simd-mappings.h:159-175`).
- `GGML_F32Cx8_LOAD` does 8 scalar table lookups into a tmp array followed by a 256-bit load, causing a **store-forwarding stall** (:665-690). fp32→fp16 is software.
- ∴ **f16 KV cache, F16 weights and fp16 activations are slow on SNB.** Use bf16 (bf16→f32 is `punpcklwd` with zero, p15), f32, or Q8_0.
- The mainline bf16 dot (`ml:.../vec.cpp:139-200`) uses `pmovzxwd` + `pslld` (p0, competes with `vmulps`). `punpck{l,h}wd zero,x` is strictly better on SNB [uops].

### 3.3 Threading, NUMA, MoE, fusion (mainline)

- **Threadpool:**
  - Barrier: atomic `n_barrier`/`n_barrier_passed` spin with `cpu_relax` (`ml:.../ggml-cpu.c:585-616`).
  - Hybrid poll/wait; OpenMP optional.
  - mul_mat: chunk size 16 (64 in some cases), dynamic chunk stealing via atomic `current_chunk` (:1507-1560). **Under NUMA, chunking is disabled and the split is static per thread** (:1523, :1847; also FA `ops.cpp:9677`, repack `repack.cpp:4709`). That is deliberate: with a static split, the thread that first faulted a page during warm-up keeps using it, so mmap first touch gives node-local weights.
- **NUMA:**
  - `set_numa_thread_affinity`: distribute = `thread_n % n_nodes`; isolate = current node; numactl = given cpuset (:2335-2402).
  - mmap: no prefetch, `MADV_RANDOM` (`ml:src/llama-mmap.cpp:714,749`).
  - **No replication, and no expert-to-node placement.**
- **MoE** (`ml:.../ggml-cpu.c:1693-1890`):
  - mul_mat_id builds per-expert row-mapping groups and a per-expert atomic chunk counter.
  - src1 rows are gathered into a contiguous buffer per expert.
  - Each of up, gate and down is a separate op with its own barrier and its own src1 quantization.
- **Fusion:** only `RMS_NORM + MUL` (`ggml_cpu_try_fuse_ops`, :3224-3250).
  - No fused up/gate/act and no shared-src1 matmul fusion.
  - Q, K and V each re-quantize the same src1.

### 3.4 Attention (mainline CPU)

- `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (`ml:.../ops.cpp:8973`):
  - Per query row: `kq_vec_dot` per K row (:9122), so the K type's `vec_dot` handles q8_0 fine.
  - V accumulation is `ggml_vec_mad_f16_f32` (:9153, the fp16 table path on SNB) or `v_to_float` + `mad_f32` (:9155).
- The tiled FA (:9206) only handles f32/f16 KV with `neq1 ≥ Q_TILE` (:9697-9716), so it is not useful for MLA TG on SNB.
- **No MLA-specific "heads as GEMM columns" path. Every head re-reads the latent row.**

---

## 4. SNB execution model (what the kernels must respect) [uops]

Peak budgets per core: **fp32 = 8 MAC/cycle** (vmulps p0 + vaddps p1, both 256-bit). **int8 = 16 MAC per p0 uop** (`pmaddubsw` xmm).

| class | ops | ports / TP |
|---|---|---|
| **p0-only int multiply/shift (the bottleneck)** | `pmaddubsw`, `pmaddwd`, `pmulhrsw`/`pmullw`/`pmulld`, `psadbw`, **all vector shifts** | 1/cycle total, lat 5 (mul) |
| p15 shuffles/ALU | `pshufb`, `psignb`, `pabsb`, `paddb/w/d`, `pshufd`, `punpck*`, `pcmpeqb`, `pminub`, `pmovsx/zx` | 2/cycle (pmovsx/zx 1/cycle) |
| p015 logic | `pand/por/pxor` | 3/cycle |
| float | `vmulps` p0, `vaddps`/`vcvtdq2ps`/`vmaxps`/`vroundps` p1, `vinsertf128`/`vextractf128`/`vperm2f128`/`vshufps`/`vandps` ymm p5 | `vdivps`/`vsqrtps` ymm TP 20, lat 29; `vrcpps`/`vrsqrtps` ymm 3 uops, TP 2 |
| loads | 2 ports (p23) | 128-bit 2/cycle; 256-bit 1/cycle. `vbroadcastss ymm,m32` = 2 uops (p23 + p5); `vbroadcastss xmm,m32` = 1 load uop. |
| absent | `vcvtph2ps`, FMA, 256-bit int, `vpbroadcast*`, `vpermd`, variable shifts | – |

**The int16 headroom rule (the central SNB design constraint):**
- `pmaddubsw` saturates at int16. A pair of products is ≤ 2·|w|max·|y|max.
- With q8×q8 (127·127·2 = 32258) **every** `pmaddubsw` needs its own `pmaddwd`. Then the p0 cost is 2 uops per 16 MAC = **8 MAC/cycle, no better than fp32.**
- With 4-bit unsigned weights (≤15): 2·15·127 = 3810, so up to **8 `pmaddubsw` can be summed with `paddw` (p15)** before one `pmaddwd`, reaching ≈14 MAC/cycle.
- Alternatively, make the single `pmaddwd` apply int16 sub-block scales instead of ones (the k-quant trick), so the scale costs nothing.
- ik's PR #141 note confirms the hazard: an overflowing unsigned Q8_K_R8 was faster but wrong. The fix (sign trick) costs throughput.

**Roofline per core:**
- Each socket has 4× DDR3-1600 = 51.2 GB/s theoretical, ≈38-42 GB/s achievable. ∴ ≈5 GB/s per core at ~2.9 GHz all-core, i.e. **≈1.75 B/cycle/core** [inferred].
- TG budget in cycles/weight = (bpw/8)/1.75. Examples: 4.5 bpw → 0.32; 2.06 bpw → 0.147; 8.5 bpw → 0.61.

---

## 5. Kernel designs for SNB (AVX1 + SSSE3), with llvm-mca numbers

All asm is in `tmp/mca/` and was run with `llvm-mca -mcpu=sandybridge -iterations=200`.

### 5.0 Measured microkernels [mca]

| kernel (file) | work / iteration | cycles / iteration | throughput | p0 pressure | verdict |
|---|---|---|---|---|---|
| fp32 GEMM 16 rows × 4 cols, mul+add (`f32_gemm.s`) | 64 MAC | 8.1 | **7.9 MAC/cycle** | 8.0 | at peak; baseline for bf16/f32 |
| Q8×Q8 R4 GEMM column, sign trick + `pmaddwd` each (`q8r8_gemm_col.s`, = ik Q8_K_R8 ported 1:1) | 128 MAC | 18.1 | **7.1 MAC/cycle** | 18.0 | **no gain over fp32 on SNB** |
| 4-bit unsigned (pre-decoded) × Q8 R4 GEMM column, 4×`pmaddubsw` chain + `pmaddwd`(int16 sub-scales) (`q4r4_gemm_col_scaled.s`) | 128 MAC | 10.1 | **12.7 MAC/cycle** | 10.0 | **+60% vs fp32**; loads nearly saturated (p23 9/10) |
| Q4_0_R4 GEMV, nibble unpack + bsum trick + float scale (`q4r4_gemv.s`) | 128 w | 17.0 | **0.133 cycles/w** | 16.8 | 42% of the 4.5-bpw memory budget → memory-bound ✓ |
| IQ4_NL GEMV, `pshufb` LUT + sign trick (`iq4nl_gemv.s`) | 32 w | 6.8 | 0.21 cycles/w | 6.7 | 70% of budget ✓ |
| IQ4_NL GEMV, `pshufb` to an unsigned shifted LUT + bsum fix (`iq4nl_gemv_shift.s`) | 32 w | 5.1 | **0.16 cycles/w** | 5.0 | ✓ better: drops `pabsb`/`psignb` |
| IQ2_XXS GEMV, grid gather (`iq2xxs_gemv.s`) | 32 w | 10.5 | **0.33 cycles/w** | 8.2 | **2.2× over** the 2.06-bpw budget (0.147) → compute-bound |
| expf ×8, deg-5 Horner, 2^n via 2×128 `pslld`/`paddd` (`exp_poly.s`) | 8 elements | 16.2 | ≈2 cycles/element | 8.4 (p1 11) | fine for softmax |

### 5.1 GEMV (TG): memory-bound for ≥3.5-bpw LUT formats

Design: **R4 row-interleave, 128-bit integer, 256-bit float** (`q4r4_gemv.s`).

1. 4 rows are interleaved in 4-byte groups, so one xmm = 4 rows × 8 nibbles.
2. Load 16 B (p23). Unpack nibbles: `movdqa; psrlw 4` (p0) `; pand m4 ×2` (p015). One shift per 32 weights.
3. For LUT formats (IQ4_NL/IQ4_XS/IQ4_KS/IQ4_K/MXFP4): `pshufb lut, idx` (p15).
   - Store the LUT **pre-offset to unsigned**, e.g. `v+128` scaled to ≤127 or `v - min`.
   - The weight then becomes the unsigned operand of `pmaddubsw`. The y side is signed, and a per-block `-offset·Σy` correction uses the Q8_1/Q8_K `bsums` that activation quantization already produces.
   - This removes `pabsb`/`psignb` (2 p15 per 16 weights). Measured 0.21 → 0.16 cycles/w.
4. y must be **pre-broadcast** once per token into "4-byte group repeated" form, i.e. 4× the y bytes (for hidden 6144 that is 24 KB, which fits in L1/L2). `pmaddubsw` then takes y directly as a memory operand, with no `pshufd` per use. This is a load-port trade. It is fine in GEMV because the p23 ports have spare slots there.
5. Chain `paddw` across sub-blocks while within headroom. Use one `pmaddwd` with ones, or with the int16 sub-scales for k-quants. The result is int32 ×4 = 4 rows.
6. Per block: `cvtdq2ps`, then `vmulps` by `(dx[4 rows] fp32 vector) × (dy broadcast)`, then `vaddps` into the accumulator.
   - Row scales are repacked to **fp32 or bf16, not fp16**.
   - Use ≥2 independent accumulators to hide add latency 3 / mul latency 5.
7. When an expert's output matrix is small (GLM down_proj: 6144 rows), every thread owns whole R4 groups. The horizontal sum happens only once at the end and only for the R4 → 4-lane fold, which is negligible.

Cost: ≈0.13-0.16 cycles/w at 4-4.5 bpw, versus a budget of 0.30-0.32. Even 2 threads per core leave half the core idle, so use **1 thread per physical core** for TG and keep HT for PP or I/O [inferred].

### 5.2 GEMM (PP): dequant into an SNB-friendly intermediate, not Q8_K_R8

ik's universal intermediate (`Q8_K_R8`/`Q8_0_R8`, i.e. 8-bit weights) is the **wrong target on SNB**: 7.1 MAC/cycle versus fp32's 7.9 [mca]. Instead:
- **Intermediate "U4S" / "U6S"** [inferred design]:
  - Weights are stored as **unsigned ≤4-bit (or ≤6-bit) bytes**, one per byte (already unpacked so there is no shift in the hot loop), R4 or R8 interleaved.
  - Plus **int16 sub-block scales** (16 or 32 k) and fp32 super-block `d` plus `dmin`/offset per row.
  - **What maps exactly:**
    - Q4_K, IQ4_XS, IQ4_K(S) (LUT values → add offset), MXFP4 (values ±12, shift +12 → 0..24 = 5 bits) and Q4_0 all map **exactly**.
    - Q5_K and Q6_K go to U6S with headroom 2·63·127 = 16002, chain 2.
    - IQ2/IQ3 grids map exactly into U6S. |grid| ≤ 0x3e is ≤ 6 bits. Keep the sign as a byte mask and apply it to y with `psignb` (p15) per use, because offsetting signed ±62 to unsigned needs 7 bits and leaves no chain headroom.
  - Conversion is a tile-time cost, amortized over ny columns.
- **Microkernel:**
  - 4 rows × N columns, with 16 xmm registers.
  - One column needs 1 int32 accumulator xmm per sub-block pair. 4 rows × 4 columns = 4 accumulators, plus 4 for the pre-decoded weights, plus temps.
  - Or 8 rows (2 xmm) × 3 columns.
  - y is pre-broadcast to the 4-byte-group layout, as in GEMV (`q4r4_gemm_col_scaled.s`).
  - Measured: **12.7 MAC/cycle** (p0 10 per 128 MAC). Loads are near their limit, so keep weights in registers across 2 columns when possible.
- **MXFP4 bonus:** e8m0 scales are powers of two. Within a 256-k super-block whose exponent spread is ≤ ~6, they can be folded into the int16 `pmaddwd` sub-scales (2^(e-emin)) exactly. One float scale per super-block, the same cost as Q4_K [inferred; needs an exponent-spread histogram of the DS V4.1 experts].
- **Q8 / FP8 weights** (attention in DS V4.1 and GLM-5.3 is FP8): there is no int headroom.
  - Options: (a) fp32 GEMM after a bf16/fp32 expand (7.9 MAC/cycle); (b) requantize to Q6-class (U6S) if quality allows; (c) Q8×Q8 at 7.1.
  - **(a) ≈ (c), and (a) is simpler and exact for bf16.**
- **Throughput ceiling** (32 cores × 2.7 GHz):
  - U4S: 1.10 TMAC/s. fp32: 0.68 TMAC/s.
  - DS V4.1 prefill (8B active params): ≈137 tokens/s peak, realistically 50-80.
  - GLM-5.3 (40B active): ≈27 tokens/s peak, ≈11-16 realistic [inferred].
- **MoE PP batching:** at ubatch 512, GLM top-8 of 256 gives 16 tokens per expert on average, and DS top-6 of 384 gives 8. So ny is 8-16. Tile conversion is amortized over only 8-16 columns, so **conversion cost per weight must be ≤ ~1-2 cycles per 16 weights**. This argues for offline (load-time) conversion to U4S/U6S for experts rather than per-call conversion, the opposite of ik's on-the-fly choice for low ny [inferred].

### 5.3 Fused MoE up/gate + activation (port ik's design)

Port `iqk_moe_fused_up_gate` structurally (`ik:.../iqk_mul_mat.cpp:1054`):
1. For each (expert, 64-row tile): gate tile GEMM, then act into a thread-local tmp, then up tile GEMM, then multiply, then write.
2. Use `-muge`-style merged up+gate storage so one A stream feeds both (better prefetch, one row mapping).

SiLU without FMA:
- `x * 1/(1+exp(-x))`.
- exp as in 5.0, about 2 cycles per element.
- Reciprocal via `vrcpps` + one Newton step (`r*(2 - a*r)`: 2 mul + 1 sub). **Never `vdivps`** (TP 20).
- Total ≈3-3.5 cycles per element. For GLM that is 8 experts × 2048 intermediate = 16k elements per token per layer → ~50k cycles per layer per token over 32 threads. Negligible in TG.

Down projection: same kernel with a scale-and-accumulate epilogue (weighting by router probabilities, fused into the output store).

### 5.4 Quant formats: decode cost on SNB (TG, 1 thread per core)

Budget = (bpw/8)/1.75 cycles/w. Cost estimates are [mca] where measured, otherwise [inferred] from op counts.

| format | bpw | decode method on SNB | est. cycles/w | budget | TG status |
|---|---|---|---|---|---|
| BF16 | 16 | `punpck` zero → fp32 mul/add | ~0.15 | 1.14 | ✓ (good for attention/KV) |
| FP16 | 16 | 64K table, scalar | ~1-2 | 1.14 | ✗ avoid |
| FP8 E4M3 (native DS/GLM) | 8 | 256-entry scalar gather | ~1 | 0.57 | ✗ → requantize to Q8_0/bf16 at load |
| Q8_0 | 8.5 | sign trick, `pmaddwd` each | ~0.17 | 0.61 | ✓ |
| Q6_K | 6.56 | 4+2 bit combine, int16 scales | ~0.25 | 0.47 | ✓ |
| Q5_K / Q5_0 | 5.5 | +1 bit via `pcmpeqb`/`pand` | ~0.22 | 0.39 | ✓ |
| Q4_0/Q4_K/IQ4_NL/IQ4_XS/IQ4_KS/IQ4_K/MXFP4 | 4.25-4.5 | nibble + `pshufb` LUT, unsigned-offset trick | 0.13-0.16 [mca] | 0.30-0.32 | ✓✓ sweet spot |
| IQ3_K / IQ3_KS | 3.25-3.44 | 2-bit + 1-bit extra, `pshufb` 8-entry LUT | ~0.2 | 0.23-0.25 | ≈ balanced |
| Q3_K | 3.44 | 2+1 bit, 6-bit scales unpack | ~0.25 | 0.25 | ≈ balanced |
| IQ2_K / IQ2_KS | 2.19-2.38 | 2-bit index → 4-entry LUT (`pshufb`), per-block shift | ~0.15-0.18 | 0.16-0.17 | ≈ balanced, **best ≤2.5-bpw choice** |
| Q2_K | 2.63 | 2-bit + 4-bit scales/mins | ~0.2 | 0.19 | ≈ |
| IQ3_XXS / IQ3_S | 3.06-3.44 | grid gather (256/512 × 4 B) + sign table | ~0.3 | 0.22-0.25 | ✗ 1.3× |
| IQ2_XXS / IQ2_XS / IQ2_S | 2.06-2.56 | E8-lattice grid gather (8 B per 8 w) + `keven_signs` | 0.33 [mca] | 0.15-0.18 | ✗ ~2× |
| IQ1_S / IQ1_M | 1.56-1.75 | grid gather + delta | ~0.3 | 0.11-0.125 | ✗ ~2.5-3× |
| IQ1..IQ4_KT (trellis) | 1.75-4 | per value: 32-bit LCG multiply (`pmulld` p0, 4 lanes) + mask/xor + int→float | ≥1 | 0.12-0.29 | ✗✗ 4-8×, **drop** |

Implications:
- **Prefer `pshufb`-LUT families on SNB**: IQ4_*, MXFP4 and IQ2_K/IQ3_K (`_K`/`_KS`).
- Grid i-quants (IQ2_XXS..IQ3_S, IQ1_*) lose 1.3-3× TG versus their bandwidth. A "grid → U2/U3 bitplane + LUT" re-encoding is not lossless in general, so this is a quantizer choice, not a kernel fix.
- KT models published for ik (e.g. GLM routed IQ2_KT) are a poor fit for SNB.
- For DS V4.1, **native MXFP4 experts are the ideal SNB format**: exact, LUT-decodable, 4.25 bpw.

### 5.5 Attention / MLA / DSA

- **KV dtype:** bf16 or Q8_0, **never f16** (3.2). Q8_0 halves bytes; bf16 is exact and equally fast in compute on SNB (fp32 path 7.9 versus q8×q8 7.1 MAC/cycle).
- **MLA TG = GEMM with heads as columns** (ik's FlashMLA idea):
  - For GLM-5.3: 64 heads × (576 QK + 512 V) × top-2048 rows × 78 layers ≈ 11 GMAC/token. At fp32 peak across all cores that is ≈16 ms per token, roughly 10% of a ~150 ms token, so the kernel matters.
  - Use the 5.0 fp32 microkernel with a bf16→fp32 expand of each latent row **once per row, shared by all 64 heads** (the expand is amortized 64×).
  - Mainline's per-head `vec_dot` re-reads and re-converts each row 64× [inferred].
- **DSA indexer** (GLM: 32 heads × 128-d over the full context on 21 layers; DS V4.1: top-k 512):
  - At 128K context, GLM costs ≈11 GMAC/token, ≈16 ms. At 1M it is ~130 ms and **dominates**.
  - Indexer K is FP8-trained, so store it Q8 (ik #2285 repacks it). The int8 sign-trick kernel gives 7.1 MAC/cycle; storing 6-bit gives 12.7.
  - Fuse top-k (ik #2098).
- **Softmax:**
  - `vmaxps` reduction (p1), exp polynomial (≈2 cycles per element; [mca] `exp_poly.s`), sum.
  - The 2^n reconstruction needs integer add/shift on 2×128 halves (`vextractf128`/`vinsertf128`, p5) because there is no AVX2. Alternative: scale by `vcvtdq2ps` exponent tables.
  - Online-softmax rescale per tile: one `vmulps` per accumulator.
- **RMSNorm:**
  - Σx² via `vmulps`+`vaddps` (0.125 cycles per element), then `vrsqrtps` + Newton (`0.5·r·(3 - a·r²)`), then scale×weight (2 mul).
  - Memory-bound, about 0.3 cycles per element.
  - Fuse with the residual add and with the next op's activation quantization (ik `fused_rms_norm`, `rms_rms_add`).
- **RoPE:**
  - fp32, sin/cos cache precomputed per position: 4 mul + 2 add/sub per pair, about 0.4 cycles per element.
  - The interleaved (GLM "RoPE interleaved") layout needs `vshufps`/`vpermilps` (p5) for the pair swap. NeoX layout needs no shuffles.
  - Only the 64-d rope part in MLA, so negligible.
- **Activation quantization** (fp32 → q8 + bsums per token):
  - `vmaxps` abs-max, `vmulps`, `vcvtps2dq`, then `packssdw`/`packsswb` (p15) on 128-bit halves, plus the bsum (`pmaddubsw` with ones, or `psadbw` on the offset form).
  - About 1 cycle per element. That is ≪ the matmul cost and is **shared across Q/K/V and up/gate** if fused as in ik (`ggml.c:19526`).

### 5.6 Threading / barriers / NUMA on 4-socket SNB-EP [inferred]

- **Barriers:**
  - One token is ≈1000-1600 graph nodes (40-78 layers × ~20-40 ops). Each node ends in a barrier.
  - A flat atomic counter hammered by 32-64 threads across 4 sockets is QPI cache-line ping-pong, roughly 10-20 µs per barrier → **10-30 ms/token**, comparable to all of attention.
  - Fix: a **hierarchical barrier** (per-socket counter, then a 4-way root, sense-reversing, each counter on its own cache line), plus aggressive **op fusion** (5.3, 5.5) to cut barrier count by 3-5×.
  - ik #1456 shows barriers alone reached >30% of PP time on a 64-core single socket.
- **NUMA topology:** E5-4600 4-socket boards use 2 QPI links per socket, i.e. a ring. A diagonal access is 2 hops.
- **Weight placement:**
  - Mainline/ik: mmap + static per-thread split under `--numa distribute`. This works only if the warm-up touch pattern equals the run pattern.
  - For MoE, the routing changes which thread touches which expert, so pages end up wherever the first touch happened.
  - `-rtr` (ik) repacks with unpinned threads → random or node-0 placement.
- **Recommendation:**
  - (a) **Expert sharding by node**: each node owns 1/4 of the experts per layer; tokens are routed to the owning node's threads.
  - (b) **Replicate the small dense parts per node**: attention, shared expert, router, norms. DS V4.1 Q8 attention+shared is ≈5-6 GB per copy and GLM ≈13 GB, so ×4 is trivial in 1 TB.
  - (c) Pin threads per core.
  - (d) Reduce across nodes once per layer.
  - Fallback: `numactl --interleave=all`, which averages bandwidth at a QPI cost.

---

## 6. Port-difficulty ranking (ik feature → SNB)

| ik feature | where | port class | notes |
|---|---|---|---|
| Multi-column GEMM reusing decoded A (`mul_mat_NxM`, ny 1..8/16) | `iqk_mul_mat.cpp:63-244` | **port as-is** (pure C++ structure) | Kernels rewritten in 128-bit; 16 xmm limits ny to ~4 per row group. |
| Dispatch / `split_units_and_columns` / `DataInfo` / row_mapping MoE | `:639`, `:696-870`, `:978`, `iqk_common.h:93` | **port as-is** | Remove the `IQK_IMPLEMENT` gate. Fix the stubs (2.2). |
| Fused shared-src1 matmuls, `iqk_quantize_any` | `ggml.c:19456,19526` | **port as-is** | Needs an AVX1 `quantize_row_q8_*` (replace `hsum_i32_8`, `iqk_quantize.cpp:1097+`). |
| `-fmoe` fused up/gate+act, `-muge` | `iqk_mul_mat.cpp:1054` | **port as-is** (structure) | Activation without FMA (5.3). |
| `-ser`, `-ot`, `-amb`, `mla=3` graph logic, graph reuse | `common/common.cpp:2191-2585`, `src/` | **as-is** | ISA-independent. |
| Fused CPU ops (topk_moe, rms_rms_add, mul_multi_add, argsort, hadamard, indexer_topk) | `iqk_cpu_ops.cpp` | **port, mostly scalar-to-AVX1 rewrite** | Fix the header gate (`ggml_half`/`MIN`) first. Most are memory-bound. |
| `_R4` row-interleave layouts for 4-bit LUT types (Q4_0_R8, IQ4_XS_R8, IQ4_K_R4, IQ4_KS_R4, MXFP4_R8, IQ2_K_R4, IQ3_K_R4) | gemm files | **redesign kernels, keep layout** | R4 at 4-byte granularity is ideal for 128-bit. Replace fp16 row scales with fp32/bf16. Use the unsigned-offset LUT plus bsum trick. |
| Q4_K_R4..Q6_K_R4 | `iqk_gemm_kquants.cpp:1201-1638` | **redesign** | Int16 sub-scale `pmaddwd`, chained `paddw`. |
| Dequant-to-Q8_K_R8/Q8_0_R8 + int8 GEMM for PP | `:262-632`, `iqk_gemm_kquants.cpp:1797` | **redesign** | Swap the target for U4S/U6S (5.2). Q8×Q8 is ≤ fp32 on SNB. Prefer load-time conversion for experts. |
| FlashMLA / iqk FA (576/512 etc.) | `iqk_flash_attn.cpp`, `fa/` | **redesign** | Keep the tiling and online softmax. fp32 math with bf16/q8_0 KV and no fp16. Heads-as-columns GEMM. |
| Q8_KV, Q8_K_R16, Q8_0_R16, Q8_K128_R16, bf16_r16, all `_R16` | various | **drop** | Built for 512-bit / VNNI lanes. |
| HAVE_FANCY_SIMD / VNNI variants | all | **drop** | – |
| IQ*_KT trellis | `iqk_gemm_ktquants.cpp` | **drop** (or convert offline to IQ2_K/IQ3_K/IQ4_KS, lossy) | `pmulld`-bound: 4-8× over the TG budget. |
| Grid i-quants IQ1/IQ2/IQ3 (+`_R4`) | `iqk_gemm_iquants.cpp`, `iqk_gemm_1bit.cpp` | **port (mainline AVX1 vec_dot exists) but de-prioritize** | Compute-bound TG on SNB. For PP, convert to U4S/U6S (exact). |
| Hadamard KV | `iqk_cpu_ops.cpp` | **port** | FWHT in fp32 adds/subs (p1 + p5 shuffles). Cheap. |
| Barrier / threadpool | `ggml.c:5156` | **redesign** | Hierarchical, NUMA-aware (5.6). |

---

## 7. Bottom line for the fork

1. **Base on mainline's ggml-cpu, not ik:**
   - Mainline already runs on SNB (sandybridge variant, AVX1 `vec_dot` for nearly every type, AVX1 `tiled/` K/I-quant GEMM, `tinyBLAS_Q0_AVX`).
   - ik compiles only with AVX2 and aborts without it.
   - **Port ik's algorithms on top:** multi-column A reuse, R4 layouts, fused MoE up/gate, shared-src1 quantization, FlashMLA heads-as-columns, SER, fused routing and norm ops.
2. **The SNB int8 trick is headroom, not width.** Keep weights ≤4-6 bits unsigned in the hot loop and chain `paddw`. Apply scales via `pmaddwd` (12.7 MAC/cycle measured). Q8×Q8 (7.1) and fp32 (7.9) are the floor.
3. **Formats:**
   - Experts: MXFP4 (DS native), IQ4_XS/IQ4_KS, IQ2_K/IQ3_K.
   - Attention/dense: Q8_0 or bf16.
   - KV: bf16/Q8_0.
   - Avoid fp16, FP8-native, grid i-quants for TG, and KT entirely.
4. **TG is bandwidth plus NUMA plus barriers.** The kernels already reach ≤50% of the per-core memory budget for 4-bit formats. The remaining wins are node-local experts and replicated dense weights, a hierarchical barrier, and fewer graph nodes through fusion.
5. **Good agent-swarm targets** (automatic oracle = bit-exact versus scalar reference, plus llvm-mca/uiCA cycles under SDE `-snb`):
   - per-format GEMV kernels
   - U4S/U6S conversion
   - the 4×N PP microkernel register allocation
   - the exp/silu polynomial
   - the AVX1 activation quantizer
