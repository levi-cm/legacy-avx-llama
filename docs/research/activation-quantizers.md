# Activation (src1) quantizers on the AVX1 build — inventory and status

Task 019 (`docs/tasks/019-avx1-src1-quantizers.md`), from `docs/research/op-inventory.md` §5.
All line numbers are for the base commit of that task (`a357dd2`) unless marked *new*.

Every `MUL_MAT` / `MUL_MAT_ID` whose `src1` type is not the op's `vec_dot_type` packs the activation
into `params->wdata` **per node** with `type_traits_cpu[vec_dot_type].from_float`
(`ggml/src/ggml-cpu/ggml-cpu.c`), and the same `from_float` is used for the other "write f32 into a
quantized tensor" paths. At batch 1 that packer is on the token path ~1 000 times per token for
GLM-5.3 at Q4_K (op-inventory §5: ≈ 1 060 packs of 6 144 floats = 25 440 q8_K blocks/token) and
≈ 590 times for DSV4.1 (Q8_0 / MXFP4 weights, plus one BF16 router pack per layer).

## 1. The packers that exist (~:218-424 of `ggml-cpu.c`)

`vec_dot_type` is what decides which packer a matmul uses; `from_float` of the *weight* type is a
different (off-token-path) entry, listed in §3.

| weight type(s) | `vec_dot_type` | activation packer = `from_float(vec_dot_type)` | implementation on the AVX1 build |
|---|---|---|---|
| F32 | F32 | `ggml_cpu_fp32_to_fp32` (`ggml-cpu.c:220`, impl `:3633`) | `memcpy` — nothing to vectorize |
| F16 | F32 | `ggml_cpu_fp32_to_fp32` | as above (F16 weights are out of profile, D3 floor Q4) |
| Q8_0, MXFP4, NVFP4, IQ4_NL | Q8_0 | `quantize_row_q8_0` (`ggml-cpu.c:276`, x86 impl `arch/x86/quants.c:302`) | **AVX1 present** (`:313`, `#if __AVX2__‖__AVX__`; the `#else` at `:357-393` is the SSE2 pack path; scalar ref only when AVX is off) |
| Q4_1, Q5_1 | Q8_1 | `quantize_row_q8_1` (`ggml-cpu.c:286`, x86 impl `arch/x86/quants.c:400`) | **AVX1 present** (same structure, `:412-497`) |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_S, IQ1_M, IQ4_XS, TQ1_0, TQ2_0 | Q8_K | `quantize_row_q8_K` (`ggml-cpu.c:402`, x86 impl `arch/x86/quants.c:504-*new*`) | **was `quantize_row_q8_K_ref`, fully scalar** (`arch/x86/quants.c:505-507` at the base commit) → **AVX1 since this PR**, bit-exact, `_ref` untouched |
| BF16 | BF16 | `ggml_cpu_fp32_to_bf16` (`ggml-cpu.c:405`, impl `:3730`) | **scalar at the base commit** (byte loop, no `#if`); task 014 vectorized it for AVX1 (`ggml-cpu.c:3730-3755` on `main`) — not duplicated here |
| F8_E4M3 | F32 | `ggml_cpu_fp32_to_fp32` | `memcpy` |

Notes:

* MXFP4/NVFP4/F8_E4M3/MXFP8 `from_float` entries are **weight** quantizers (used by
  `ggml_quantize_*` and by `CPY` into a quantized tensor), not activation packers: their
  `vec_dot_type` is Q8_0/F32. They are scalar refs (`ggml/src/ggml-cpu/quants.c:58/62`,
  `ggml-quants.c:347/381`) and off the token path.
* The BF16 router/GEMV of DSV4.1 packs 5 120 floats once per layer (~61/token); Q8_K is two orders
  of magnitude more work per token, which is why q8_K is the one this task implements.

## 2. Where the packers are called (the per-token path)

| call site | what it packs | notes |
|---|---|---|
| `ggml-cpu.c:1366` `from_float` decl, calls at `:1436`, `:1460` | `MUL_MAT` src1 → `vec_dot_type` | main per-token pack; `:1460` is the `src1`-row variant, the BF16 variant is `ggml_cpu_bf16_to_vec_dot_type` (`:1291`) which widens BF16→F32 and then calls the same `from_float` |
| `ggml-cpu.c:1711` decl, calls at `:1766`, `:1784` | `MUL_MAT_ID` (MoE) src1 | same `from_float`, per expert-expanded row |
| `ggml-cpu/tiled/tiled.cpp:875-1006` | — | consumes the q8_K rows produced above (`tiled_unpack_src1_q8_K`, `:540`); no separate packer |
| `ggml-cpu/ops.cpp:5662-5704` | `SET_ROWS` with quantized `dst` | **KV cache write**. With the D8 q8_0 KV default (§PR #5) this is `quantize_row_q8_0` → AVX1 |
| `ggml-cpu/ops.cpp:9053` | flash-attn K cache → `vec_dot_type` | q8_0 KV → `quantize_row_q8_0` → AVX1 |
| `ggml-cpu/ops.cpp:294-296` | `CPY`/`DUP` f32→quantized | KV cache copies, `ggml_cast`; q8_0 target |
| `ggml-cpu/ops.cpp:607`, `:958` | `ADD`/`ADD1` with quantized `dst` | weight-time / not in the TG graph |
| `ggml-cpu/repack.cpp:4688`, `:4794` | repacked-weight GEMV/GEMM src1 | not enrolled on AVX1: every x86 repack kernel is selected only under `ggml_cpu_has_avx2()` (`repack.cpp:5018-5075`), so `GGML_CPU_REPACK=ON` changes nothing on this build |
| `ggml-cpu/amx/mmq.cpp:475` | AMX only | not on this build |

## 3. Weight-side `from_float` entries (not activation packing)

`F16` (`ggml-cpu.c:226`, F16C-gated → scalar on SNB, forbidden ISA anyway), `Q1_0`, `Q2_0`, `Q4_0`,
`Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `MXFP4`, `NVFP4`, `F8_E4M3`, `Q2_K`..`Q6_K`, `IQ4_NL`,
`IQ4_XS`, `TQ1_0`, `TQ2_0` (`ggml-cpu.c:226-423`). They run for `llama-quantize`, K-quant model
loading and `CPY` into a quantized tensor, i.e. once per weight, not per token. Most have AVX2-gated
vector paths (`arch/x86/quants.c`); on AVX1 they fall back to scalar/`_ref`. Out of scope here.

## 4. Bit-exactness semantics (what a vector port must reproduce)

`quantize_row_q8_K_ref` (`ggml-quants.c:2784`):

1. `amax`/`max`: strict `ax > amax` scan, so `max` is the signed value of the **first** element
   attaining the abs-max. Only its sign survives: `iscale = -127.f/max`, `d = 1/iscale`.
2. rounding: `nearest_int()` (`ggml-quants.c:630`) = add 2^23·1.5 and read the low mantissa bits =
   **round-half-to-even**, identical to `cvtps2dq` under the default MXCSR (nothing in this repo
   touches MXCSR, verified: no `_MM_SET_ROUNDING_MODE`/`fesetround` in `ggml/` or `src/`).
3. `y[i].qs[j] = MIN(127, v)`; for finite input `|iscale·x| <= 127` so the clamp never triggers and
   the saturating `packss*` in the SIMD path cannot either.
4. `bsums[j]` = plain integer sum of the 16 `int8` of group `j` (exact, order-independent).
5. an all-zero block writes `d = 0` + zeroed `qs` and **leaves `bsums` untouched**.
6. `±Inf`/`NaN` data is outside the contract for any SIMD port: `nearest_int()` decodes the mantissa
   bits of the (rounded) NaN where `cvtps2dq` saturates to `INT_MIN`. The AVX1 path detects that
   saturation (`-128` is unreachable for finite data) and hands such a block to `_ref`, so the
   result stays bit-identical there too. The AVX1 `q8_0`/`q8_1` packers in the same file do not have
   that guard (pre-existing, upstream).

Two pre-existing divergences worth knowing (not touched here, they are identical on every x86 build
so they cannot change KLD against `main`):

* `quantize_row_q8_0`/`q8_1` AVX paths round with `_mm256_round_ps(_MM_ROUND_NEAREST)` (RNE) while
  their `_ref` uses `roundf` (half away from zero) — they differ on exact `.5` products.
* `q8_K`'s `_ref` is the only reference used by the build before this PR, so their KLD baseline is
  the scalar packer: any change here must be bit-exact or model answers move.

## 5. What this PR changes

* `arch/x86/quants.c`: AVX1 `quantize_row_q8_K` (256-bit float for the abs-max/scale/multiply,
  128-bit integer for packing and bsums), `_ref` untouched, `#else` keeps the reference for non-AVX
  builds.
  * pass 1: `vmaxps`/`vminps` over 4 independent accumulator pairs (32 floats/iteration) gives both
    `amax` and the sign of the arg-max; if `+amax` and `-amax` both occur, an exact
    `vpcmpeqps`+`vmovmskps` scan finds the first occurrence, which is the reference's rule.
  * pass 2: `vmulps` + `vcvtps2dq` (RNE) + `vpackssdw`/`vpacksswb` (128-bit) → 16 bytes per group,
    `vpmaddubsw`+`vpmaddwd` for the exact 16-wide bsum, one 16-byte `qs` store and one 16-bit bsum
    store per group.
* `ggml.c`: `GGML_TYPE_Q8_K` gets `.from_float_ref = quantize_row_q8_K_ref` (it was NULL), so the
  public API and `test-quantize-fns` can compare the fast path against the reference.
* `tests/test-quantize-q8k-snb.cpp`: byte-exact comparison against `from_float_ref` on degenerate,
  spike, ±amax-tie, exact-`.5`-tie, denormal, `FLT_MAX`, non-finite and random rows (451 checks,
  including a 400-case fuzz), plus a structural check of the reference output (qs range, bsums,
  untouched bsums of zero blocks) and an explicit round-half-to-even direction check.

## 6. Numbers (SNB model, `docs/toolchain/REPORT.md` caveats apply)

Cycles per 256-float q8_K block, gcc 14.2.1 `-O2 -march=sandybridge -fno-tree-vectorize
-mno-avx256-split-unaligned-load/-store`, loop bodies analysed with llvm-mca 21.1.8
`-mcpu=sandybridge` and uiCA (XED 13, `-arch SNB`); details and the per-loop tables are in the PR.

| phase | iterations/block | llvm-mca cyc/iter | uiCA cyc/iter | llvm-mca cyc/block | uiCA cyc/block |
|---|---|---|---|---|---|
| ref abs-max scan | 256 (1 float) | 4.05 | 4.00 | 1 037 | 1 024 |
| ref scale+round+store | 256 (1 float) | 4.15 | 4.73 | 1 062 | 1 211 |
| ref bsums | 16 (16 bytes) | 1.37 | 1.47 | 22 | 24 |
| **ref total** | | | | **2 121** | **2 259** |
| new pass 1 (max/min) | 8 (32 floats) | 8.06 | 8.00 | 64 | 64 |
| new pass 2 (scale/pack/bsum) | 16 (16 floats) | 8.90 | 10.90 | 142 | 174 |
| **new total** | | | | **206** | **238** |

⇒ **≈ 9.5–10.3× fewer cycles per block**, i.e. the GLM-5.3 Q4_K pack cost drops from ≈ 0.5–1 % of
token time (op-inventory §5) to ≈ 0.05–0.1 %. Port pressure per block (llvm-mca): old ≈ 1 025 uops
on each of p0/p1/p5 and latency-bound at ~4 cycles/element; new p0 136 / p1 192 / p5 144, so the new
code is p1-bound (`vcvtps2dq` 32 + `vmaxps`/`vminps` 64 + packs). Remaining headroom is in pass 2's
bsum reduction (`vpextrw` to memory is 3 uops and the `j/16` index costs 3 scalar uops per group) —
see Follow-ups.

## Follow-ups

1. `tiled.cpp` already reads q8_K; nothing to do, but the tiled GEMM is the only AVX1 path that
   consumes q8_K efficiently — the K-quant `vec_dot`s themselves (`ggml_vec_dot_q4_K_q8_K` etc.) are
   `#if defined __AVX2__` only on this build and fall back to `_generic`, so packing is no longer the
   K-quant bottleneck (§5 of the op inventory's 0.5–1 % estimate assumed the scalar pack dominated).
2. Further pass-2 headroom (~25 % of the remaining cycles): batch 4 groups' bsums with `vphaddd`
   + one 8-byte store, and keep the bsums index in a pointer instead of `j/16`.
3. `quantize_row_q8_0`/`q8_1` AVX paths round ties differently from their `_ref` (see §4); if the
   project ever wants `test-backend-ops` `use_ref` to compare packers, they need RNE-exact refs.
4. `M0`'s `ggml-cpu.dll` already contains a handful of AVX2 256-bit instructions (`vpcmpeqb ymm` ×2,
   `vpmaskmovd ymm`, `vpand ymm`, `vpmovmskb ymm` ×2 — identical counts before and after this PR);
   they would `#UD` on SNB if ever executed. Needs its own investigation.
5. `docs/toolchain/snb_scan.py` flags `andnps` (SSE1, legal) because of the `andn` BMI1 prefix, and
   flags VEX.128 `vpmulld`/`vpcmpeqb` (AVX1-legal) — the denylist could check operand width. Today
   `main`'s `ggml-cpu.dll` reports 97 hits and this branch 98: the single extra one is the AVX1
   `vpcmpeqb xmm` of the q8_K saturation guard, which SDE `-snb` executes without faulting.
