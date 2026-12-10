# fp16 audit — fp16↔fp32 conversion in `ggml/src/ggml-cpu/` on the Sandy Bridge build

Task `docs/tasks/004-fp16-free-audit.md` (PLAN §2.4, "fp16 eliminated from hot paths").
Build audited: MSVC Release, `GGML_AVX=ON GGML_SSE42=ON GGML_AVX2/FMA/F16C/BMI2/AVX512=OFF`,
i.e. the SNB target shape (AVX1 float 256-bit, integer SIMD 128-bit, **no F16C**).
Line numbers are from base commit `c399d10`.

Tags: **[verified]** = read in the code, **[uops]** = from an instruction/port table
(`docs/toolchain/snb-instructions.csv`) or a scheduler model (llvm-mca 21.1.8 `-mcpu=sandybridge`,
uiCA on SNB), **[inferred]** = my own arithmetic from model shapes in `docs/research/models.md`
and the roofline in `docs/PLAN.md` §1.

---

## 1. Summary

1. On this build **every** fp16→fp32 conversion is software: `vcvtph2ps`/`vcvtps2ph` do not exist
   on SNB, so mainline falls back to `ggml_table_f32_f16[1<<16]` (one 256 KB L2-resident LUT) for
   scalars and vectors, and to `ggml_compute_fp32_to_fp16` (~20 integer instructions, no F16C
   alternative) for fp32→fp16. There is no third path. [verified]
2. The 256 KB table is **exactly one SNB core's L2** (2 MB shared L3 slice per core on SNB-EP,
   32 KB L1d). Keeping it resident evicts the weights a TG kernel is streaming, and a random
   fp16 key has almost no chance of still being in L1. This, not the uop count, is the real cost
   of the table. [inferred, from SNB cache sizes]
3. **The dominant fp16 item for DSV4.1-Flash and GLM-5.3 is not a vector conversion at all**: it is
   the *per-block scale* lookup inside the quantized `vec_dot` kernels
   (`GGML_CPU_FP16_TO_FP32(x[ib].d)`, `…(y[ib].d)`, `GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e)`), one or
   two 256 KB-table loads per 32 weights, i.e. ~0.5–1.1 G lookups per token on DSV4.1
   (≈13–18 % of the TG cycle budget) and ~0.3 G/token on GLM-5.3 at Q4_K/Q5_K (≈4–5 %). The fix is
   the D4 repack (scales as fp32/bf16, table dropped), not a faster converter. [inferred]
4. The element-wise fp16 paths only matter when a *cache or weight is f16*:
   `-ctk f16 -ctv f16` is still the default KV type, and on SNB both f16 KV attention paths
   (`ggml_vec_dot_f16_f32` for K, `ggml_vec_mad_f16_f32` for V) did one 256 KB-table lookup **per
   element**; `ggml_vec_mad_f16_f32` had no AVX1 branch at all and ran scalar. That is
   ≈1–2 % of the TG budget for DSV4.1/GLM-5.3, ~3–8× more for an f16-KV dense model with a long
   context. [verified + inferred]
5. Several f16 vector paths in the tree are **dead code** on this build (`ggml_vec_dot_f16`,
   `ggml_vec_mad_f16`, `ggml_vec_scale_f16`, the f16 add/sub/mul/div/neg helpers, the
   `repack.cpp` f16 loads): wiring them was still done in this task because the spec asks for it
   and because they are the paths a later task (D4 repack, F16 fallbacks) will use. §6 says
   exactly which changes have an effect today. [verified]
6. `bf16` is the SNB-friendly 16-bit format and should be preferred wherever the model allows it
   (`bf16→f32` = `punpcklwd zero,x`, 2 values per uop on p15, no table, exact widening);
   `f16` costs 30 instructions per 8 values even with the new converter. [uops]
7. This task adds a branch-free, bit-exact SNB converter (§6) and uses it in the two live f16
   element-wise kernels. Measured: **7.5 cycles per 8 values** (llvm-mca, issue-bound) /
   **10.33** (uiCA, front-end-bound) for fp16→fp32, against **8.0** for the table version *with
   all eight lookups hitting L1* — which cannot happen in practice for a 256 KB table — and
   ~4.1 for a non-exact "normals only" rebase. The ≤4 cycles/8 lanes budget is therefore **not
   met** by an exact converter; §6.3 explains why and what it would buy.

---

## 2. How fp16 enters the build

| macro | definition on this build | where |
|---|---|---|
| `GGML_CPU_FP16_TO_FP32(x)` | `ggml_lookup_fp16_to_fp32(x)` → `ggml_table_f32_f16[uint16]` | `simd-mappings.h:171-177` |
| `GGML_CPU_FP32_TO_FP16(x)` | `GGML_COMPUTE_FP32_TO_FP16(x)` → `ggml_compute_fp32_to_fp16` (scalar, ~20 int ops) | `simd-mappings.h:181` |
| `GGML_FP16_TO_FP32 / FP32_TO_FP16` (core lib, `ggml.c`) | `GGML_COMPUTE_*`: scalar bit-twiddling for **both** directions — `ggml.c` does not see the table | `ggml-impl.h:439-489` |
| table content | `ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(i)` — so "table" and "scalar reference" are the same numbers | `ggml-cpu.c:4045` |
| `GGML_F32Cx8_LOAD/STORE` | 8 scalar table lookups → stack `float tmp[8]` → 256-bit load (store-forward stall); store = 8 scalar software conversions | `simd-mappings.h:673-701` |
| `GGML_F32Cx4_LOAD/STORE` (SSE-only build) | same, 4 lanes | `simd-mappings.h:988-1022` |
| `GGML_F16_VEC_* / GGML_F16_DOT_VEC_*` | alias of the above (F32Cx8 / F32Cx4) | `simd-mappings.h:704-712, 1366-1373` |

Other LUTs with the same problem, 1 KB each (they fit L1, so they are cheap):
`ggml_table_f32_e8m0_half`, `ggml_table_f32_ue4m3`, `ggml_table_f32_f8_e4m3`
(`simd-mappings.h:129-146`), and the two f16 GELU tables (128 KB each, `ggml-cpu.c:4046-4047`).

Memory cost of the f16 infrastructure: **256 KB** (`ggml_table_f32_f16`) + 2 × 128 KB (GELU/SILU
f16 tables) = 512 KB, initialised once in `ggml_cpu_init()` (`ggml-cpu.c:4022-4055`). [verified]

---

## 3. Cost model used below

Roofline from `docs/PLAN.md` §1: 4 × E5-4650, 32 cores, 2.9 GHz, ≈120 GB/s aggregate read.
TG is bandwidth-bound, so *wall* cycles/token = bytes/token × 2.9e9 / 120e9 and the whole machine
offers `32 ×` that many core-cycles:

| model | bytes/token | wall ms/token at 120 GB/s | core-cycles/token available |
|---|---|---|---|
| DeepSeek V4.1 Flash, MXFP4 experts + Q8/FP8 rest | ≈9.5 GB | 79 | **≈7.3e9** |
| GLM-5.3 (Q4_K/Q5_K class, 40 B active) | ≈23 GB | 192 | **≈17.8e9** |

`% of budget` below = (estimated conversion cycles/token on the 32 cores) / that number. These are
**models, not measurements** — nobody here has the box (D25), and dev-host timings are not target
numbers (D30). Per-conversion costs are the modelled ones from §6.3 (table path ≈3–4 cycles per
scalar lookup including address generation and the broadcast; converter ≈1 cycle/value); they are
deliberately conservative for the table (they assume L2 hits, not the L2-miss behaviour §1.2
predicts).

Shapes used: DSV4.1 = 40 layers, hidden 5120, 384 routed + 1 shared expert, top-6, moe_inter 2304,
16 B active params/token, CSA2 latent KV 512(+64 rope) d, 4 global-KV layers, SWA window 128,
indexer top-512. GLM-5.3 = 78 layers, hidden 6144, 256 + 1 experts, top-8, moe_inter 2048, 40.3 B
active params/token, MLA kv_lora 512, DSA top-k 2048. [verified shapes from `models.md`,
`inferred` arithmetic]

Block counts per token: `weights/token ÷ 32` for 32-value blocks (Q4_0/Q8_0/MXFP4),
`weights/token ÷ 256` for K-quants.

---

## 4. Inventory, sorted by estimated cost

`TG` = is this in the decode hot path of the target models? `freq` = how often the conversion runs.

| # | site (file:line) | op / kernel | converts | freq | TG DSV4.1 | TG GLM-5.3 | est. cycles/token | replacement |
|---|---|---|---|---|---|---|---|---|
| 1 | `arch/x86/quants.c` dozens, e.g. `:582,614,1039,1074,1295,1618,1923,2456` | block scale `d`/`m` of every quantized `vec_dot` (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/MXFP4/K-quants/IQ…) | `ggml_half` → f32, 1–3 per block | per weight block | **yes** | **yes** | **0.9–1.3e9** (13–18 %) | **repack at load with fp32/bf16 scales (D4)** — heaps better; a converter cannot help a scattered scalar lookup |
| 2 | `vec.cpp:380` `ggml_vec_dot_f16_f32` | F16·F32 dot: **f16 KV cache K side** in FA (`ops.cpp:9122` `kq_vec_dot`) and F16 *weights* | 1 f16 → f32 per element, table + stack buffer per 64 | per element per (kv position, layer) | yes (f16 KV) | yes (f16 KV) | 6e7–3e8 (≈0.8–1.5 %) | **done in this task**: AVX1 branch, 8 values per conversion |
| 3 | `vec.h:441` `ggml_vec_mad_f16_f32` | **f16 KV V accumulation** in FA (`ops.cpp:9153`): `V += v*exp(..)` | 1 → f32 per element, scalar loop (**no AVX1 branch existed**) | per element per (kv position, layer) | yes (f16 KV) | yes (f16 KV) | 5e7–3e8 (≈0.7–1.5 %) | **done in this task**: AVX1 branch |
| 4 | `quants.c:332,428,452,482` + `ggml-cpu.c:3637` `ggml_cpu_fp32_to_fp16` | f32→f16 **store** direction: quantizer block scales (PP) and F16 row writes (`from_float` for F16 tensors, KV cache `set_rows`) | 1 per block / per element | per block (PP) / per kv element (TG) | PP yes | PP yes | 1e7–5e7 (<0.5 %) | converter exists (`ggml_snb_f32_to_f16_x8`); wiring `from_float` is a follow-up, PP is compute-bound elsewhere |
| 5 | `ggml.c:483,489` `ggml_fp16_to_fp32_row` / `ggml_fp32_to_fp16_row` | row conversion, **scalar `GGML_COMPUTE_*` per element** (no SIMD in the core lib) | 1 → f32 / f32 → 1 per element | per row: `dup` F16→F32/F16→quant (`ops.cpp:5687`), load time, `out_prod` (`ops.cpp:4993`) | small (KV write 2 K/token) | small | <2e7 (<0.3 %) | follow-up: SIMD row converters (core lib, needs a layering decision) |
| 6 | `ops.cpp:9104,9372,9400,12985` | f16 **attention mask / bias** (`mp[ic]`, `K_f32[...] = f16`) | 1 → f32 per mask element | per kv row, only if the mask is F16 | rare | rare | <1e7 | leave (masks are F32 in practice); if a mask is f16, converting once per graph is the fix |
| 7 | `ops.cpp:2141,2400,2529,2658,2870,2982,2204,1376,883,899,931,5792` | f16 **element-wise ops** (GELU/SILU/scale/fill/add/acc with F16 output) | f16→f32→op→f16 per element | per tensor element | no (SwiGLU is f32) | no | cold | leave; only dense F16-output models hit these |
| 8 | `ops.cpp:6998,7204` (`conv_transpose`), `ops.cpp:4935` (`out_prod` f16) | f16 conv/out_prod | per element | vision/encoder ops | no (text path) | no | cold | leave |
| 9 | `simd-mappings.h:673-712, 988-1022`, `vec.h:104-139,474,812`, `vec.cpp:264` | generic f16 vector macros: `ggml_vec_dot_f16` (f16·f16), `ggml_vec_mad_f16`, `ggml_vec_scale_f16`, f16 add/sub/mul/div/neg | f16→f32/f32→f16 per element | **no callers on this build** | – | – | 0 today | **done in this task** (spec asks for it, and it is where a later F16 path will plug in) |
| 10 | `repack.cpp:30-102, 583…5758` (`GGML_F32Cx8_LOAD` …) | repacked-format GEMM scales | per tile | AVX2/AVX512-gated → **not reached on SNB** | – | – | 0 | nothing to do for AVX1 |
| 11 | `tiled/tiled.cpp:38,83,132` | tiled GEMM: block scales converted **once at repack** into an fp32 tile | 1 per block, on repack | amortised | PP | PP | ≈0 | **this is the pattern to copy for D4** |
| 12 | `ggml-cpu.c:4045-4047` | table init (`f32_f16`, GELU f16 ×2) | 65536 × 3 | once per process | – | – | 1–2 ms once, +512 KB RSS | leave (but see §7: drop the table when D4 lands) |
| 13 | `src/llama-model.cpp:4350`, `src/llama-quant.cpp:247…2188` | load-time / offline conversion | per element | once | – | – | not per token | out of scope by D30 ("loading must be correct, not fast") |

Sources for the "TG" column: DSV4.1 native dtypes are FP8/MXFP4/BF16 (`models.md` §1.2), GLM-5.3
is FP8 with BF16 gate/embed/head (`models.md` §2.2), so **neither model ships f16 weights** — the
f16 paths they do hit are the (default) f16 KV cache and, after user quantization, nothing else.

---

## 5. Per-site notes that matter for the next tasks

### 5.1 Per-block scales (item 1) — the biggest single item, and not fixable with a converter
`GGML_CPU_FP16_TO_FP32(x[ib].d)` is a *data-dependent scalar* load. The table is the cheapest thing
that can be done with a 16-bit code in a register on SNB: 1 `movzwl` + 1 indexed load + 1
`movd`/`vbroadcastss` ≈ 3 uops and 1 cache access, versus ~12 uops for the bit-twiddling scalar
conversion. There is no p0/p5 trick — the only real fix is to not have fp16 scales:

* **D4 repack**: store `d`/`m`/`dmin`/`e` as fp32 (or bf16) in the SNB layout. That removes the
  lookup, removes the 256 KB table from the working set entirely, and removes the
  `vbroadcastss ymm, m32` 2-uop form (uops.info: `VBROADCASTSS (YMM, M32)` = 1 p32 + 1 p5) in
  favour of a register-broadcast constant per row. [uops]
* bf16 scales would be a half-step: `punpcklwd zero,x` widens 2 values/uop on p15, no cache
  access, exact (bf16 is a truncated fp32, and the widening is lossless). Cost per block
  ≈1–2 uops instead of a load. For 4-bit formats a bf16 `d` is too coarse (7 mantissa bits), so
  fp32 is the right target for scales; bf16 is right for *activations*.

### 5.2 f16 KV cache (items 2, 3)
The default `--cache-type-k/-v` is f16, so **this is the fp16 path that runs by default on the
target**. Both FA sides converted per element before this task; `ggml_vec_mad_f16_f32` had only an
AVX512/F16C/RVV branch, so on SNB it ran its scalar loop. After this task both use the converter
(8 values per conversion, no table).

Two structural notes for later tasks:
* With Q8_0 (or Q4) KV — allowed by D8, and what the KV-Q8 default in PLAN §2 wants — these two
  functions are not called at all; the FA kernels then use the quantized `vec_dot`. The f16 KV
  path is a *fallback*, and the converter makes that fallback decent rather than catastrophic.
* DSV4.1 has a **single 512-d latent KV head** shared by all 64 Q heads (`models.md` §1.2), and
  GLM-5.3 has an MLA latent of 512(+64). So per token the f16 element-wise work is proportional
  to `positions × 576`, *not* `positions × heads × head_dim` — 2–3 orders of magnitude less than
  a classic MHA model. This is why items 2–3 stay at ~1 % of the DSV4.1/GLM budget while the same
  code on a 32-layer MHA model with 8 KV heads is a real cost.

### 5.3 F16 weights
Not used by either target model (BF16 for gate/embed/head goes through `GGML_TYPE_BF16` →
`vec.cpp:139` `ggml_vec_dot_bf16`, which is already 8-wide SIMD). If someone loads an F16 GGUF,
item 2 becomes one conversion *per weight*: for a DSV4.1-sized model that is ~1.2e10 conversions
per token, i.e. ~4e10 cycles against a 7.3e9-cycle budget — 5× over budget before any arithmetic.
The converter cuts that to ~1.5× over, which is why "fp16 must not be a weight format on this box"
is a hard architectural statement rather than a micro-optimization. Keep F16 → repack/quantize at
load.

### 5.4 The f16 GELU/SILU op path (item 7)
`GGML_CPU_FP16_TO_FP32(x)` then a second table lookup in `ggml_table_gelu_f16[v]` — two dependent
LUT lookups per element, i.e. the worst pattern in the tree. Only F16-output dense MLP graphs hit
it (not our models, not modern GGUFs). Left alone deliberately: replacing it means changing the
fused-op contract, which is a later (fusion-pass) task.

---

## 6. What this task changed (and what it did not)

### 6.1 Code
* `ggml/src/ggml-cpu/simd-fp16-snb.h` (new): branch-free bit-exact converters,
  `ggml_snb_f16_to_f32_x4/x8` and `ggml_snb_f32_to_f16_x4/x8`, SSE2/SSSE3/SSE4.1 integer in
  128-bit lanes + AVX1 float, no FMA/F16C/AVX2.
  fp16→fp32 works on the exponent in **16-bit lanes** (8 values per uop: both halves of every fp32
  result come out of one shift each and are interleaved with `punpck{l,h}wd`), which is what keeps
  it at 30 instructions instead of ~50 for a 32-bit-lane version.
* `simd-mappings.h`: `__avx_f32cx8_load/store` and `__sse_f16x4_load/store` (the AVX1/SSE
  non-F16C branches) now call it.
* `vec.cpp` `ggml_vec_dot_f16_f32`: AVX1 branch that converts 8 values at a time into the same
  `tx[64]` buffer and calls the same `ggml_vec_dot_f32`, so the summation order — and therefore
  every result bit — is unchanged.
* `vec.h` `ggml_vec_mad_f16_f32`: AVX1 branch, `y = y + x*v` elementwise (identical to the scalar
  expression; no FMA exists on this ISA, so no rounding change).
* `tests/test-fp16-snb.cpp` (new): exhaustive-oracle test, see §6.2.

### 6.2 Correctness evidence
* fp16→fp32: **all 65536 inputs**, 8-lane and both 4-lane paths, compared bit-for-bit with the
  scalar reference (which is what fills `ggml_table_f32_f16`).
* fp32→fp16: **all 2^32 inputs** (native, 40 s), plus every fp16 rounding boundary ±2 ulp in the
  SDE run, same two paths.
* End-to-end: `llama-perplexity` on `SmolLM2-135M-Instruct-F16.gguf` (F16 weights **and** f16 KV)
  with `-ctk f16 -ctv f16`, logits file compared byte-for-byte against the baseline build.
  See the PR body for the exact commands and results.

### 6.3 Cost, measured with the SNB models

Loop bodies of the emitted code (`-march=sandybridge`), no loop control, `llvm-mca 21.1.8
-mcpu=sandybridge` and `uiCA -arch SNB` on the Athlon; 8 values per iteration:

| variant | instructions | uops | llvm-mca `Block RThroughput` | uiCA `TP` | p0 uops | memory |
|---|---|---|---|---|---|---|
| table (baseline `GGML_F32Cx8_LOAD`) | 18 | 24 | 9.00 | **8.00** | 0 | 8 L1/L2 table loads + 2 stores |
| **exact converter (this task)** | 30 | 30 | **7.50** | **10.33** | **2** | 1 load + 2 stores |
| normals-only rebase (not bit-exact) | 14 | 14 | 3.50 | 4.07 | 2 | 1 load + 2 stores |
| fp32→fp16 table (baseline) | 42 | 47 | 11.80 | 16.08 | 14 | 1 load + 1 store |
| **fp32→fp16 converter (this task)** | 41 | 44 | 11.00 | 15.64 | 8 | 1 load + 1 store |

Reading:
* The table version is **load-port bound** (16 load uops per 8 values → 8.0 cycles) *given* that
  all eight lookups hit L1. A 256 KB table cannot do that: L1d is 32 KB, so a realistic mix is one
  L2 or L3 access per value, i.e. ≥8 L1 misses and 512 B of L1↔L2 traffic per 8 values. The
  converter moves zero bytes and keeps the 256 KB out of the working set.
* The exact converter is **front-end bound in uiCA (10.33 ≈ 165 B / 16 B per cycle)** and
  **issue bound in llvm-mca (30 uops / 4 per cycle = 7.5)**. In a hot loop the SNB uop cache feeds
  30 uops at 4/cycle, so 7.5 is the steady-state number and 10.33 the decoder-only worst case.
  Either way the **≤4 cycles/8 lanes budget is not met**: a *branch-free exact* conversion needs
  class fixups (subnormal, inf/NaN payload + quiet bit, and a sign that survives `-0`) that cost
  ~16 instructions. The normals-only rebase is 14 instructions and lands at 3.5/4.07 — that is
  what the budget buys, and it is wrong for 4096 of the 65536 inputs (6 %: all subnormals, ±0,
  ±inf and every NaN). Dropping to 2 p0 uops (all shifts in 16-bit lanes) was done on purpose; the
  fp32→fp16 direction still needs 8 (three `psrld`, two `vmulps`).
* fp32→fp16 is *cheaper* than the table path but not by much: the reference algorithm is
  20 integer ops per value by nature (RNE + the subnormal "add 2.0" trick), so 8 values cost
  ~41 instructions no matter what. It is also the direction where the reference itself uses
  subnormal float multiplies, so the converter must keep the same multiply order (§6.1).

### 6.4 What it did **not** change
* No tensor type, KV-cache type, quantization or load-path default (spec, and D4 is a later task).
* No numerical result anywhere: both directions are bit-identical for every input, and the two
  live kernels keep their FP32 operation order (§6.1, §6.2).
* `ggml_table_f32_f16` is still built and still used by item 1 (per-block scales). It can only go
  away with D4.
* Dead f16 paths stay dead (§4 item 9) — the macros were switched, the callers do not exist.

---

## 7. Recommendations, ranked

1. **D4 repack with fp32 scales** (later task, biggest win): removes items 1 and 12, i.e. ~13–18 %
   of the DSV4.1 TG budget and 256 KB of the working set. Nothing in this audit changes that
   conclusion; the converter in §6 does not help there at all.
2. **Make Q8_0 KV the default for the SNB build** (PLAN §2 wants it, D8 allows it): removes items 2
   and 3 entirely and shrinks the KV cache 2×. Keep the (now fast) f16 fallback for compatibility.
3. **Prefer bf16 over f16** for any 16-bit activation/cache that must stay 16-bit: widening is
   `punpcklwd zero` (2 values/uop, p15, no LUT, exact). Worth checking in the F16-KV → "bf16 KV"
   direction when the KV task lands. This is exactly the direction of task 014
   (`docs/tasks/014-bf16-snb-paths.md`), which can reuse §2/§5.3 of this audit for the bf16
   inventory.
4. **Keep the converter as the single software fp16↔fp32 primitive** for the AVX1 build; wire it
   into `ggml_cpu_fp16_to_fp32` / `ggml_cpu_fp32_to_fp16` (`ggml-cpu.c:3637,3676`) and
   `ggml.c:483,489` when someone touches those files (items 4, 5) — the change is mechanical and
   provably bit-exact, it is just not on any hot path that justifies the diff today.

---

## 8. Follow-ups (not done here)

* `ggml_fp16_to_fp32_row` / `ggml_fp32_to_fp16_row` live in `ggml/src/ggml.c` (**core** library) and
  are pure scalar loops of `GGML_COMPUTE_*`. Giving them an AVX1 path needs either moving them to
  `ggml-cpu` or duplicating the converter there — a layering decision, not a kernel decision.
* `ggml_cpu_fp16_to_fp32` / `ggml_cpu_fp32_to_fp16` (`ggml-cpu.c:3637,3676`) have branches for
  AVX512/F16C/RVV/VXE but none for AVX1; they are row-level (`to_float`/`from_float`) so they only
  matter for F16 tensors and load-time work.
* The f16 GELU/SILU op path (item 7) does two dependent LUT lookups per element; it should be
  fused into the fusion pass rather than patched here.
* `ggml_vec_add/sub/mul/div/neg_f16` (`vec.h:104-139`) are scalar per element with two conversions
  each; dead today, but they will be the slowest thing in the tree if an f16-tensor model shows up.
* The 256 KB `ggml_table_f32_f16` could be dropped (or made 4 KB with a 2048-entry "subnormal
  exponent" LUT) once D4 removes the per-block scale lookups; the remaining users would all be
  cold paths that can afford the scalar conversion.
