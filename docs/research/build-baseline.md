# Baseline: how llama.cpp and ik_llama.cpp build for Sandy Bridge

Target CPU: Intel Xeon E5-4650 (Sandy Bridge-EP) — SSE4.2, AES-NI, AVX (256-bit
**float** only). No AVX2, no FMA, no F16C, no AVX-512, no BMI1/BMI2, no LZCNT/TZCNT.

Everything below was run on this host (AMD Athlon II X4 640, GCC 14.2.1) as a
**cross-compile**: `-march=sandybridge` is legal on any x86-64 compiler, no
Sandy Bridge hardware was needed and no produced binary was executed.

## 1. Summary

| Item | Result |
|---|---|
| llama.cpp @ `39e0748` | **Builds clean** for Sandy Bridge (`llama-cli`, `llama-server`, `llama-bench`, `test-backend-ops`), 0 warnings, 0 errors, 26 min at `-j4` |
| ISA scan of the mainline artifacts | **Clean**: 3.76 M instructions, 0 unsupported, except 48 `lzcnt` in `libmtmd.so` that are a documented `rep bsr` + CPUID-guarded false positive (§6) |
| ik_llama.cpp @ `b8ca6da` | **Does not build** for any non-AVX2 x86 target — three independent source-level blockers (§4) |
| ik_llama with `GGML_IQK_MUL_MAT=OFF` | Also broken: 14 errors, because `ggml.c` uses IQK-only symbols unconditionally |
| Only ik_llama configuration that starts compiling | `GGML_AVX2=ON GGML_FMA=ON GGML_F16C=ON` — i.e. Haswell-level, unusable on Sandy Bridge |
| Smallest flag-only fix for SB | **None.** No combination of CMake options produces a Sandy-Bridge build of ik_llama at this commit |

## 2. Environment

| Item | Value |
|---|---|
| Host CPU | AMD Athlon II X4 640, 4 cores, no AVX |
| OS | Void Linux, Linux x86_64 |
| Compiler | `gcc (GCC) 14.2.1 20250405`, `g++` same |
| CMake | 4.2.2 |
| binutils / objdump | GNU objdump (GNU Binutils) 2.44 |
| git | 2.56.1 |
| Generator | Unix Makefiles, `CMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG`) |
| Parallelism | mainline: `-j4` (finished 22:33, before the `-j2` host rule arrived); everything after: `-j2`, `nice -n 19 ionice -c3`, `timeout ≤ 560 s` per call |
| Temp files | `build-baseline/tmp/` only. No sudo, no global installs. `ref/` untouched. |

## 3. Sources

| Repo | Commit | Date | Subject |
|---|---|---|---|
| llama.cpp | `39e0748777b8a47d1cf513f5f094fe7fc27f62df` | 2026-12-11 03:41 +0800 | `hexagon: vectorize scale loads in flat f32 dequantize helpers (#34257)` |
| ik_llama.cpp | `b8ca6dabb7fb68594868672a3cb6e9db96194961` | 2026-12-10 18:31 +0100 | `CUDA: compute the DeepSeek-V4 HC pre Sinkhorn in the fused rms_norm + mixes kernel (#3089)` |

Both are `git clone --depth 1` (no history, so no bisecting the regression).

## 4. llama.cpp (mainline): builds for Sandy Bridge

### Configure (4.4 s)

```
cmake -S src/llama.cpp -B out/mainline -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DGGML_AVX512=OFF -DGGML_BMI2=OFF -DGGML_CCACHE=OFF \
  -DCMAKE_C_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DCMAKE_CXX_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF
```

CMake picked the variant it wanted:

```
-- Adding CPU backend variant ggml-cpu: -msse4.2;-mavx GGML_SSE42;GGML_AVX
```

Note: `GGML_SSE42` is not in the option list of the task, but with
`GGML_NATIVE=OFF` mainline's `INS_ENB` logic still leaves it **ON** by default.
That is correct for Sandy Bridge (it has SSE4.2) and it does not weaken the test.

Effective flags for one ggml-cpu TU (`out/mainline/compile_commands.json`):

```
-DGGML_AVX -DGGML_SSE42 -march=sandybridge -mtune=sandybridge -O3 ... -msse4.2 -mavx
```

### Build (26 min 23 s wall, `-j4`)

```
cmake --build . -j4 --target llama-cli llama-server llama-bench test-backend-ops
```

* exit 0, **0** lines matching `error:`, **0** matching `warning:`
* start/end taken from `out/mainline/CMakeCache.txt` (22:07:18) and
  `logs/mainline-build.log` mtime (22:33:41)
* `libggml-cpu.so` contains 5 206 `%ymm` instructions, so the AVX 256-bit float
  code is really there (the build is not silently scalar)
* `llama-cli`, `llama-server`, `llama-bench` are 20 KB launchers; the code lives
  in `libllama-*-impl.so` / `libllama-common.so` / `libllama.so`

Artifacts: `out/mainline/bin/` (4 executables + 10 shared objects).

## 5. ik_llama.cpp: does not build for Sandy Bridge

### Configure (2.4 s, exit 0)

Same command shape, with two differences forced by its `CMakeLists.txt`:

```
cmake -S src/ik_llama.cpp -B out/ik -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DGGML_AVX512=OFF -DGGML_BMI2=OFF -DGGML_CCACHE=OFF \
  -DCMAKE_C_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DCMAKE_CXX_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF
```

Recorded differences in its option set (`ggml/CMakeLists.txt`):

* **no `GGML_BMI2` option at all** — CMake warns
  `Manually-specified variables were not used by the project: GGML_BMI2`.
  BMI2 is whatever `-march` implies (i.e. nothing for `sandybridge`).
* no `GGML_SSE42` option; SSE4.2 comes from `-march=sandybridge`.
* IQK options: `GGML_IQK_MUL_MAT` (default ON), `GGML_IQK_FLASH_ATTENTION` (ON),
  `GGML_IQK_FA_ALL_QUANTS` (ON). Configure reports
  `Using optimized iqk matrix multiplications`.

Effective flags: `-march=sandybridge -mtune=sandybridge -O3 -mavx` (no `-mavx2`,
no `-mfma`, no `-mf16c`) — verified in `out/ik/compile_commands.json`.

### Build attempt 1: `cmake --build . -j2 --target ggml` → exit 2 after 13.9 s

First errors (log: `logs/ik-build-ggml.log`, lines 15–28):

```
ggml/src/ggml.c: In function 'ggml_compute_forward_sigmoid_f32':
ggml/src/ggml.c:17501:13: error: implicit declaration of function 'ggml_vec_simd_sigmoid_f32';
                          did you mean 'ggml_vec_sigmoid_f32'? [-Wimplicit-function-declaration]
ggml/src/ggml.c:18410:45: error: implicit declaration of function 'ggml_vec_sigmoid_mul_f32';
                          did you mean 'ggml_vec_sigmoid_f32'? [-Wimplicit-function-declaration]
```

`-Werror=implicit-function-declaration` is in ik_llama's own warning flags, so
this is a hard error. **Blocker 1 — cause:** both helpers are defined only in

```
ggml.c:3854  #if defined(__ARM_NEON) && defined(__aarch64__)     -> both
ggml.c:3960  #elif defined(__AVX512F__) && defined(__AVX512DQ__) -> both
ggml.c:4064  #elif defined(__AVX2__) && defined(__FMA__)         -> both
ggml.c:4180  #elif defined(__SSE2__)                             -> neither
```

The call sites (17501, 18410) are unconditional and outside any `#if`. So every
x86 configuration without `__AVX2__ && __FMA__` fails, including SSE2-only.
Mainline llama.cpp does not have these two helpers at all, which is why it builds.

Evidence (all `-fsyntax-only`, same flags otherwise, `-march=sandybridge` kept):

| Variant | Result | Log |
|---|---|---|
| as configured (`-mavx`) | exit 1, 2 errors | `logs/ik-ggmlc-A-sb.log` |
| `-mavx` → `-mno-avx -msse2` | exit 1, same 2 errors | `logs/ik-ggmlc-C-sse2.log` |
| `-mavx` → `-mavx2 -mfma` | exit 0, 0 errors | `logs/ik-ggmlc-B-avx2fma.log` |

### Build attempt 2 (blocker 1 shimmed): exit 2 after 41 s

`shim/sb-scalar-sigmoid.h` is injected with `-include` (no source file modified;
it maps the two names to scalar loops). This makes `ggml.c` compile, then two
more, independent blockers appear (log `logs/ik-shim-build-ggml-1.log`):

**Blocker 2** — `tq-lut-i8.h:19`, 5 errors, included from
`iqk_gemm_ktquants.cpp:4`:

```
ggml/src/./tq-lut-i8.h:19:28: error: 'tq_lut_i8' has not been declared
   19 | GGML_TABLE_BEGIN(uint16_t, tq_lut_i8, 2048)
GGML_TABLE_BEGIN is defined in ggml-common.h only when GGML_COMMON_IMPL_C is
set; iqk_gemm_ktquants.cpp includes tq-lut-i8.h at line 4 but defines
GGML_COMMON_IMPL_C and includes ggml-common.h at line 11 — six lines too late,
and only inside #ifdef IQK_IMPLEMENT.
```

**Blocker 3** — `iqk_mul_mat.cpp`, 4 errors, all inside the
`#else  // IQK_IMPLEMENT` stub section (starts at line 3004):

```
iqk_mul_mat.cpp:3018:75: error: 'iqk_exact_cols' does not name a type
iqk_mul_mat.cpp:3033:55: error: 'iqk_exact_cols' does not name a type
iqk_mul_mat.cpp:3033:79: error: 'iqk_exact_cols' does not name a type
iqk_mul_mat.cpp:3045:53: error: 'barrier_t' has not been declared
```

`iqk_config.h` defines `IQK_IMPLEMENT` only for `__AVX2__` (or ARM dotprod), and
`iqk_mul_mat.h` — which declares `struct iqk_exact_cols` and `typedef ... barrier_t`
— is reached only through `iqk_common.h` under `#if defined IQK_IMPLEMENT`.
The non-IQK stub still uses those types, so the stub section cannot compile.

Both files compile with `-mavx2 -mfma` (`-fsyntax-only`, `-march=sandybridge`
kept): `logs/syn-iqk_gemm_ktquants.cpp-avx2.log` 0 errors,
`logs/syn-iqk_mul_mat.cpp-avx2.log` 0 errors (vs 5 and 4 errors with the SB flags).

Also worth recording, from the same stub section:

```cpp
extern "C" IQK_API bool iqk_mul_mat(...) {
    GGML_ABORT("Unsupported CPU. You may need to manually set compilation flags\n");
```

i.e. upstream *intends* a non-IQK build to be a hard runtime abort, not a slow
fallback.

### Build attempt 3: `GGML_IQK_MUL_MAT=OFF` (blockers 2/3 should vanish) → 14 errors

`GGML_IQK_MUL_MAT=OFF` removes the `iqk/*.cpp` translation units from the target
(`ggml/src/CMakeLists.txt:179`), so `tq-lut-i8.h` and `iqk_mul_mat.cpp` are no
longer compiled. `ggml.c` then fails with 14 errors
(`logs/ik-noiqk-build-1.log`), because it calls IQK-only symbols unconditionally:

```
ggml.c:17501  ggml_vec_simd_sigmoid_f32                 (blocker 1)
ggml.c:18410  ggml_vec_sigmoid_mul_f32                  (blocker 1)
ggml.c:19497  storage size of 'ec' isn't known          (struct iqk_exact_cols)
ggml.c:19498  ggml_nt_aec_fold
ggml.c:19499  iqk_mul_mat_4d
ggml.c:19524  storage size of 'ec_next' isn't known
ggml.c:26467  iqk_fused_delta_net
ggml.c:29097  ggml_compute_forward_mul_mat_id_up_gate
ggml.c:29101  ggml_compute_forward_mul_mat_up_gate
ggml.c:29200  iqk_topk_moe
ggml.c:29387  iqk_indexer_topk / 'barrier_t' undeclared
ggml.c:31634  iqk_idx_topk_work_buffer_size
```

The block at `ggml.c:19493–19502` (`struct iqk_exact_cols ec; ... iqk_mul_mat_4d(...)`)
has no `#if` guard at all, so "IQK off" is not a supported configuration either.

### What *does* compile: AVX2 (+FMA, +F16C)

| Config | Result |
|---|---|
| `GGML_AVX2=ON GGML_FMA=ON` (F16C off) | exit 2 after 73 s: `f16cintrin.h:52: error: inlining failed in call to 'always_inline' '__m256 _mm256_cvtph_ps(__m128i)': target specific option mismatch`, called from `iqk_mul_mat.cpp:2556` in `iqk_repack_f16` — IQK also requires F16C (`logs/ik-avx2-build-1.log`) |
| `GGML_AVX2=ON GGML_FMA=ON GGML_F16C=ON` | compiles without errors, but **not finished**: 15 of 27 ggml sources in 3 × 560 s slices (`-j2`, nice 19), 0 errors so far; the remaining 12 IQK template TUs are the slow ones. Not claimed as a complete build. |

So IQK needs the full Haswell feature set (AVX2 + FMA + F16C). Sandy Bridge has
none of the three, and even a plain `-mavx` build of `ggml.c` is broken (blocker 1).

### What a Sandy Bridge build disables even if it compiled

With `GGML_AVX2=OFF`, `__AVX2__` is undefined, so `IQK_IMPLEMENT` is undefined and
every IQK/TQ kernel body is preprocessed away. Evidence: with the blocker-1 shim
the IQK objects are empty —

```
 944 bytes  iqk/iqk_gemm_floats.cpp.o
 944 bytes  iqk/fa/iqk_fa_128_128.cpp.o   (same for all 9 FA variants)
   0 symbols  (nm) in iqk_gemm_floats.cpp.o
   iqk/iqk_flash_attn.cpp.o and iqk/iqk_kda.cpp.o: 2 instructions each
```

i.e. none of the IQK GEMM/GEMMV/FA kernels is present in such a build; and the
runtime would `GGML_ABORT("Unsupported CPU...")` on the matmul path. This is the
decisive fact for the fork plan: a Sandy Bridge ik_llama needs a real non-IQK
matmul path, not a flag.

## 6. ISA scanner: `scan-isa.sh`

`build-baseline/scan-isa.sh FILE [FILE...]` disassembles with
`objdump -d --no-show-raw-insn` (piped straight into awk, no temp files, no
`grep`/`find`), classifies each instruction, prints
`instructions scanned`, `unsupported for SNB`, one line per mnemonic
(`count category mnemonic first-address`), and exits `0` clean / `1` found /
`2` tool error.

Rules:

| Category | Detection |
|---|---|
| `avx512` | `%zmm`, `%k0`–`%k7`, `{evex}`, `{z}` mask |
| `avx2_int256` | mnemonic `^vp…` **or** `vinserti128`/`vextracti128`/`vperm2i128`, with a `%ymm` operand (AVX1 had no 256-bit integer ops) |
| `avx2_int128` | AVX2-only even at 128-bit: `vpgather*`, `vpbroadcast[bwdq]`, `vpermq/d/ps`, `vpblendd`, `vpsllv*`, `vpsrlv*`, `vpsravd`, `vpmaskmov*` |
| `fma` | `vfmadd*`, `vfmsub*`, `vfnmadd*`, `vfnmsub*`, `vfmaddsub*`, `vfmsubadd*` (any width) |
| `f16c` | `vcvtph2ps`, `vcvtps2ph` |
| `bmi1` | `andn`, `bextr`, `bzhi`, `blsi`, `blsmsk`, `blsr` |
| `bmi2` | `pdep`, `pext`, `shlx`, `shrx`, `sarx`, `mulx`, `rorx` |
| `abm` | `tzcnt`, `lzcnt` |
| `movbe` | `movbe` |

Explicitly **not** flagged (AVX1, valid on Sandy Bridge): `vpermilps/pd`,
`vperm2f128`, `vtestps/pd`, `vptest` (VEX `vptest ymm` is AVX1), `vinsertf128`,
`vextractf128`, all `v*ps`/`v*pd` 256-bit float math, `vbroadcastss/sd/f128`.

### Self-tests (required pass/fail behaviour)

| Test object | Built with | Expected | Actual |
|---|---|---|---|
| `tmp/isa-tests/t-avx.o` | `-O2 -mavx -mno-avx2` (float AVX only) | clean | exit 0, 33 instructions, 0 unsupported |
| `tmp/isa-tests/t-avx2.o` | `-O2 -mavx2` (integer ymm) | flagged | exit 1, 7 hits: `vextracti128, vinserti128, vpaddd, vpbroadcastd, vpcmpeqd, vperm2i128, vpgatherdd` |
| `tmp/isa-tests/t-fma.o` | `-O2 -mavx -mfma` | flagged | exit 1, `vfmadd231ps` |
| `tmp/isa-tests/t-avx512.o` | `-O2 -mavx512f` | flagged | exit 1, 5 hits (`vmovups`, `vaddps`, `vmulps`) |
| `tmp/isa-tests/t-bmi.o` | `-O2 -mbmi -mbmi2 -mlzcnt` + asm | flagged | exit 1, 14 hits: `andn bextr blsi blsr mulx pdep pext rorx sarx shlx shrx tzcnt lzcnt movbe` |

### Mainline artifacts (`out/mainline/bin/`)

| File | Instructions | Unsupported |
|---|---:|---:|
| `llama-cli` | 80 | 0 |
| `llama-server` | 80 | 0 |
| `llama-bench` | 80 | 0 |
| `test-backend-ops` | 316 016 | 0 |
| `libggml-base.so.1.2.0` | 142 344 | 0 |
| `libggml-cpu.so.1.2.0` | 229 978 | 0 |
| `libggml.so.1.2.0` | 5 223 | 0 |
| `libllama.so.1.1.1` | 834 698 | 0 |
| `libllama-common.so.1.1.1` | 918 156 | 0 |
| `libllama-cli-impl.so` | 32 684 | 0 |
| `libllama-server-impl.so` | 717 300 | 0 |
| `libllama-bench-impl.so` | 60 783 | 0 |
| `libmtmd.so.1.1.1` | 507 259 | **48** (`lzcnt`, see §7) |
| **total** | **3 764 681** | 48, all one false positive |

### ik_llama artifacts

No ik_llama executable or library exists — the build stops at compile time. The
18 object files that did compile (with the blocker-1 shim, SB flags) were scanned:
**all 18 clean**, 0 unsupported (`logs/scan-ik-shim-*.log`), including
`ggml.c.o` (112 369 instructions), `ggml-quants.c.o` (49 443) and all 13 IQK
objects (11 empty, 2 with 2 instructions each). So the parts of ik_llama that do compile are SB-clean; the failure is
purely "code that only exists for AVX2".

## 7. Known false positive: `lzcnt` in `libmtmd.so.1.1.1`

All 48 hits belong to vendored miniaudio's FLAC decoder, e.g.

```
0x13c687  f3 48 0f bd c8        lzcnt %rax,%rcx
```

They are inlined copies of one helper, spread over 7 functions
(`ma_dr_flac__decode_samples_with_residual*`, `...__rice__sse41_32`,
`ma_dr_flac__decode_subframe`, `...__seek_flac_frame`). Every one of the 48 sites
is a 5-byte encoding whose first byte is `F3` — verified by counting the raw
bytes for all 48 lines.

* `F3 48 0F BD` is `rep`-prefixed `BSR`. On a CPU without LZCNT, `rep bsr`
  executes as a plain `BSR` — a documented dual encoding that dr_flac uses on
  purpose for exactly this GCC/x86-64 path (`vendor/miniaudio/miniaudio.h:86273`);
* it is additionally gated at runtime by a CPUID check,
  `ma_dr_flac__gIsLZCNTSupported` (CPUID `0x80000001` ECX bit 5,
  `miniaudio.h:85464`), i.e. never taken on Sandy Bridge.

The scanner reports it because it classifies by mnemonic and cannot see the CPUID
guard. Treat `libmtmd` as clean for Sandy Bridge; keep the other 0-hit results as
they are.

## 8. Conclusions for the fork (facts first, then implications)

Facts:

1. Mainline llama.cpp builds for Sandy Bridge with plain `-DGGML_AVX2=OFF
   -DGGML_FMA=OFF -DGGML_F16C=OFF` and `-march=sandybridge`, and the result
   contains no instruction Sandy Bridge lacks.
2. ik_llama.cpp at `b8ca6da` cannot be configured for Sandy Bridge at all: three
   independent source-level blockers, plus a fourth configuration (`IQK=OFF`)
   that is also broken, plus IQK requiring AVX2+FMA+F16C.
3. The only compiling ik_llama feature set is Haswell-level (AVX2+FMA+F16C).

Implications (inference, not measured):

* A Sandy Bridge ik_llama fork needs source changes, minimally: a scalar/SSE2
  fallback for `ggml_vec_simd_sigmoid_f32` / `ggml_vec_sigmoid_mul_f32`
  (≈ 25 lines, mirroring the SSE2 branch at `ggml.c:4180`); moving the
  `tq-lut-i8.h` include below `#include "ggml-common.h"` (or guarding it with
  `#ifdef IQK_IMPLEMENT`); making the non-IQK stub section of `iqk_mul_mat.cpp`
  see `iqk_mul_mat.h` (types `iqk_exact_cols`, `barrier_t`); and either keeping
  `GGML_IQK_MUL_MAT=ON` with a generic matmul in `ggml.c`, or guarding the
  IQK-only call sites in `ggml.c` (19493–19502, 26467, 29097–29101, 29200,
  29387, 31634). None of these was applied — this run is a baseline only.
* Since IQK is compiled out on SB anyway, the per-quant speed story must come
  from mainline's ggml-cpu kernels (AVX float) or from new SB-specific kernels;
  ik_llama's IQK/TQ advantage is unreachable without AVX2.

## 9. Reproduce

```bash
cd .../build-baseline
# mainline
cmake -S src/llama.cpp -B out/mainline -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DGGML_AVX512=OFF -DGGML_BMI2=OFF -DGGML_CCACHE=OFF \
  -DCMAKE_C_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DCMAKE_CXX_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build out/mainline -j2 --target llama-cli llama-server llama-bench test-backend-ops

# ik_llama, baseline attempt (fails in ggml.c)
cmake -S src/ik_llama.cpp -B out/ik -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF \
  -DGGML_AVX512=OFF -DGGML_BMI2=OFF -DGGML_CCACHE=OFF \
  -DCMAKE_C_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DCMAKE_CXX_FLAGS="-march=sandybridge -mtune=sandybridge" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build out/ik -j2 --target ggml

# ik_llama with the blocker-1 shim (fails later, in iqk_*)
SHIM=$PWD/shim/sb-scalar-sigmoid.h
cmake -S src/ik_llama.cpp -B out/ik-shim ... -DCMAKE_C_FLAGS="-march=sandybridge -mtune=sandybridge -include $SHIM"
cmake --build out/ik-shim -j2 --target ggml

# scanner
./scan-isa.sh out/mainline/bin/*
```

## 10. Log index (`build-baseline/logs/`)

| File | Content |
|---|---|
| `mainline-configure.log`, `mainline-build.log` | mainline configure/build, 0 warnings / 0 errors |
| `ik-configure.log` | IQK messages + `GGML_BMI2` unused warning |
| `ik-build-ggml.log` | ik baseline build, blocker 1 (2 errors, 13.9 s) |
| `ik-ggmlc-A-sb.log`, `-C-sse2.log`, `-B-avx2fma.log` | `ggml.c` syntax-only: 2 / 2 / 0 errors |
| `ik-shim-configure.log`, `ik-shim-build-ggml-1.log` | shim build, blockers 2+3 (9 errors, 41 s) |
| `syn-iqk_gemm_ktquants.cpp-{sb,avx2}.log` | 5 vs 0 errors |
| `syn-iqk_mul_mat.cpp-{sb,avx2}.log` | 4 vs 0 errors |
| `ik-noiqk-configure.log`, `ik-noiqk-build-1.log` | `GGML_IQK_MUL_MAT=OFF`, 14 errors |
| `ik-avx2-configure.log`, `ik-avx2-build-1.log` | AVX2+FMA without F16C, F16C error at 73 s |
| `ik-avx2full-*.log` | AVX2+FMA+F16C, 15/27 objects, 0 errors, not finished |
| `scanner-selftest-*.log`, `scan-*.log` | scanner self-tests and per-artifact results |

Not done in this run: no binary was executed (host has no AVX), no full AVX2
ik_llama build, no source patches beyond the `-include` shim, no git history
( shallow clones), no performance measurement.
