#pragma once

//
// Flash-attention *prefill* for latent / shared K-V rows on a q8_0 KV cache, Sandy Bridge (task 039).
//
// Why: in prompt processing (a ubatch of n_q >> 1 query rows) the CPU FA op runs
// ggml_compute_forward_flash_attn_ext_f16_one_chunk once per (query row, head): with a q8_0 cache
// the tiled path is off (it needs f32/f16 K/V), so every head
//   * walks the whole mask row (n_kv fp16 lookups through the 256 KB table) to find its visible
//     keys - for the sparse DSV4.1 / GLM-5.3 masks that is n_kv = 64K..256K entries per head for
//     512 (DSV4.1) / 2048 (GLM) visible keys,
//   * re-reads and re-converts the *same* latent row (MLA / CSA: one KV head shared by 64 query
//     heads): q8 x q8 vec_dot for K, to_float into a scratch row + mad for V, and one scalar expf
//     per (key, head).
// docs/research/prefill-snb.md models this at ~3-4x the MACs' fp32 cost; for GLM-5.3 it is the
// largest prefill component at >= 8K context.
//
// What this does instead, per work unit = (query row, KV head, block of <= 32 query heads that
// share the KV head):
//   1. collect the visible keys in tiles of GGML_FA_PF_TILE, using a shared column list or
//      scanning the mask (8 fp16 lanes per compare);
//   2. dequantize each visible q8_0 row once to fp32 (V reuses the K rows when V is a view of K,
//      the MLA / DSV4.1 layout);
//   3. KQ as a small fp32 GEMM with the heads as the vector lanes: Q is transposed once per unit to
//      QT[d][h] (pre-multiplied by the KQ scale), a K element is broadcast and multiplied into
//      2 x 8 heads x 4 keys accumulators (8 MAC per vmulps, p0-bound at 8 MAC/cycle);
//   4. online softmax per tile, vectorized over heads (one max/rescale per tile and head instead of
//      per key), exp with the same polynomial as ggml_v_expf (vec.h, SSE2 branch);
//   5. PV as a second small fp32 GEMM: 2 heads x 32 output dims accumulate in registers over the
//      tile's keys, broadcasting the probabilities (p0-bound at 8 MAC/cycle).
// The mask, sinks and the S == 0 output convention are the same as the per-row path. Numerics: Q is
// no longer quantized to q8_0 for the KQ dot (fp32 x dequantized K, i.e. closer to the exact
// value), the KQ scale is folded into Q, and the summation order differs, so the result is not
// bit-identical to the reference path; test-backend-ops (nmse) and a KLD run cover it.
//
// Only SNB-legal instructions: AVX1 256-bit float, SSE2..SSE4.1 integer in 128-bit lanes, no FMA,
// no F16C, no AVX2. tests/test-fa-prefill-snb.cpp checks ggml_fa_pf_run against a double-precision
// reference (head counts 1..32, DK/DV 64..576, dense/sparse/empty masks, sinks, V = K or separate).
//

#include <stddef.h>
#include <stdint.h>

#define GGML_FA_PF_TILE  32  // visible keys per tile (multiple of GGML_FA_PF_KB)
#define GGML_FA_PF_KB     4  // keys per KQ register block
#define GGML_FA_PF_HMAX  32  // query heads per work unit
#define GGML_FA_PF_MIN_Q 17  // query rows from which the op takes this path: <= 16 rows stay on the
                             // per-row path, so speculative-decoding verify batches (<= 16 tokens,
                             // task 031) keep the arithmetic of the n = 1 decode step

// per-thread workspace in floats (shared with the work-buffer sizing in ggml-cpu.c, which is C)
static inline size_t ggml_fa_pf_wsize(int64_t dk, int64_t dv) {
    const int64_t hp = GGML_FA_PF_HMAX;
    const int64_t t  = GGML_FA_PF_TILE;
    return (size_t) (dk*hp            /* QT: transposed, pre-scaled Q          */
                   + hp*dv            /* O: output accumulators                */
                   + t*dk             /* K tile, fp32                          */
                   + t*dv             /* V tile, fp32 (unused when V = K view) */
                   + t*hp             /* scores / probabilities                */
                   + 4*hp             /* M, L, ms                              */
                   + 2*t              /* mask values, key indices              */
                   + 16);             /* 32-byte alignment slack               */
}

#if defined(__cplusplus) && defined(__AVX__)

#if !defined(GGML_COMMON_DECL)
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#endif

#include "simd-fp16-snb.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

// exp(x) for 4 lanes: the algorithm and constants of ggml_v_expf(__m128) in vec.h (SSE2 branch,
// "adapted from arm limited optimized routine", max error 1.45 + 0.5 ulp; < -103.97 -> 0). It is
// duplicated here because MSVC does not define __SSE2__, so vec.h has no 128-bit ggml_v_expf there.
static inline __m128 ggml_fa_pf_expf4(__m128 x) {
#define GGML_FA_PF_MADD(a, b, c)  _mm_add_ps(_mm_mul_ps(a, b), c)
#define GGML_FA_PF_NMADD(a, b, c) _mm_sub_ps(c, _mm_mul_ps(a, b))
    const __m128 r = _mm_set1_ps(0x1.8p23f);
    const __m128 z = GGML_FA_PF_MADD(x, _mm_set1_ps(0x1.715476p+0f), r);
    const __m128 n = _mm_sub_ps(z, r);
    const __m128 b = GGML_FA_PF_NMADD(n, _mm_set1_ps(0x1.7f7d1cp-20f), GGML_FA_PF_NMADD(n, _mm_set1_ps(0x1.62e4p-1f), x));
    const __m128i e = _mm_slli_epi32(_mm_castps_si128(z), 23);
    const __m128 k = _mm_castsi128_ps(_mm_add_epi32(e, _mm_castps_si128(_mm_set1_ps(1))));
    const __m128i c = _mm_castps_si128(_mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), n), _mm_set1_ps(126)));
    const __m128 u = _mm_mul_ps(b, b);
    const __m128 j = GGML_FA_PF_MADD(GGML_FA_PF_MADD(GGML_FA_PF_MADD(_mm_set1_ps(0x1.0e4020p-7f), b, _mm_set1_ps(0x1.573e2ep-5f)), u,
                                                     GGML_FA_PF_MADD(_mm_set1_ps(0x1.555e66p-3f), b, _mm_set1_ps(0x1.fffdb6p-2f))),
                                     u, _mm_mul_ps(_mm_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm_movemask_epi8(c)) {
        return GGML_FA_PF_MADD(j, k, k);
    }
    const __m128i g = _mm_and_si128(_mm_castps_si128(_mm_cmple_ps(n, _mm_setzero_ps())), _mm_set1_epi32(0x82000000u));
    const __m128 s1 = _mm_castsi128_ps(_mm_add_epi32(g, _mm_set1_epi32(0x7f000000u)));
    const __m128 s2 = _mm_castsi128_ps(_mm_sub_epi32(e, g));
    const __m128i d = _mm_castps_si128(_mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), n), _mm_set1_ps(192)));
    return _mm_or_ps(
        _mm_and_ps(_mm_castsi128_ps(d), _mm_mul_ps(s1, s1)),
        _mm_andnot_ps(_mm_castsi128_ps(d),
                      _mm_or_ps(_mm_and_ps(_mm_castsi128_ps(c), _mm_mul_ps(GGML_FA_PF_MADD(s2, j, s2), s1)),
                                _mm_andnot_ps(_mm_castsi128_ps(c), GGML_FA_PF_MADD(k, j, k)))));
#undef GGML_FA_PF_MADD
#undef GGML_FA_PF_NMADD
}

static inline __m256 ggml_fa_pf_expf8(__m256 x) {
    const __m128 lo = ggml_fa_pf_expf4(_mm256_castps256_ps128(x));
    const __m128 hi = ggml_fa_pf_expf4(_mm256_extractf128_ps(x, 1));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

// one fp16 value -> fp32 (exact; the SNB converter, no 256 KB table)
static inline float ggml_fa_pf_f16(uint16_t h) {
    const uint16_t t[4] = { h, 0, 0, 0 };
    return _mm_cvtss_f32(ggml_snb_f16_to_f32_x4(t));
}

// four int8 at p -> four int32 (pmovsxbd with a memory operand)
static inline __m128i ggml_fa_pf_cvtepi8x4(const int8_t * p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return _mm_cvtepi8_epi32(_mm_cvtsi32_si128(v));
}

// one q8_0 row of nb blocks -> fp32 (nb*32 floats at out, 32-byte aligned). The fp16 block scales
// are converted with the SNB converter (task 004): bit-identical to GGML_CPU_FP16_TO_FP32, no table.
static inline void ggml_fa_pf_dequant_q8_0(const block_q8_0 * row, int64_t nb, float * out) {
    int64_t ib = 0;
    while (ib < nb) {
        uint16_t h[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const int64_t n8 = nb - ib < 8 ? nb - ib : 8;
        for (int64_t j = 0; j < n8; ++j) {
            memcpy(&h[j], &row[ib + j].d, sizeof(uint16_t));
        }
        float d[8];
        _mm256_storeu_ps(d, ggml_snb_f16_to_f32_x8(h));
        for (int64_t j = 0; j < n8; ++j) {
            const int8_t * qs = row[ib + j].qs;
            const __m256 vd = _mm256_set1_ps(d[j]);
            float * o = out + (ib + j)*QK8_0;
            for (int i = 0; i < QK8_0; i += 8) {
                const __m128i lo = ggml_fa_pf_cvtepi8x4(qs + i);
                const __m128i hi = ggml_fa_pf_cvtepi8x4(qs + i + 4);
                const __m256  f  = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
                _mm256_store_ps(o + i, _mm256_mul_ps(f, vd));
            }
        }
        ib += n8;
    }
}

// KQ for one key block: S[k*hp + h] = sum_d K[k*dk + d] * QT[d*hp + h] for GGML_FA_PF_KB (= 4) keys
// and NHY*8 heads starting at QT + h0 / S + h0. The heads are the vector lanes, so the result needs no
// horizontal sum. K rows are fp32 (dequantized), QT is the transposed, pre-scaled Q.
// The accumulators are named variables, not an array: gcc -O3 keeps a __m256 array in memory here
// and stores it every iteration (8 ymm stores = 16 cycles on p4, twice the p0 bound; seen in uiCA).
template <int NHY>
static inline void ggml_fa_pf_kq_block(const float * K, int64_t dk, const float * QT, int64_t hp, float * S) {
    static_assert(NHY == 1 || NHY == 2, "NHY");
    static_assert(GGML_FA_PF_KB == 4, "the kernel is written for 4 keys");
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    const float * k0 = K;
    const float * k1 = K + dk;
    const float * k2 = K + 2*dk;
    const float * k3 = K + 3*dk;
    for (int64_t d = 0; d < dk; ++d) {
        const float * qt = QT + d*hp;
        const __m256 q0 = _mm256_load_ps(qt);
        __m256 b;
        if (NHY == 2) {
            const __m256 q1 = _mm256_load_ps(qt + 8);
            b = _mm256_broadcast_ss(k0 + d);
            a00 = _mm256_add_ps(a00, _mm256_mul_ps(q0, b)); a10 = _mm256_add_ps(a10, _mm256_mul_ps(q1, b));
            b = _mm256_broadcast_ss(k1 + d);
            a01 = _mm256_add_ps(a01, _mm256_mul_ps(q0, b)); a11 = _mm256_add_ps(a11, _mm256_mul_ps(q1, b));
            b = _mm256_broadcast_ss(k2 + d);
            a02 = _mm256_add_ps(a02, _mm256_mul_ps(q0, b)); a12 = _mm256_add_ps(a12, _mm256_mul_ps(q1, b));
            b = _mm256_broadcast_ss(k3 + d);
            a03 = _mm256_add_ps(a03, _mm256_mul_ps(q0, b)); a13 = _mm256_add_ps(a13, _mm256_mul_ps(q1, b));
        } else {
            a00 = _mm256_add_ps(a00, _mm256_mul_ps(q0, _mm256_broadcast_ss(k0 + d)));
            a01 = _mm256_add_ps(a01, _mm256_mul_ps(q0, _mm256_broadcast_ss(k1 + d)));
            a02 = _mm256_add_ps(a02, _mm256_mul_ps(q0, _mm256_broadcast_ss(k2 + d)));
            a03 = _mm256_add_ps(a03, _mm256_mul_ps(q0, _mm256_broadcast_ss(k3 + d)));
        }
    }
    _mm256_store_ps(S + 0*hp, a00);
    _mm256_store_ps(S + 1*hp, a01);
    _mm256_store_ps(S + 2*hp, a02);
    _mm256_store_ps(S + 3*hp, a03);
    if (NHY == 2) {
        _mm256_store_ps(S + 0*hp + 8, a10);
        _mm256_store_ps(S + 1*hp + 8, a11);
        _mm256_store_ps(S + 2*hp + 8, a12);
        _mm256_store_ps(S + 3*hp + 8, a13);
    }
}

// PV for NH (1 or 2) heads and 32 output dims: O[h][c..c+32) = O[h][c..c+32)*ms[h] + sum_k P[k*hp + h] * V[k*vs + c..]
// (named accumulators for the same reason as above)
template <int NH>
static inline void ggml_fa_pf_pv_block(const float * P, int64_t hp, int64_t nk, const float * V, int64_t vs,
                                       const float * ms, float * O0, float * O1) {
    static_assert(NH == 1 || NH == 2, "NH");
    const __m256 s0 = _mm256_set1_ps(ms[0]);
    __m256 a00 = _mm256_mul_ps(_mm256_load_ps(O0 +  0), s0);
    __m256 a01 = _mm256_mul_ps(_mm256_load_ps(O0 +  8), s0);
    __m256 a02 = _mm256_mul_ps(_mm256_load_ps(O0 + 16), s0);
    __m256 a03 = _mm256_mul_ps(_mm256_load_ps(O0 + 24), s0);
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    if (NH == 2) {
        const __m256 s1 = _mm256_set1_ps(ms[1]);
        a10 = _mm256_mul_ps(_mm256_load_ps(O1 +  0), s1);
        a11 = _mm256_mul_ps(_mm256_load_ps(O1 +  8), s1);
        a12 = _mm256_mul_ps(_mm256_load_ps(O1 + 16), s1);
        a13 = _mm256_mul_ps(_mm256_load_ps(O1 + 24), s1);
    }
    for (int64_t k = 0; k < nk; ++k) {
        const float * v  = V + k*vs;
        const __m256  b0 = _mm256_broadcast_ss(P + k*hp);
        const __m256  v0 = _mm256_load_ps(v +  0);
        const __m256  v1 = _mm256_load_ps(v +  8);
        const __m256  v2 = _mm256_load_ps(v + 16);
        const __m256  v3 = _mm256_load_ps(v + 24);
        a00 = _mm256_add_ps(a00, _mm256_mul_ps(v0, b0));
        a01 = _mm256_add_ps(a01, _mm256_mul_ps(v1, b0));
        a02 = _mm256_add_ps(a02, _mm256_mul_ps(v2, b0));
        a03 = _mm256_add_ps(a03, _mm256_mul_ps(v3, b0));
        if (NH == 2) {
            const __m256 b1 = _mm256_broadcast_ss(P + k*hp + 1);
            a10 = _mm256_add_ps(a10, _mm256_mul_ps(v0, b1));
            a11 = _mm256_add_ps(a11, _mm256_mul_ps(v1, b1));
            a12 = _mm256_add_ps(a12, _mm256_mul_ps(v2, b1));
            a13 = _mm256_add_ps(a13, _mm256_mul_ps(v3, b1));
        }
    }
    _mm256_store_ps(O0 +  0, a00);
    _mm256_store_ps(O0 +  8, a01);
    _mm256_store_ps(O0 + 16, a02);
    _mm256_store_ps(O0 + 24, a03);
    if (NH == 2) {
        _mm256_store_ps(O1 +  0, a10);
        _mm256_store_ps(O1 +  8, a11);
        _mm256_store_ps(O1 + 16, a12);
        _mm256_store_ps(O1 + 24, a13);
    }
}

// Debug switches (task 046), all off in production: kq_mode reproduces main's KQ arithmetic step by
// step so that the per-node diff can be attributed (see ops.cpp for the env vars and the report).
enum ggml_fa_pf_kq_mode {
    GGML_FA_PF_KQ_F32  = 0, // production: fp32 Q against the dequantized K row
    GGML_FA_PF_KQ_Q8   = 1, // Q rounded to main's q8_0 grid, dot still fp32
    GGML_FA_PF_KQ_MAIN = 2, // additionally the dot is main's q8_0 x q8_0 vec_dot (bit-exact scores)
};

// main's ggml_vec_dot_t, so that a debug unit can call the per-row path's own dot
typedef void (*ggml_fa_pf_vec_dot_t)(int n, float * s, size_t bs, const void * vx, size_t bx,
                                     const void * vy, size_t by, int nrc);

// One work unit: one query row, nh (<= GGML_FA_PF_HMAX) query heads sharing one q8_0 K/V head.
struct ggml_fa_pf_unit {
    const float     * q;      // Q row of the first head (f32, dk values)
    size_t            q_hs;   // byte stride between heads' Q rows
    int64_t           nh;     // query heads in this unit, 1..GGML_FA_PF_HMAX
    int64_t           dk;     // K head size (multiple of 32)
    int64_t           dv;     // V head size (multiple of 32)
    const char      * k;      // K row 0 (q8_0)
    size_t            k_rs;   // byte stride between K rows
    const char      * v;      // V row 0 (q8_0); ignored when v_is_k
    size_t            v_rs;
    bool              v_is_k; // V row ic = first dv values of K row ic (MLA / DSV4.1 latent)
    const uint16_t  * mask;   // mask row (n_kv fp16 values), -inf (0xFC00) = not visible
    int64_t           n_kv;
    float             scale;  // KQ scale
    const float     * sinks;  // sinks of the first head (nh values) or nullptr
    float           * out;    // output row of the first head (dv floats)
    size_t            out_hs; // byte stride between heads' output rows
    // debug (task 046), all off in production: a unit that leaves them alone behaves exactly like
    // the production path, so callers (tests included) do not have to know about them
    const block_q8_0        * q8q     = nullptr; // main's quantized Q rows, nh rows of dk/32 blocks
    ggml_fa_pf_vec_dot_t      q8_dot  = nullptr; // main's q8_0 x q8_0 vec_dot
    int                       kq_mode = GGML_FA_PF_KQ_F32; // enum ggml_fa_pf_kq_mode
    float                     kq_pert = 0.0f;    // relative score perturbation (sensitivity control)
    float                     out_pert = 0.0f;   // zero-mean per-element output perturbation (noise floor)
};

// one q8_0 value of a quantized row (debug: main's Q after quantize_row_q8_0)
static inline float ggml_fa_pf_q8_get(const block_q8_0 * row, int64_t d) {
    const block_q8_0 * b = row + d/QK8_0;
    const uint16_t     h = *(const uint16_t *)(const void *) &b->d;
    return (float) b->qs[d % QK8_0] * ggml_fa_pf_f16(h);
}

static inline int64_t ggml_fa_pf_pad8(int64_t n) { return (n + 7) & ~(int64_t) 7; }

static inline float * ggml_fa_pf_align32(float * p) {
    return (float *) (((uintptr_t) p + 31) & ~(uintptr_t) 31);
}

// Walk the unmasked columns in ascending order. The visitor can stop when a list overflows.
template <typename Visit>
static inline bool ggml_fa_pf_walk_mask(const uint16_t * mask, int64_t n_kv, Visit visit) {
    const __m128i ninf = _mm_set1_epi16((short) 0xFC00);
    int64_t ic = 0;
    for (; ic + 8 <= n_kv; ic += 8) {
        const __m128i m8 = _mm_loadu_si128((const __m128i *) (mask + ic));
        unsigned vis = ~(unsigned) _mm_movemask_epi8(_mm_cmpeq_epi16(m8, ninf)) & 0xFFFFu;
        while (vis) {
            unsigned long bit;
#if defined(_MSC_VER)
            _BitScanForward(&bit, vis);
#else
            bit = (unsigned long) __builtin_ctz(vis);
#endif
            vis &= ~(3u << (bit & ~1u));
            if (!visit(ic + (bit >> 1))) {
                return false;
            }
        }
    }
    for (; ic < n_kv; ++ic) {
        if (mask[ic] != 0xFC00 && !visit(ic)) {
            return false;
        }
    }
    return true;
}

// A negative result means the hint was too small. The caller must scan the whole mask instead.
static inline int32_t ggml_fa_pf_collect_cols(
        const uint16_t * mask, int64_t n_kv, int32_t * cols, int32_t cap) {
    int32_t n = 0;
    const bool fits = ggml_fa_pf_walk_mask(mask, n_kv, [&](int64_t ic) {
        if (n == cap) {
            return false;
        }
        cols[n++] = (int32_t) ic;
        return true;
    });
    return fits ? n : -1;
}

static inline void ggml_fa_pf_run(
        const ggml_fa_pf_unit & u, float * wbuf, const int32_t * cols = nullptr, int32_t n_cols = 0) {
    const int64_t nh = u.nh;
    const int64_t hp = ggml_fa_pf_pad8(nh);
    const int64_t dk = u.dk;
    const int64_t dv = u.dv;
    const int64_t T  = GGML_FA_PF_TILE;

    float * QT   = ggml_fa_pf_align32(wbuf);
    float * O    = QT + dk*hp;
    float * Kt   = O  + nh*dv;
    float * Vt   = Kt + T*dk;
    float * Sc   = Vt + (u.v_is_k ? 0 : T*dv);
    float * M    = Sc + T*hp;
    float * L    = M  + hp;
    float * MS   = L  + hp;
    float * MV   = MS + hp;
    int32_t * ID = (int32_t *) (MV + T);

    // QT[d][h] = scale * Q[h][d], pad lanes 0 (debug: from main's quantized Q when u.q8q is set)
    if (u.q8q == nullptr) {
        for (int64_t d = 0; d < dk; ++d) {
            float * qt = QT + d*hp;
            for (int64_t h = 0; h < nh; ++h) {
                qt[h] = u.scale * ((const float *) ((const char *) u.q + h*u.q_hs))[d];
            }
            for (int64_t h = nh; h < hp; ++h) {
                qt[h] = 0.0f;
            }
        }
    } else {
        for (int64_t d = 0; d < dk; ++d) {
            float * qt = QT + d*hp;
            for (int64_t h = 0; h < nh; ++h) {
                qt[h] = u.scale * ggml_fa_pf_q8_get(u.q8q + h*(dk/QK8_0), d);
            }
            for (int64_t h = nh; h < hp; ++h) {
                qt[h] = 0.0f;
            }
        }
    }
    memset(O, 0, (size_t) (nh*dv)*sizeof(float));
    for (int64_t h = 0; h < hp; ++h) {
        M[h] = -INFINITY;
        L[h] = 0.0f;
    }

    const float * Vsrc = u.v_is_k ? Kt : Vt;
    const int64_t vs   = u.v_is_k ? dk : dv;

    int nt = 0;
    auto flush = [&]() {
        // pad the tile to whole KQ blocks with zero rows and a -inf mask
        const int ntp = (nt + GGML_FA_PF_KB - 1) / GGML_FA_PF_KB * GGML_FA_PF_KB;
        for (int i = 0; i < nt; ++i) {
            ggml_fa_pf_dequant_q8_0((const block_q8_0 *) (u.k + (size_t) ID[i]*u.k_rs), dk/QK8_0, Kt + i*dk);
            if (!u.v_is_k) {
                ggml_fa_pf_dequant_q8_0((const block_q8_0 *) (u.v + (size_t) ID[i]*u.v_rs), dv/QK8_0, Vt + i*dv);
            }
        }
        for (int i = nt; i < ntp; ++i) {
            memset(Kt + i*dk, 0, (size_t) dk*sizeof(float));
            if (!u.v_is_k) {
                memset(Vt + i*dv, 0, (size_t) dv*sizeof(float));
            }
            MV[i] = -INFINITY;
        }

        // scores
        if (u.kq_mode == GGML_FA_PF_KQ_MAIN) {
            // debug: main's per-(key, head) score, bit-exact: one q8_0 x q8_0 vec_dot and s = s*scale
            for (int k = 0; k < ntp; ++k) {
                float * sr = Sc + k*hp;
                for (int64_t h = 0; h < hp; ++h) {
                    float s = 0.0f;
                    if (k < nt && h < nh) {
                        u.q8_dot((int) dk, &s, 0, u.k + (size_t) ID[k]*u.k_rs, 0, u.q8q + h*(dk/QK8_0), 0, 1);
                        s *= u.scale;
                    }
                    sr[h] = s;
                }
            }
        } else {
            for (int kb = 0; kb < ntp; kb += GGML_FA_PF_KB) {
                int64_t h0 = 0;
                for (; h0 + 16 <= hp; h0 += 16) {
                    ggml_fa_pf_kq_block<2>(Kt + kb*dk, dk, QT + h0, hp, Sc + kb*hp + h0);
                }
                if (h0 < hp) {
                    ggml_fa_pf_kq_block<1>(Kt + kb*dk, dk, QT + h0, hp, Sc + kb*hp + h0);
                }
            }
            if (u.kq_pert != 0.0f) { // debug: model-sensitivity control, not a correctness mode
                const __m256 kp = _mm256_set1_ps(1.0f + u.kq_pert);
                for (int k = 0; k < ntp; ++k) {
                    for (int64_t h = 0; h < hp; h += 8) {
                        float * sr = Sc + k*hp + h;
                        _mm256_store_ps(sr, _mm256_mul_ps(_mm256_load_ps(sr), kp));
                    }
                }
            }
        }

        // online softmax over the tile, 8 heads per vector
        for (int64_t h0 = 0; h0 < hp; h0 += 8) {
            __m256 mx = _mm256_set1_ps(-INFINITY);
            for (int k = 0; k < ntp; ++k) {
                __m256 s = _mm256_add_ps(_mm256_load_ps(Sc + k*hp + h0), _mm256_set1_ps(MV[k]));
                _mm256_store_ps(Sc + k*hp + h0, s);
                mx = _mm256_max_ps(mx, s);
            }
            const __m256 mold = _mm256_load_ps(M + h0);
            const __m256 mnew = _mm256_max_ps(mold, mx);
            // For an empty lane both maxima are -inf. Subtract zero there so
            // the old sum and all tile scores receive zero weight.
            const __m256 empty = _mm256_cmp_ps(mnew, _mm256_set1_ps(-INFINITY), _CMP_EQ_OQ);
            const __m256 norm = _mm256_andnot_ps(empty, mnew);
            const __m256 ms   = ggml_fa_pf_expf8(_mm256_sub_ps(mold, norm)); // 0 on the first tile (mold = -inf)
            __m256 sum = _mm256_setzero_ps();
            for (int k = 0; k < ntp; ++k) {
                const __m256 p = ggml_fa_pf_expf8(_mm256_sub_ps(_mm256_load_ps(Sc + k*hp + h0), norm));
                _mm256_store_ps(Sc + k*hp + h0, p);
                sum = _mm256_add_ps(sum, p);
            }
            _mm256_store_ps(M  + h0, mnew);
            _mm256_store_ps(MS + h0, ms);
            _mm256_store_ps(L  + h0, _mm256_add_ps(_mm256_mul_ps(_mm256_load_ps(L + h0), ms), sum));
        }

        // O = O*ms + P V
        for (int64_t c = 0; c < dv; c += 32) {
            int64_t h = 0;
            for (; h + 2 <= nh; h += 2) {
                ggml_fa_pf_pv_block<2>(Sc + h, hp, ntp, Vsrc + c, vs, MS + h, O + h*dv + c, O + (h + 1)*dv + c);
            }
            if (h < nh) {
                ggml_fa_pf_pv_block<1>(Sc + h, hp, ntp, Vsrc + c, vs, MS + h, O + h*dv + c, nullptr);
            }
        }
        nt = 0;
    };

    const auto append = [&](int64_t ic) {
        ID[nt] = (int32_t) ic;
        MV[nt] = ggml_fa_pf_f16(u.mask[ic]);
        if (++nt == T) {
            flush();
        }
        return true;
    };
    if (cols) {
        for (int32_t i = 0; i < n_cols; ++i) {
            append(cols[i]);
        }
    } else {
        ggml_fa_pf_walk_mask(u.mask, u.n_kv, append);
    }
    if (nt > 0) {
        flush();
    }

    // sinks, then O / S
    for (int64_t h = 0; h < nh; ++h) {
        float * o = O + h*dv;
        float m = M[h];
        float l = L[h];
        if (u.sinks) {
            const float s = u.sinks[h];
            if (s > m) {
                const float ms = expf(m - s);
                for (int64_t i = 0; i < dv; ++i) {
                    o[i] *= ms;
                }
                l = l*ms + 1.0f;
            } else if (s != -INFINITY || m != -INFINITY) {
                l += expf(s - m);
            }
        }
        const float inv = l == 0.0f ? 0.0f : 1.0f/l;
        float * dst = (float *) ((char *) u.out + h*u.out_hs);
        const __m256 vinv = _mm256_set1_ps(inv);
        for (int64_t i = 0; i < dv; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_load_ps(o + i), vinv));
        }
        if (u.out_pert != 0.0f) {
            // debug (task 046): zero-mean relative perturbation of the same magnitude as the fp32
            // ordering noise between two equivalent kernels - measures what the model makes of it
            uint32_t hsh = (uint32_t) (((uintptr_t) u.out >> 5) + (uint32_t) h*(uint32_t) 2654435761u);
            for (int64_t i = 0; i < dv; ++i) {
                hsh = hsh*1664525u + 1013904223u;
                const float r = (float) (hsh >> 8)*(1.0f/8388608.0f) - 1.0f; // [-1, 1)
                dst[i] *= 1.0f + u.out_pert*r;
            }
        }
    }
}

#endif // __cplusplus && __AVX__
