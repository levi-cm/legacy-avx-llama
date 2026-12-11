#pragma once

//
// Q8_0 flash-attention decode "heads as columns" inner kernels (task 026).
//
// Decode on a quantized KV cache runs ggml_compute_forward_flash_attn_ext_f16_one_chunk per
// (query row, head): each head reads its K/V rows itself, dequantizes V with the type's to_float
// (the scalar ggml-quants.c loop in this tree) into a scratch F32 row and then calls
// ggml_vec_mad_f32 over it - two passes over DV floats per head. For MLA / latent-KV models
// (GLM-5.3, DSV4.1: one 512-d latent KV head shared by 64 query heads; ik-llamacpp-cpu.md
// sec. 3.4 and sec. 5.5) every head walks the *same* K/V rows, so a row and its fp16 block
// scales are read and converted once per head, 64 times in total, and the MACs:bytes ratio of
// the op collapses.
//
// These kernels process all query heads that share a K/V row together:
//   * one q8_0 row against H quantized Q rows -> H scores. q8 x q8 needs one pmaddwd per
//     pmaddubsw (int16 headroom), i.e. ~7 MAC/cycle on SNB, which is the floor for 8-bit
//     weights there (ik-llamacpp-cpu.md sec. 4).
//   * one q8_0 V row -> H accumulators: the row block is dequantized once into registers and
//     multiplied into each accumulator, so there is no F32 scratch row, no second pass, and the
//     dequantization is amortized over H heads.
//   * the fp16 block scales are converted to fp32 with the SNB converter of simd-fp16-snb.h
//     (task 004) instead of one lookup in the 256 KB ggml_table_f32_f16 per block.
//
// Only SNB-legal instructions are used: SSE2..SSE4.1 integer in 128-bit lanes and AVX1 float,
// no FMA, no F16C, no AVX2. The online softmax itself stays in the caller (ops.cpp) and is
// unchanged; task 041 adds the log-sum-exp merge of the per-KV-chunk partials here
// (ggml_fa_q8_0_hc_merge_state), which is what lets the KV range be split over threads.
// tests/test-fa-q8_0-hc.cpp checks every kernel here against a scalar reference for block counts
// 1..18, 1..8 shared heads, 1..4 query rows and 1..8 KV chunks (incl. fully masked ones).

#if !defined(GGML_COMMON_DECL)
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#endif

#include "common.h"          // GGML_FA_HC_PARTIAL_HDR: the partial layout this header expects
#include "simd-fp16-snb.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX__)

// sign-extend four int8 values loaded from unaligned memory into four int32 (one pmovsxbd with a
// memory operand, so no shift of a wider load - a vector shift is p0-only on SNB)
static inline __m128i ggml_fa_cvtepi8x4(const int8_t * p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return _mm_cvtepi8_epi32(_mm_cvtsi32_si128(v));
}

// |x| * sign(y, x): the sign trick for a signed-by-signed int8 dot, one maddubs per 16 values
// (the same helper as mul_add_epi8_sse in arch/x86/quants.c, which is local to that file)
static inline __m128i ggml_fa_mul_add_epi8(const __m128i x, const __m128i y) {
    return _mm_maddubs_epi16(_mm_sign_epi8(x, x), _mm_sign_epi8(y, x));
}

// two 32-value blocks of x against the same of y -> [block b sum in lanes 0-3 | block b+1 in 4-7]
static inline __m256 ggml_fa_q8_0_dot_2x32(const __m128i x0, const __m128i x1, const __m128i x2, const __m128i x3,
                                           const __m128i y0, const __m128i y1, const __m128i y2, const __m128i y3) {
    const __m128i one = _mm_set1_epi16(1);
    const __m128i s0  = _mm_add_epi32(_mm_madd_epi16(ggml_fa_mul_add_epi8(x0, y0), one),
                                      _mm_madd_epi16(ggml_fa_mul_add_epi8(x1, y1), one));
    const __m128i s1  = _mm_add_epi32(_mm_madd_epi16(ggml_fa_mul_add_epi8(x2, y2), one),
                                      _mm_madd_epi16(ggml_fa_mul_add_epi8(x3, y3), one));
    return _mm256_cvtepi32_ps(_mm256_set_m128i(s1, s0));
}

static inline float ggml_fa_hsum_f32x8(const __m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

static inline float ggml_fa_hsum_f32x4(const __m128 x) {
    __m128 r = _mm_add_ps(x, _mm_movehl_ps(x, x));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// fp16 block scales of a q8_0 row -> fp32, gathered and converted with the SNB converter: the
// same numbers as GGML_CPU_FP16_TO_FP32 (the table is filled from the same function), but no
// 256 KB working set and no table load per block
static inline void ggml_fa_q8_0_row_scales(const block_q8_0 * row, int64_t nb, float * out) {
    int64_t ib = 0;
    for (; ib + 8 <= nb; ib += 8) {
        uint16_t tmp[8];
        for (int j = 0; j < 8; ++j) {
            tmp[j] = row[ib + j].d;
        }
        _mm256_storeu_ps(out + ib, ggml_snb_f16_to_f32_x8(tmp));
    }
    for (; ib < nb; ib += 4) {
        // tail (nb % 8 in 1..7, or the whole row for DV = 32): one padded 4-lane group
        uint16_t tmp[4] = { 0, 0, 0, 0 };
        const int64_t n4 = nb - ib < 4 ? nb - ib : 4;
        for (int64_t j = 0; j < n4; ++j) {
            tmp[j] = row[ib + j].d;
        }
        float f[4];
        _mm_storeu_ps(f, ggml_snb_f16_to_f32_x4(tmp));
        for (int64_t j = 0; j < n4; ++j) {
            out[ib + j] = f[j];
        }
    }
}

// one q8_0 K row (nb blocks) against H q8_0 query rows -> H scores: the block dot products are
// int32, the fp16-derived scale product is applied in fp32 per block
template <int H>
static inline void ggml_fa_q8_0_kq_hc(int64_t nb, const block_q8_0 * k, const float * dk,
                                      const block_q8_0 * qp, const float * dq, float * out) {
    __m256 acc[H];
    for (int h = 0; h < H; ++h) {
        acc[h] = _mm256_setzero_ps();
    }

    int64_t ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i k0 = _mm_loadu_si128((const __m128i *) (k[ib + 0].qs +  0));
        const __m128i k1 = _mm_loadu_si128((const __m128i *) (k[ib + 0].qs + 16));
        const __m128i k2 = _mm_loadu_si128((const __m128i *) (k[ib + 1].qs +  0));
        const __m128i k3 = _mm_loadu_si128((const __m128i *) (k[ib + 1].qs + 16));
        for (int h = 0; h < H; ++h) {
            const block_q8_0 * q = qp + h*nb;
            const __m128i y0 = _mm_loadu_si128((const __m128i *) (q[ib + 0].qs +  0));
            const __m128i y1 = _mm_loadu_si128((const __m128i *) (q[ib + 0].qs + 16));
            const __m128i y2 = _mm_loadu_si128((const __m128i *) (q[ib + 1].qs +  0));
            const __m128i y3 = _mm_loadu_si128((const __m128i *) (q[ib + 1].qs + 16));

            const __m256 p = ggml_fa_q8_0_dot_2x32(k0, k1, k2, k3, y0, y1, y2, y3);
            const __m256 d = _mm256_set_m128(_mm_set1_ps(dk[ib + 1]*dq[h*nb + ib + 1]),
                                             _mm_set1_ps(dk[ib + 0]*dq[h*nb + ib + 0]));
            acc[h] = _mm256_add_ps(_mm256_mul_ps(d, p), acc[h]);
        }
    }
    if (ib < nb) {
        const __m128i k0 = _mm_loadu_si128((const __m128i *) (k[ib].qs +  0));
        const __m128i k1 = _mm_loadu_si128((const __m128i *) (k[ib].qs + 16));
        const __m128i one = _mm_set1_epi16(1);
        for (int h = 0; h < H; ++h) {
            const block_q8_0 * q = qp + h*nb;
            const __m128i y0 = _mm_loadu_si128((const __m128i *) (q[ib].qs +  0));
            const __m128i y1 = _mm_loadu_si128((const __m128i *) (q[ib].qs + 16));
            const __m128i s  = _mm_add_epi32(_mm_madd_epi16(ggml_fa_mul_add_epi8(k0, y0), one),
                                             _mm_madd_epi16(ggml_fa_mul_add_epi8(k1, y1), one));
            // low half only, the high half is zero for the final horizontal sum
            const __m256 p = _mm256_cvtepi32_ps(_mm256_set_m128i(_mm_setzero_si128(), s));
            acc[h] = _mm256_add_ps(acc[h], _mm256_mul_ps(_mm256_set1_ps(dk[ib]*dq[h*nb + ib]), p));
        }
    }

    for (int h = 0; h < H; ++h) {
        out[h] = ggml_fa_hsum_f32x8(acc[h]);
    }
}

// one q8_0 V row (nb blocks) dequantized once per block into registers and multiplied into the
// accumulators: y[t][d] += w[t] * dequant(V)[d], element-wise in the same order as
// ggml_vec_mad_f32 over the dequantized row would do it. The state index of a (query row, head)
// pair is t = i_q1*n_h + i_h, only the first H heads of every query row are processed, and
// every accumulator is `stride` floats long.
template <int H>
static inline void ggml_fa_q8_0_vmad_hc(int64_t nb, int n_q, int n_h, int64_t stride,
                                        const block_q8_0 * v, const float * dv,
                                        const __m256 * wv, float * y) {
    for (int64_t ib = 0; ib < nb; ++ib) {
        const int8_t * qs = v[ib].qs;
        const __m256   d  = _mm256_set1_ps(dv[ib]);

        // 32 int8 -> 4 x 8 fp32, sign extended with pmovsxbd from memory (SSE4.1) and scaled by the
        // block scale; no shift of a wider load, and the dequantized block is shared by H heads
        const __m256 v0 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(
            _mm256_set_m128i(ggml_fa_cvtepi8x4(qs +  4), ggml_fa_cvtepi8x4(qs +  0))));
        const __m256 v1 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(
            _mm256_set_m128i(ggml_fa_cvtepi8x4(qs + 12), ggml_fa_cvtepi8x4(qs +  8))));
        const __m256 v2 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(
            _mm256_set_m128i(ggml_fa_cvtepi8x4(qs + 20), ggml_fa_cvtepi8x4(qs + 16))));
        const __m256 v3 = _mm256_mul_ps(d, _mm256_cvtepi32_ps(
            _mm256_set_m128i(ggml_fa_cvtepi8x4(qs + 28), ggml_fa_cvtepi8x4(qs + 24))));

        float * yb = y + ib*QK8_0;
        for (int i_q1 = 0; i_q1 < n_q; ++i_q1) {
            const __m256 * wq = wv + i_q1*n_h;
            for (int i_h = 0; i_h < H; ++i_h, yb += stride) {
                // the accumulators are 32-byte aligned (the caller aligns the scratch), so these are
                // plain 256-bit loads/stores: a load is one uop, a store two (the SNB store port
                // is 128 bits wide), which is the floor for keeping DV floats out of registers
                const __m256 w = wq[i_h];
                const __m256 a0 = _mm256_add_ps(_mm256_mul_ps(w, v0), *(const __m256 *) (yb +  0));
                const __m256 a1 = _mm256_add_ps(_mm256_mul_ps(w, v1), *(const __m256 *) (yb +  8));
                const __m256 a2 = _mm256_add_ps(_mm256_mul_ps(w, v2), *(const __m256 *) (yb + 16));
                const __m256 a3 = _mm256_add_ps(_mm256_mul_ps(w, v3), *(const __m256 *) (yb + 24));
                *(__m256 *) (yb +  0) = a0;
                *(__m256 *) (yb +  8) = a1;
                *(__m256 *) (yb + 16) = a2;
                *(__m256 *) (yb + 24) = a3;
            }
            // skip the heads of this query row that are not part of this (partial) head block
            yb += (int64_t) (n_h - H)*stride;
        }
    }
}

// Combine the per-KV-chunk online-softmax partials of one (query row, head) into one result (task
// 041): partials[c] holds [M_c, S_c, 8-2 pad, VKQ_c[DV]] for chunk c, `stride` floats apart, oldest
// chunk first. The 8-float header keeps the VKQ block 32-byte aligned so the loop below is one
// 256-bit load + one 256-bit store per 8 floats. This is the log-sum-exp merge of the f16/f32 split
// path in ops.cpp (ggml_flash_attn_ext_reduce_partials), vectorized: the same arithmetic, one
// 8-float group at a time, and it leaves VKQ unnormalized (the caller scales by 1/S and writes the
// row).
//
// A chunk with S == 0 is skipped. That is not just a shortcut: it is what makes the result
// independent of how many *trailing* chunks are empty, i.e. of the K/V tensor length beyond the
// unmasked columns, which is the batch-invariance contract of task 027/031 (a verification batch's
// K/V tensor is longer than the n = 1 reference's). For the first contributing chunk the merge is
// exactly `VKQ = 0*0 + VKQ_c*1`, i.e. n_chunks == 1 reproduces the single-pass accumulator bit for
// bit.
static inline void ggml_fa_q8_0_hc_merge_state(int64_t nb_v, int64_t n_chunks, const float * partials,
                                               int64_t stride, float * VKQ, float * M, float * S) {
    const int64_t DV = nb_v*QK8_0;

    memset(VKQ, 0, DV*sizeof(float));

    float m = -INFINITY;
    float s = 0.0f;

    for (int64_t c = 0; c < n_chunks; ++c) {
        const float * p = partials + c*stride;

        if (p[1] == 0.0f) {
            continue;
        }

        // same as fmaxf() + two expf(), and the same weights the scalar path uses
        const float mn = fmaxf(m, p[0]);
        const float so = expf(m - mn);
        const float sn = expf(p[0] - mn);
        const __m256 vso = _mm256_set1_ps(so);
        const __m256 vsn = _mm256_set1_ps(sn);

        const float * pc = p + GGML_FA_HC_PARTIAL_HDR;
        for (int64_t d = 0; d < DV; d += 8) {
            const __m256 a = _mm256_mul_ps(*(const __m256 *) (VKQ + d), vso);
            const __m256 b = _mm256_mul_ps(*(const __m256 *) (pc  + d), vsn);
            *(__m256 *) (VKQ + d) = _mm256_add_ps(a, b);
        }

        s = s*so + p[1]*sn;
        m = mn;
    }

    *M = m;
    *S = s;
}

#endif // __AVX__