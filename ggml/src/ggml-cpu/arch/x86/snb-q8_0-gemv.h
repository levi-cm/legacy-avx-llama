#pragma once

//
// SNB (Sandy Bridge) Q8_0 TG path: Q8_0_R4 repacked layout with fp32 block scales and a
// batch-1..4 GEMV kernel, plus a dequant-to-fp32 fallback for n > 4 columns.
//
// Design note: docs/research/kernel-q8_0-tg.md.  Task: docs/tasks/020-q8_0-tg-kernel.md.
//
// This header is self-contained (only <immintrin.h> + the repo's SNB fp16 converter) so that
// tests/test-q8-0-tg-snb.cpp compiles *the same* kernels the backend runs; the backend glue
// (buffer type, repack hook, threading) is in snb-q8_0.cpp.
//
// ---------------------------------------------------------------------------------------------
// Layout Q8_0_R4 (weights, repacked once at load, D4)
//
//   one group = 4 consecutive rows; k is split into Q8_0 blocks of 32 values
//
//   group bytes [ b * 128 ................. b * 128 + 127 ]  quants of block b
//                chunk j of block b (16 B, j = 0..7):
//                    [r0 k=4j+0..3][r1 k=4j+0..3][r2 k=4j+0..3][r3 k=4j+0..3]
//   group bytes [ nb*128 + b*8 ........... nb*128 + b*8 + 7  ]  scales of block b:
//                    4 x fp16, one per row (the GGUF block_q8_0.d values, unchanged)
//
//   group size = nb * 136 B = 34 B per 32 weights -> **byte-neutral** with block_q8_0 (protocol
//   item 6a: TG on the target is memory-bound, a layout may not add bytes per weight for
//   compute's sake). The fp16 scales are converted to fp32 in registers, once per 4-row block,
//   with ggml_snb_f16_to_f32_x4 -- no fp16 table lookup, no bytes.
//   Rows beyond `nrows` in the last group are zero-filled (they compute zeros and are dropped).
//
// The 4-byte interleave is what makes the kernel hadd-free: one pmaddwd result holds the partial
// dot product of *one k-range for the four rows in its four int32 lanes*, so a row never needs a
// horizontal add. 16 B of quants x 4 rows = 16 values of 4 rows -> 1 pmaddubsw + 1 pmaddwd.
//
// Activation layout Q8_0_A4 (one column = one token, built per matrix per token)
//
//   quants  nb * 128 B   chunk j of block b: [y4j, y4j+1, y4j+2, y4j+3] repeated 4x
//                        (the same 4 bytes in all four row slots -> see pmaddubsw below)
//   scales  nb * 4 B     one fp32 per block
//   column stride = align64(nb * 132)
//
// ---------------------------------------------------------------------------------------------
// Inner loop per (block, 4 rows, 1 column): 8 x 16 B of weights, 8 x 16 B of activation quants
//
//   fp16 d[4] -> fp32 (p1/p5) ggml_snb_f16_to_f32_x4, 4 row scales, ~16 instructions
//   pabsb  w          (p15)   |w|, unsigned operand of pmaddubsw
//   psignb y, w       (p15)   sign(w)*y, signed operand
//   pmaddubsw         (p0)    8 int16 pair sums = sums of 2 products each
//   pmaddwd ones      (p0)    4 int32 = sums of 4 products, one per row -> exact int32 block dot
//   paddd             (p15)   accumulate the 8 chunks in int32 (exact, no overflow: |sum| <= 5e5)
//   vcvtdq2ps         (p1)    exact: |sum| < 2^24
//   vmulps d[4rows]*dy (p0)   fp32 scale of the block, one multiply for all four rows
//   vaddps            (p1)    fp32 accumulator, one lane per row
//
// so 16 p0 uops (madd) + 2 p0 (vmulps) + ~19 loads + ~23 p15 + ~16 converter uops per 128 weights
// (32 weights x 4 rows) = 4.75 p0 per 32 weights, i.e. 6.7 weights/p0-cycle -- 5x the ~1.3
// weights/cycle/core that 30 GB/s/socket over 8 cores needs at 8.5 bpw (protocol 6a asks for
// >= 1.5x). The old one-row path needs 2 fp16 *table* lookups per block (256 KB LUT = one SNB
// core's L2); this layout replaces them with 1 register conversion per 4-row block.
//
// Only SNB-legal instructions: SSE2/SSSE3/SSE4.1 integer in 128-bit lanes, AVX1 256-bit float,
// no AVX2, no FMA, no F16C, no 256-bit integer ops.
//

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "simd-fp16-snb.h"   // ggml_snb_f16_to_f32_x4: the repo's bit-exact SNB fp16->fp32

#if defined(__AVX__) && !defined(__AVX2__)

#define SNB_Q8_0_QK      32    // values per Q8_0 block
#define SNB_Q8_0_ROWS     4    // rows per repacked group
#define SNB_Q8_0_QRUN    128   // bytes of quants per (block, group): 4 rows * 32 int8
#define SNB_Q8_0_SCALES    8   // bytes of scales per (block, group): 4 * fp16 (byte-neutral)
#define SNB_Q8_0_BLOCK   136   // SNB_Q8_0_QRUN + SNB_Q8_0_SCALES  (= 34 B per 32 weights)

// block_q8_0 (ggml-common.h) as this file needs it: ggml_half d + 32 int8. Checked against
// ggml-common.h in the test (sizeof + offsets).
struct snb_q8_0_block {
    uint16_t d;
    int8_t   qs[SNB_Q8_0_QK];
};
static_assert(sizeof(struct snb_q8_0_block) == 34, "block_q8_0 must be 2 + 32 bytes");

static inline int64_t snb_q8_0_nblocks(int64_t k) { return k / SNB_Q8_0_QK; }

// bytes per 4-row group
static inline size_t snb_q8_0_group_bytes(int64_t k) {
    return (size_t) snb_q8_0_nblocks(k) * SNB_Q8_0_BLOCK;
}

// bytes for `nrows` rows (rounded up to a multiple of 4)
static inline size_t snb_q8_0_tensor_bytes(int64_t k, int64_t nrows) {
    return (size_t) ((nrows + SNB_Q8_0_ROWS - 1) / SNB_Q8_0_ROWS) * snb_q8_0_group_bytes(k);
}

// bytes of one packed activation column (rounded to a 64-byte multiple)
static inline size_t snb_q8_0_act_col_bytes(int64_t k) {
    return (size_t) snb_q8_0_nblocks(k) * (SNB_Q8_0_QRUN + 4);
}
static inline size_t snb_q8_0_act_col_stride(int64_t k) {
    return (snb_q8_0_act_col_bytes(k) + 63u) & ~(size_t) 63u;
}
// per-thread temporary for quantizing one column before it is expanded into Q8_0_A4
static inline size_t snb_q8_0_act_scratch_bytes(int64_t k) {
    return ((size_t) snb_q8_0_nblocks(k) * sizeof(struct snb_q8_0_block) + 63u) & ~(size_t) 63u;
}

// ---------------------------------------------------------------------------------------------
// repack: plain block_q8_0 rows (each `ggml_row_size(Q8_0, k)` apart) -> Q8_0_R4
// ---------------------------------------------------------------------------------------------
static inline void snb_q8_0_repack(int64_t k, int64_t nrows, const void * src, void * dst) {
    const int64_t nb     = snb_q8_0_nblocks(k);
    const size_t  srow   = (size_t) nb * sizeof(struct snb_q8_0_block);
    const size_t  gbytes = snb_q8_0_group_bytes(k);
    const int64_t ng     = (nrows + SNB_Q8_0_ROWS - 1) / SNB_Q8_0_ROWS;

    const uint8_t * sbase = (const uint8_t *) src;
    uint8_t *       dbase = (uint8_t *)       dst;

    for (int64_t g = 0; g < ng; ++g) {
        uint8_t * gq = dbase + (size_t) g * gbytes;
        uint8_t * gs = gq + (size_t) nb * SNB_Q8_0_QRUN;

        for (int64_t b = 0; b < nb; ++b) {
            // the four fp16 deltas of the group go into the layout unchanged (byte-neutral); the
            // kernel converts them to fp32 in registers once per 4-row block
            uint16_t h4[4] = { 0, 0, 0, 0 };
            for (int r = 0; r < SNB_Q8_0_ROWS; ++r) {
                const int64_t row = SNB_Q8_0_ROWS * g + r;
                if (row >= nrows) {
                    break;
                }
                const struct snb_q8_0_block * s =
                    (const struct snb_q8_0_block *) (sbase + (size_t) row * srow);
                h4[r] = s[b].d;
            }
            memcpy(gs + 8 * b, h4, sizeof(h4));

            for (int r = 0; r < SNB_Q8_0_ROWS; ++r) {
                const int64_t row = SNB_Q8_0_ROWS * g + r;
                if (row >= nrows) {
                    for (int j = 0; j < 8; ++j) {              // padding row: zero quants
                        memset(gq + 128 * b + 16 * j + 4 * r, 0, 4);
                    }
                    continue;
                }
                const struct snb_q8_0_block * s =
                    (const struct snb_q8_0_block *) (sbase + (size_t) row * srow);
                for (int j = 0; j < 8; ++j) {
                    memcpy(gq + 128 * b + 16 * j + 4 * r, s[b].qs + 4 * j, 4);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// activation pack: one float column -> Q8_0_A4.  `scratch` is snb_q8_0_act_scratch_bytes(k).
// The int8 quants are produced by the regular Q8_0 `from_float` (so they are bit-identical to
// the baseline path); only the scale is kept as fp32 instead of fp16.
// ---------------------------------------------------------------------------------------------
typedef void (*snb_q8_0_from_float_t)(const float * x, void * vy, int64_t k);

// Expand a range of ordinary Q8_0 blocks into a full activation column. Its
// scales follow all the quants, so the full row width is required.
static inline void snb_q8_0_expand_act(int64_t k, const struct snb_q8_0_block * tmp, void * dst,
                                      int64_t b0, int64_t b1) {
    const int64_t nb  = snb_q8_0_nblocks(k);
    uint8_t *     dq  = (uint8_t *) dst;                          // nb * 128 B
    float *       ds  = (float *)   (dq + (size_t) nb * SNB_Q8_0_QRUN);  // nb * 4 B

    for (int64_t b = b0; b < b1; ++b) {
        // one fp32 scale per block per column (activation side: scratch, no weight bytes)
        float d4[4];
        _mm_storeu_ps(d4, ggml_snb_f16_to_f32_x4(&tmp[b - b0].d));
        ds[b] = d4[0];
        for (int j = 0; j < 8; ++j) {
            int32_t v;
            memcpy(&v, tmp[b - b0].qs + 4 * j, 4);
            const __m128i q = _mm_set1_epi32(v);   // same 4 values in all four row slots
            _mm_storeu_si128((__m128i *) (dq + (size_t) b * SNB_Q8_0_QRUN + 16 * j), q);
        }
    }
}

static inline void snb_q8_0_pack_act(int64_t k, const float * x, void * dst, void * scratch,
                                     snb_q8_0_from_float_t from_float) {
    struct snb_q8_0_block * tmp = (struct snb_q8_0_block *) scratch;
    from_float(x, tmp, k);
    snb_q8_0_expand_act(k, tmp, dst, 0, snb_q8_0_nblocks(k));
}

// ---------------------------------------------------------------------------------------------
// GEMV: rows [g0, g1) (g0, g1 multiples of 4 except g1 == nrows), 1..NCOLS activation columns.
// act[c] points at a Q8_0_A4 column, act_col is its stride, dst_col the dst column stride (floats).
// ---------------------------------------------------------------------------------------------
template <int NCOLS>
static inline void snb_q8_0_gemv_impl(int64_t k, int64_t nrows,
                                      const uint8_t * w, const uint8_t * act, size_t act_col,
                                      float * dst, size_t dst_col, int64_t g0, int64_t g1) {
    const int64_t nb     = snb_q8_0_nblocks(k);
    const size_t  gbytes = snb_q8_0_group_bytes(k);
    const __m128i ones   = _mm_set1_epi16(1);

    for (int64_t g = g0; g < g1; g += SNB_Q8_0_ROWS) {
        const uint8_t * gq = w + (size_t) (g / SNB_Q8_0_ROWS) * gbytes;
        const uint8_t * gs = gq + (size_t) nb * SNB_Q8_0_QRUN;   // 4 x fp16 per block

        __m128 acc[NCOLS];
        for (int c = 0; c < NCOLS; ++c) {
            acc[c] = _mm_setzero_ps();
        }

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * xq = gq + (size_t) b * SNB_Q8_0_QRUN;
            // 4 fp16 block scales (rows 0..3) -> 4 fp32, in registers (no table, no bytes)
            const __m128    dg = ggml_snb_f16_to_f32_x4(gs + 8 * b);

            _mm_prefetch((const char *) (xq + 2048), _MM_HINT_T0);

            __m128i xv[8];
            for (int j = 0; j < 8; ++j) {
                xv[j] = _mm_loadu_si128((const __m128i *) (xq + 16 * j));
            }

            for (int c = 0; c < NCOLS; ++c) {
                const uint8_t * ac = act + (size_t) c * act_col;
                const uint8_t * yq = ac + (size_t) b * SNB_Q8_0_QRUN;
                const float   * yd = (const float *) (ac + (size_t) nb * SNB_Q8_0_QRUN) + b;
                const __m128    d  = _mm_mul_ps(dg, _mm_broadcast_ss(yd));

                __m128i isum = _mm_setzero_si128();
                for (int j = 0; j < 8; j += 2) {
                    const __m128i y0 = _mm_loadu_si128((const __m128i *) (yq + 16 * (j + 0)));
                    const __m128i y1 = _mm_loadu_si128((const __m128i *) (yq + 16 * (j + 1)));
                    __m128i s0 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(xv[j + 0]), _mm_sign_epi8(y0, xv[j + 0])), ones);
                    __m128i s1 = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(xv[j + 1]), _mm_sign_epi8(y1, xv[j + 1])), ones);
                    isum = _mm_add_epi32(isum, _mm_add_epi32(s0, s1));
                }
                acc[c] = _mm_add_ps(acc[c], _mm_mul_ps(_mm_cvtepi32_ps(isum), d));
            }
        }

        const int64_t nr = (nrows - g < SNB_Q8_0_ROWS) ? (nrows - g) : SNB_Q8_0_ROWS;
        for (int c = 0; c < NCOLS; ++c) {
            float * out = dst + (size_t) c * dst_col + g;
            if (nr == SNB_Q8_0_ROWS) {
                _mm_storeu_ps(out, acc[c]);
            } else {
                float t[SNB_Q8_0_ROWS];
                _mm_storeu_ps(t, acc[c]);
                for (int64_t i = 0; i < nr; ++i) {
                    out[i] = t[i];
                }
            }
        }
    }
}

// ncols <= 4 entry point (the batch-1..3 TG case); ncols > 4 is the pp fallback below.
static inline void snb_q8_0_gemv(int64_t k, int64_t nrows, int ncols,
                                 const uint8_t * w, const uint8_t * act, size_t act_col,
                                 float * dst, size_t dst_col, int64_t g0, int64_t g1) {
    switch (ncols) {
        case 1: snb_q8_0_gemv_impl<1>(k, nrows, w, act, act_col, dst, dst_col, g0, g1); break;
        case 2: snb_q8_0_gemv_impl<2>(k, nrows, w, act, act_col, dst, dst_col, g0, g1); break;
        case 3: snb_q8_0_gemv_impl<3>(k, nrows, w, act, act_col, dst, dst_col, g0, g1); break;
        case 4: snb_q8_0_gemv_impl<4>(k, nrows, w, act, act_col, dst, dst_col, g0, g1); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------------------------
// n > 4 (PP): the same int8 arithmetic, one column at a time, with the row group's weights staying
// in L1 for the whole column sweep. The weights are read once from DRAM (first column) and
// nb*144 B per group is reused from L1 for every further column, and the activations are the same
// Q8_0_A4 pack as the GEMV -> PP numerics equal the baseline vec_dot path (int8 x int8 with the
// same per-block scales), it just accumulates the block sum in one int32 instead of four.
// ---------------------------------------------------------------------------------------------
static inline void snb_q8_0_gemm_q8(int64_t k, int64_t nrows, int64_t ncols,
                                    const uint8_t * w, const uint8_t * act, size_t act_col,
                                    float * dst, size_t dst_col, int64_t g0, int64_t g1) {
    const int64_t nb     = snb_q8_0_nblocks(k);
    const size_t  gbytes = snb_q8_0_group_bytes(k);
    const __m128i ones   = _mm_set1_epi16(1);

    for (int64_t g = g0; g < g1; g += SNB_Q8_0_ROWS) {
        const uint8_t * gq = w + (size_t) (g / SNB_Q8_0_ROWS) * gbytes;
        const uint8_t * gs = gq + (size_t) nb * SNB_Q8_0_QRUN;   // 4 x fp16 per block
        const int64_t   nr = (nrows - g < SNB_Q8_0_ROWS) ? (nrows - g) : SNB_Q8_0_ROWS;

        for (int64_t c = 0; c < ncols; ++c) {
            const uint8_t * aq = act + (size_t) c * act_col;
            const float   * ad = (const float *) (aq + (size_t) nb * SNB_Q8_0_QRUN);
            __m128 acc = _mm_setzero_ps();

            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t * xb = gq + (size_t) b * SNB_Q8_0_QRUN;
                const uint8_t * yb = aq + (size_t) b * SNB_Q8_0_QRUN;

                _mm_prefetch((const char *) (xb + 2048), _MM_HINT_T0);

                __m128i isum = _mm_setzero_si128();
                for (int j = 0; j < 8; ++j) {
                    const __m128i xv = _mm_loadu_si128((const __m128i *) (xb + 16 * j));
                    const __m128i yv = _mm_loadu_si128((const __m128i *) (yb + 16 * j));
                    isum = _mm_add_epi32(isum, _mm_madd_epi16(
                                _mm_maddubs_epi16(_mm_abs_epi8(xv), _mm_sign_epi8(yv, xv)), ones));
                }
                const __m128 d = _mm_mul_ps(ggml_snb_f16_to_f32_x4(gs + 8 * b), _mm_broadcast_ss(ad + b));
                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(isum), d));
            }

            float * out = dst + (size_t) c * dst_col + g;
            if (nr == SNB_Q8_0_ROWS) {
                _mm_storeu_ps(out, acc);
            } else {
                float t[SNB_Q8_0_ROWS];
                _mm_storeu_ps(t, acc);
                for (int64_t i = 0; i < nr; ++i) {
                    out[i] = t[i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GET_ROWS on a repacked tensor (cold path). Needed because llama.cpp *shares* one tensor between
// the token embedding (GET_ROWS) and the output projection (MUL_MAT) when the model ties them, so
// the same repacked tensor is read by both ops. Dequantizes exactly like dequantize_row_q8_0
// (q * (float) fp16 d), i.e. bit-identical to the plain path.
// ---------------------------------------------------------------------------------------------
static inline void snb_q8_0_dequant_row(int64_t k, const uint8_t * w, int64_t row, float * out) {
    const int64_t nb   = snb_q8_0_nblocks(k);
    const uint8_t * gq = w + (size_t) (row / SNB_Q8_0_ROWS) * snb_q8_0_group_bytes(k);
    const uint8_t * gs = gq + (size_t) nb * SNB_Q8_0_QRUN;
    const int       lane = (int) (row % SNB_Q8_0_ROWS);

    for (int64_t b = 0; b < nb; ++b) {
        float d4[SNB_Q8_0_ROWS];
        _mm_storeu_ps(d4, ggml_snb_f16_to_f32_x4(gs + 8 * b));
        const __m128 d = _mm_set1_ps(d4[lane]);
        for (int j = 0; j < 8; ++j) {
            int32_t v;
            memcpy(&v, gq + (size_t) b * SNB_Q8_0_QRUN + 16 * j + 4 * lane, 4);
            const __m128i q = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(v));
            _mm_storeu_ps(out + 32 * b + 4 * j, _mm_mul_ps(_mm_cvtepi32_ps(q), d));
        }
    }
}

#endif // __AVX__ && !__AVX2__
