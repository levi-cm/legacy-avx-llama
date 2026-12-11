#pragma once

//
// SNB (Sandy Bridge) Q8_0 path: Q8_0_R4 repacked layout (byte-neutral, fp16 block scales converted
// in registers), a batch-1..4 GEMV kernel for token generation, a per-column loop for 5..16
// columns (speculative-decoding verification batches) and a 4-column GEMM for n > 16 (PP).
//
// Design notes: docs/research/kernel-q8_0-tg.md (layout + GEMV, task 020) and
// docs/research/kernel-q8_0-pp-gemm.md (PP GEMM, task 043).  Tasks:
// docs/tasks/020-q8_0-tg-kernel.md, docs/tasks/043-q8_0-pp-gemm.md.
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
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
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

static inline void snb_q8_0_pack_act(int64_t k, const float * x, void * dst, void * scratch,
                                     snb_q8_0_from_float_t from_float) {
    const int64_t nb  = snb_q8_0_nblocks(k);
    uint8_t *     dq  = (uint8_t *) dst;                          // nb * 128 B
    float *       ds  = (float *)   (dq + (size_t) nb * SNB_Q8_0_QRUN);  // nb * 4 B

    struct snb_q8_0_block * tmp = (struct snb_q8_0_block *) scratch;
    from_float(x, tmp, k);

    for (int64_t b = 0; b < nb; ++b) {
        // one fp32 scale per block per column (activation side: scratch, no weight bytes)
        float d4[4];
        _mm_storeu_ps(d4, ggml_snb_f16_to_f32_x4(&tmp[b].d));
        ds[b] = d4[0];
        for (int j = 0; j < 8; ++j) {
            int32_t v;
            memcpy(&v, tmp[b].qs + 4 * j, 4);
            const __m128i q = _mm_set1_epi32(v);   // same 4 values in all four row slots
            _mm_storeu_si128((__m128i *) (dq + (size_t) b * SNB_Q8_0_QRUN + 16 * j), q);
        }
    }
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
// n > GGML_CPU_BATCH_INVARIANT_N (PP): 4-column GEMM on the same Q8_0_R4 weights and Q8_0_A4
// activations. Task docs/tasks/043-q8_0-pp-gemm.md, numbers docs/research/kernel-q8_0-pp-gemm.md.
//
// Why a GEMM instead of more columns in the loop above: one weight block (128 B of quants) is
// decoded once per row group and then reused by SNB_Q8_0_GEMM_COLS columns, so the weight loads and
// `pabsb` (the |w| operand pmaddubsw needs) are paid once per 4 columns instead of once per column,
// and four columns share two 256-bit fp32 accumulators (lanes 0-3 = column 2cp, lanes 4-7 = column
// 2cp+1), which is what keeps the float epilogue at half a p0 uop per column. Every (row, column)
// dot is still accumulated over the k blocks in ascending order with one multiply per block, so the
// result is **bit-identical to the GEMV** - PP and decode differ in speed only, and dispatch at
// GGML_CPU_BATCH_INVARIANT_N stays a pure speed decision (tests/test-q8-0-tg-snb.cpp checks it).
//
// p0 budget per 128 weights x column (pmaddubsw/pmaddwd/vmulps are p0-only and SNB issues 1 uop on
// p0 per cycle, so p0 is the number that matters):
//
//   8 pmaddubsw   16 u8*s8 MAC each = 128 MAC                             8
//   8 pmaddwd     widen int16 -> int32, one lane per row                  8
//   1 vmulps      dx*dy of the block        (1 per 2 columns, 256-bit)  0.5
//   1 vmulps      int32 sum * (dx*dy)       (1 per 2 columns, 256-bit)  0.5
//                                                                     -----
//                                                                      17.0
//
// 128 MAC / 17 p0 cycles = 7.5 MAC/cycle; uiCA 6ebeeab -arch SNB measures 68.50 cycles per
// 512 MAC (4 columns x 128) = 17.13 per 128 MAC, against 26.57 for the per-column loop this
// replaces (4.82 MAC/cycle, docs/tasks/020) and 31.00 for llamafile's tinyBLAS Q8_0 GEMM in the
// same build (4.13 MAC/cycle) - 1.55x and 1.81x. p0 is what binds:
// the loop's p15 ports carry 18 uops (8 pabsb + 8 psignb + 7 paddd, 9 cycles), p1 carries 1 and the
// body is 48 instructions per 128 MAC, all under 17 cycles. The int8 MACs alone are 16 p0 uops
// (8.0 MAC/cycle); the exact per-block fp32 weight scale is the last 1 p0. Going past 8.0 needs
// either int16 chaining of two pmaddubsw (impossible: Q8_0 blocks always contain a 127, and
// 4*127*127 overflows int16, so the block dot would stop being exact) or chaining at 6 bits
// (lossy activation quantizer), or the fp32 weight scale moved into the layout (bytes rule 6a).
// Dropping the chunks that follow the pmaddwd box onto p15 instead (pmovsxwd + paddd) was written
// and measured: 85.5 cycles per 512 MAC, i.e. worse - SNB's 16 B/cycle predecoder and p15 saturate
// before p0 falls below 16, the same conclusion as docs/research/kernel-mxfp4-pp.md section 2.1.
//
// Cache blocking: a row tile of ~128 KB of weights stays in L2 while the 4-column chunks pass over
// it, so the weights are read from DRAM once and the activation slice is re-read once per row tile
// (the same structure as the MXFP4 PP GEMM, task 030 section 3). The per-block scales are converted
// once per row tile into a per-thread scratch instead of once per (block, column chunk).
// ---------------------------------------------------------------------------------------------

// Columns per GEMM pass (two 256-bit FP32 accumulators).
#define SNB_Q8_0_GEMM_COLS       4
// weight bytes of one row tile that should stay in L2 while the column chunks pass over it
#define SNB_Q8_0_GEMM_TILE_BYTES (128 * 1024)
// cap of the per-thread row-tile scale scratch
#define SNB_Q8_0_GEMM_SCALE_CAP  (32 * 1024)

#if defined(__GNUC__) && !defined(__clang__)
#define SNB_Q8_0_GEMM_UNROLL _Pragma("GCC unroll 4")   // GCC -O2 does not unroll the four chunk pairs by itself
#elif defined(__clang__)
#define SNB_Q8_0_GEMM_UNROLL _Pragma("GCC unroll 8")
#else
#define SNB_Q8_0_GEMM_UNROLL
#endif

// The row-group kernel is kept out of line on purpose: inlined into the row-tile/column driver the
// compiler adds the driver's loop bookkeeping (~10 instructions, longer encodings) to the body and
// SNB's 16 B/cycle predecoder then ties with p0 (72.75 instead of 68.50 cycles per 512 MAC by uiCA).
// One call per (row group, 4 columns) over nb blocks costs nothing.
#if defined(_MSC_VER) && !defined(__clang__)
#define SNB_Q8_0_GEMM_NOINLINE __declspec(noinline)
#else
#define SNB_Q8_0_GEMM_NOINLINE __attribute__((__noinline__))
#endif

// First column count that takes the PP GEMM. Everything below stays on the per-column path so that
// a speculative-decoding verification batch (n <= GGML_CPU_BATCH_INVARIANT_N, task 031/#27) is
// bit-identical to n = 1 decode; snb-q8_0.cpp static_asserts the two agree.
#define SNB_Q8_0_PP_GEMM_MIN_COLS 17

// A/B switch for the target: GGML_CPU_SNB_Q8_0_GEMM=0 keeps PP on the per-column path.
static inline bool snb_q8_0_gemm_enabled(void) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CPU_SNB_Q8_0_GEMM");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// Number of complete four-row groups per tile, bounded by the L2 weight and scale budgets.
// A single group is the minimum even when k is too large for the budgets.
static inline int64_t snb_q8_0_gemm_tile_groups(int64_t k) {
    int64_t tg = (int64_t) (SNB_Q8_0_GEMM_TILE_BYTES / snb_q8_0_group_bytes(k));
    const int64_t scale_per_group = snb_q8_0_nblocks(k) * 8 * (int64_t) sizeof(float);
    const int64_t scale_limit     = (int64_t) (SNB_Q8_0_GEMM_SCALE_CAP / (size_t) scale_per_group);
    if (tg > scale_limit) {
        tg = scale_limit;
    }
    if (tg < 1) {
        tg = 1;
    }
    if (tg > 64) {
        tg = 64;
    }
    return tg;
}

// per-thread scratch: one [dx4|dx4] fp32 vector per block per row group of a tile
static inline size_t snb_q8_0_gemm_scale_bytes(int64_t k) {
    return (size_t) snb_q8_0_gemm_tile_groups(k) * (size_t) snb_q8_0_nblocks(k) * 8 * sizeof(float);
}

// per-thread work buffer: the Q8_0 quantizer scratch, plus the PP GEMM's scale scratch when the
// GEMM is going to run (snb_q8_0_gemm_r4 walks a row tile at a time)
static inline size_t snb_q8_0_thread_scratch_bytes(int64_t k, int64_t ncols) {
    return snb_q8_0_act_scratch_bytes(k) +
           (ncols >= SNB_Q8_0_PP_GEMM_MIN_COLS ? snb_q8_0_gemm_scale_bytes(k) : (size_t) 0);
}

// One row tile of per-row block deltas: fp16 -> fp32 with the same converter the GEMV and the plain
// vec_dot use (exact, byte-neutral - the weight layout does not change, no fp16 in the inner loop),
// stored with a 32-byte stride. The inner loop loads the first four scales and duplicates them.
static inline void snb_q8_0_gemm_scale_tile(int64_t k, const uint8_t * w, int64_t g0, int64_t g1,
                                            size_t gstride, float * dst) {
    const int64_t nb = snb_q8_0_nblocks(k);
    for (int64_t g = g0; g < g1; g += SNB_Q8_0_ROWS) {
        const uint8_t * gs = w + (size_t) (g / SNB_Q8_0_ROWS) * gstride +
                                 (size_t) nb * SNB_Q8_0_QRUN;
        for (int64_t b = 0; b < nb; ++b) {
            const __m128 d4 = ggml_snb_f16_to_f32_x4(gs + 8 * b);
            _mm_storeu_ps(dst + (size_t) b * 8,     d4);
            _mm_storeu_ps(dst + (size_t) b * 8 + 4, d4);
        }
        dst += (size_t) nb * 8;
    }
}

// One row group (4 rows) x 2*NCP columns. `gq` is the group's packed weights, `dsx` its converted
// block scales (nb * 8 floats), act[] the Q8_0_A4 columns, dst[] the output row windows (already
// offset by g). Writes 4 floats per column (a partial last group writes nrows - g).
template <int NCP>
static SNB_Q8_0_GEMM_NOINLINE void snb_q8_0_gemm_r4_group(int64_t k, int64_t nrows, const uint8_t * gq,
                                          const float * dsx, const uint8_t * const * act,
                                          float * const * dst, int64_t g) {
    const int64_t nb      = snb_q8_0_nblocks(k);
    const __m128i ones    = _mm_set1_epi16(1);
    const size_t  qoff    = (size_t) nb * SNB_Q8_0_QRUN;
    const size_t  nc      = (size_t) 2 * NCP;

    const uint8_t * yp[2 * NCP];
    const float *   ydp[2 * NCP];
    for (size_t c = 0; c < nc; ++c) {
        yp[c]  = act[c];
        ydp[c] = (const float *) (act[c] + qoff);
    }

    __m256 acc[NCP];
    for (int cp = 0; cp < NCP; ++cp) {
        acc[cp] = _mm256_setzero_ps();
    }

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * xb = gq + (size_t) b * SNB_Q8_0_QRUN;

#if defined(__GNUC__) && !defined(__clang__)
        // Alternate chunks between two exact integer sums per column. Keep the two chains
        // short without holding all eight partial dots live at once.
        __m128i isum[2][2 * NCP];
        for (size_t c = 0; c < nc; ++c) {
            isum[0][c] = isum[1][c] = _mm_setzero_si128();
        }
#else
        // MSVC keeps the chunk loop rolled and scalarizes one sum per column into registers.
        const __m256 dx = _mm256_loadu_ps(dsx + (size_t) b * 8);
        __m128i sums[2 * NCP];
        for (size_t c = 0; c < nc; ++c) {
            sums[c] = _mm_setzero_si128();
        }
#endif

        _mm_prefetch((const char *) (xb + 2048), _MM_HINT_T0);

#if defined(__GNUC__) && !defined(__clang__)
        const auto add_chunk = [&](int j, __m128i (&sums)[2 * NCP]) {
#else
        SNB_Q8_0_GEMM_UNROLL
        for (int j = 0; j < 8; ++j) {
#endif
            const __m128i wj = _mm_loadu_si128((const __m128i *) (xb + 16 * j));
            const __m128i aw = _mm_abs_epi8(wj);   // unsigned operand, reused by all columns
            for (size_t c = 0; c < nc; ++c) {
                const __m128i y = _mm_loadu_si128((const __m128i *) (yp[c] + (size_t) b * SNB_Q8_0_QRUN + 16 * j));
                // |w| * (sign(w) * y): int8 x int8 -> 8 int16 pair sums -> 4 int32, one per row
                __m128i & sum = sums[c];
                sum = _mm_add_epi32(sum, _mm_madd_epi16(
                            _mm_maddubs_epi16(aw, _mm_sign_epi8(y, wj)), ones));
#if defined(__GNUC__) && !defined(__clang__)
                // Keep GCC from reassociating the unrolled sums into a tree that spills.
                __asm__ ("" : "+x" (sum));
#endif
            }
#if defined(__GNUC__) && !defined(__clang__)
        };

        SNB_Q8_0_GEMM_UNROLL
        for (int j = 0; j < 8; j += 2) {
            add_chunk(j, isum[0]);
            add_chunk(j + 1, isum[1]);
        }

        // Read one copy of the four row scales and duplicate it across the two column lanes.
        const __m128 dx4 = _mm_loadu_ps(dsx + (size_t) b * 8);
        const __m256 dx = _mm256_insertf128_ps(_mm256_castps128_ps256(dx4), dx4, 1);
#else
        }
#endif

        // lanes 0-3 = column 2cp, lanes 4-7 = column 2cp+1: one vmulps pair for two columns
        for (int cp = 0; cp < NCP; ++cp) {
#if defined(__GNUC__) && !defined(__clang__)
            const __m128i sum_lo = _mm_add_epi32(isum[0][2 * cp], isum[1][2 * cp]);
            const __m128i sum_hi = _mm_add_epi32(isum[0][2 * cp + 1], isum[1][2 * cp + 1]);
#else
            const __m128i sum_lo = sums[2 * cp];
            const __m128i sum_hi = sums[2 * cp + 1];
#endif
            const __m256 fi = _mm256_cvtepi32_ps(_mm256_insertf128_si256(
                                _mm256_castsi128_si256(sum_lo), sum_hi, 1));
#if defined(__GNUC__) && !defined(__clang__)
            const __m256 dy_lo = _mm256_castps128_ps256(_mm_broadcast_ss(ydp[2 * cp] + b));
#else
            const __m256 dy_lo = _mm256_broadcast_ss(ydp[2 * cp] + b);
#endif
            const __m256 dy = _mm256_insertf128_ps(dy_lo, _mm_broadcast_ss(ydp[2 * cp + 1] + b), 1);
            acc[cp] = _mm256_add_ps(acc[cp], _mm256_mul_ps(fi, _mm256_mul_ps(dx, dy)));
        }
    }

    const int64_t nr = (nrows - g < SNB_Q8_0_ROWS) ? (nrows - g) : SNB_Q8_0_ROWS;
    for (int cp = 0; cp < NCP; ++cp) {
        for (int h = 0; h < 2; ++h) {
            float * o = dst[2 * cp + h];
            if (nr == SNB_Q8_0_ROWS) {
                _mm_storeu_ps(o, h ? _mm256_extractf128_ps(acc[cp], 1) : _mm256_castps256_ps128(acc[cp]));
            } else {
                float t[SNB_Q8_0_ROWS];
                _mm_storeu_ps(t, h ? _mm256_extractf128_ps(acc[cp], 1) : _mm256_castps256_ps128(acc[cp]));
                for (int64_t i = 0; i < nr; ++i) {
                    o[i] = t[i];
                }
            }
        }
    }
}

// PP GEMM entry point for rows [g0, g1) (multiples of 4, g1 may run past nrows by the padding of
// the last group) and all `ncols` columns: 4 columns per pass for the bulk, the per-column path for
// the ncols % 4 tail (same int8 arithmetic, so the tail is bit-identical to the GEMV as well).
static inline void snb_q8_0_gemm_r4(int64_t k, int64_t nrows, int64_t ncols,
                                    const uint8_t * w, const uint8_t * act, size_t act_col,
                                    float * dst, size_t dst_col, int64_t g0, int64_t g1,
                                    float * scale_scratch) {
    const size_t   gstride = snb_q8_0_group_bytes(k);
    const int64_t  nb      = snb_q8_0_nblocks(k);
    const int64_t  tr      = SNB_Q8_0_ROWS * snb_q8_0_gemm_tile_groups(k);
    const int64_t  cgemm   = ncols & ~(int64_t) (SNB_Q8_0_GEMM_COLS - 1);

    for (int64_t gt = g0; gt < g1; gt += tr) {
        const int64_t ge = (gt + tr < g1) ? gt + tr : g1;
        snb_q8_0_gemm_scale_tile(k, w, gt, ge, gstride, scale_scratch);
        for (int64_t c = 0; c < cgemm; c += SNB_Q8_0_GEMM_COLS) {
            for (int64_t g = gt; g < ge; g += SNB_Q8_0_ROWS) {
                const uint8_t * gq = w + (size_t) (g / SNB_Q8_0_ROWS) * gstride;
                const float *   dsx = scale_scratch + (size_t) ((g - gt) / SNB_Q8_0_ROWS) * (size_t) nb * 8;
                const uint8_t * a[4];
                float *         o[4];
                for (int i = 0; i < 4; ++i) {
                    a[i] = act + (size_t) (c + i) * act_col;
                    o[i] = dst + (size_t) (c + i) * dst_col + g;
                }
                snb_q8_0_gemm_r4_group<SNB_Q8_0_GEMM_COLS / 2>(k, nrows, gq, dsx, a, o, g);
            }
        }
    }

    for (int64_t c = cgemm; c < ncols; ++c) {
        snb_q8_0_gemm_q8(k, nrows, 1, w, act + (size_t) c * act_col, act_col,
                         dst + (size_t) c * dst_col, dst_col, g0, g1);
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
