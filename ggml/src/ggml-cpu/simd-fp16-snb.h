#pragma once

//
// fp16 <-> fp32 conversion for Sandy Bridge (SNB): AVX1 float, 128-bit integer SIMD, no F16C.
//
// SNB has no vcvtph2ps/vcvtps2ph and no AVX2, so the vector fp16 paths of simd-mappings.h
// (GGML_F32Cx8_LOAD/STORE, GGML_F32Cx4_LOAD/STORE, GGML_F16_VEC_*, GGML_F16_DOT_VEC_* ->
// ggml_vec_mad_f16 / ggml_vec_scale_f16 / ggml_vec_dot_f16) have to convert in software.
// The generic fallback does that per element through ggml_table_f32_f16[1<<16] (256 KB, L2)
// plus a scalar software fp32->fp16. These functions replace it: they are branch-free and
// bit-identical to GGML_COMPUTE_FP16_TO_FP32 and GGML_COMPUTE_FP32_TO_FP16, which are both
// the default GGML_CPU_FP16_TO_FP32 / GGML_CPU_FP32_TO_FP16 of this target *and* the source
// of ggml_table_f32_f16[] (ggml-cpu.c: ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(..)).
//
// Bit-exactness is by construction: the same IEEE-754 operations in the same order, only
// vectorised. tests/test-fp16-snb.cpp checks every result: all 65536 fp16 inputs and, in
// --full mode, all 2^32 fp32 inputs, for the 4- and the 8-lane path.
//
// Only SNB-legal instructions are used:
//   * integer: SSE2 / SSSE3 / SSE4.1 in 128-bit lanes only (no 256-bit integer ops)
//   * float:   AVX 256-bit where it helps (vpaddps / vpsubps / vpandps / vporps)
//   * no FMA, no F16C, no AVX2
//
// fp16 -> fp32, per lane, exactly as ggml_compute_fp16_to_fp32 (= the table):
//   exp 1..30 : sign | (exp+112)<<23 | mant<<13
//   exp == 0  : sign | bits(mant * 2^-24)          (subnormal, or +-0)
//   exp == 31 : sign | 0x7F800000 | mant<<13       (inf; NaN payload kept, and quieted)
// Implementation: the exponent is handled in 16-bit lanes, where 8 values fit in one register.
// The fp32 high half of a normal result is exactly ((exp+112)<<7 | mant>>3) and the low half
// is (mant&7)<<13, so both come out of one 16-bit shift each and are interleaved into 32-bit
// lanes with punpck{l,h}wd. Subnormals get their exponent bumped to 1 and the result corrected
// by -2^-14 afterwards, which is exact: 2^-14*(1+mant/1024) - 2^-14 == mant*2^-24 and both
// steps are exact in fp32. The sign is applied after that correction, so that -0 stays -0.
//
// fp32 -> fp16: reproduces the software round-to-nearest-even conversion
// ggml_compute_fp32_to_fp16 operation for operation, including its NaN handling (any NaN,
// payload and signalling bit regardless -> 0x7E00) and its overflow behaviour (-> +-inf).
//

#include <immintrin.h>
#include <stdint.h>

// The 4-lane core needs SSSE3 (pshufb) and, for fp32->fp16, SSE4.1 (pmaxud/pblendvb).
// MSVC does not define __SSSE3__/__SSE4_1__; /arch:AVX, the build this is meant for, implies
// both, and GCC/Clang define __AVX__ as well as the individual feature macros there.
#if (defined(__SSSE3__) && defined(__SSE4_1__)) || defined(__AVX__)
#define GGML_SNB_FP16

// ---------------------------------------------------------------------------------------------
// fp16 -> fp32
// ---------------------------------------------------------------------------------------------

// Pre-compute, in 16-bit lanes, both halves of every fp32 result for 8 (or 4) fp16 lanes.
//   lo  : fp32 bits [15:0]  = (mant & 7) << 13
//   hi  : fp32 bits [31:16] = (exp+112)<<7 | mant>>3, +0x3800 for exp==31 (inf/nan)
//   sub : 0xFFFF in lanes with exponent 0 (subnormal or zero) - the -2^-14 fixup mask
static inline void ggml_snb_f16_split16(__m128i x, __m128i * lo, __m128i * hi, __m128i * sub) {
    const __m128i c7fff = _mm_set1_epi16(0x7FFF);
    const __m128i c0400 = _mm_set1_epi16(0x0400);
    const __m128i c7bff = _mm_set1_epi16(0x7BFF);
    const __m128i c7c00 = _mm_set1_epi16(0x7C00);
    const __m128i c0200 = _mm_set1_epi16(0x0200);
    const __m128i c3800 = _mm_set1_epi16(0x3800);

    const __m128i mag   = _mm_and_si128(x, c7fff);      // drop the sign
    const __m128i e0    = _mm_cmpgt_epi16(c0400, mag);  // exp == 0: subnormal or zero
    const __m128i e31   = _mm_cmpgt_epi16(mag, c7bff);  // exp == 31: inf or NaN
    const __m128i isnan = _mm_cmpgt_epi16(mag, c7c00);  // exp == 31 and mantissa != 0

    // subnormals: exponent 0 -> 1, undone by the -2^-14 fixup
    // NaNs: set the quiet bit, fp16 bit 9 -> fp32 mantissa bit 22
    const __m128i adj = _mm_or_si128(_mm_and_si128(isnan, c0200), _mm_and_si128(e0, c0400));
    const __m128i m   = _mm_or_si128(mag, adj);

    // high half: (exp + 112) << 7 | mant >> 3  (fits in 16 bits: 143 << 7 == 0x4780)
    __m128i h = _mm_add_epi16(_mm_srli_epi16(m, 3), c3800);
    // inf/nan: the exponent must become 255, i.e. another +112; 0x4780 | 0x3800 == 0x7F80
    h = _mm_or_si128(h, _mm_and_si128(e31, c3800));

    *hi  = h;
    *lo  = _mm_slli_epi16(m, 13);                       // (mant & 7) << 13
    *sub = e0;
}

// fp16 -> fp32, 4 lanes. x: 4 fp16 values in the low 64 bits.
static inline __m128 ggml_snb_f16_to_f32_x4(const void * px) {
    const __m128i c8000  = _mm_set1_epi16(INT16_MIN);
    const __m128i expand = _mm_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7);
    const __m128  c2m14  = _mm_castsi128_ps(_mm_set1_epi32(0x38800000)); // 2^-14

    const __m128i x = _mm_loadl_epi64((const __m128i *) px);
    __m128i lo, hi, sub;
    ggml_snb_f16_split16(x, &lo, &hi, &sub);

    __m128 r = _mm_castsi128_ps(_mm_unpacklo_epi16(lo, hi));
    // subnormal/zero lanes: 2^-14*(1+mant/1024) - 2^-14 == mant*2^-24, exactly
    r = _mm_sub_ps(r, _mm_and_ps(_mm_castsi128_ps(_mm_shuffle_epi8(sub, expand)), c2m14));
    // sign last, so that -0 stays -0
    return _mm_or_ps(r, _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(),
                                                           _mm_and_si128(x, c8000))));
}

#if defined(__AVX__)
// fp16 -> fp32, 8 lanes. x: 8 fp16 values.
static inline __m256 ggml_snb_f16_to_f32_x8(const void * px) {
    const __m128i c8000   = _mm_set1_epi16(INT16_MIN);
    const __m128i expandl = _mm_setr_epi8(0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7);
    const __m128i expandh = _mm_setr_epi8(8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 15, 14, 15);
    const __m256  c2m14   = _mm256_castsi256_ps(_mm256_set1_epi32(0x38800000)); // 2^-14
    const __m128i zero    = _mm_setzero_si128();

    const __m128i x = _mm_loadu_si128((const __m128i *) px);
    __m128i lo, hi, sub;
    ggml_snb_f16_split16(x, &lo, &hi, &sub);

    __m256 r = _mm256_set_m128(_mm_castsi128_ps(_mm_unpackhi_epi16(lo, hi)),
                               _mm_castsi128_ps(_mm_unpacklo_epi16(lo, hi)));
    const __m256 m = _mm256_set_m128(_mm_castsi128_ps(_mm_shuffle_epi8(sub, expandh)),
                                     _mm_castsi128_ps(_mm_shuffle_epi8(sub, expandl)));
    r = _mm256_sub_ps(r, _mm256_and_ps(m, c2m14));

    const __m128i sg = _mm_and_si128(x, c8000);
    const __m256  s  = _mm256_set_m128(_mm_castsi128_ps(_mm_unpackhi_epi16(zero, sg)),
                                       _mm_castsi128_ps(_mm_unpacklo_epi16(zero, sg)));
    return _mm256_or_ps(r, s);
}
#endif // __AVX__

// ---------------------------------------------------------------------------------------------
// fp32 -> fp16
// ---------------------------------------------------------------------------------------------

// body of ggml_compute_fp32_to_fp16 for 4 lanes; base == (|v| * 2^112) * 2^-110, computed by
// the caller so that the 8-lane version can do the float part in 256-bit registers.
static inline __m128i ggml_snb_f32_to_f16_core4(__m128 v, __m128 base) {
    const __m128i cff   = _mm_set1_epi32((int) 0xFF000000u);
    const __m128i c710  = _mm_set1_epi32(0x71000000);
    const __m128i c078  = _mm_set1_epi32(0x07800000);
    const __m128i c7c00 = _mm_set1_epi32(0x00007C00);
    const __m128i c0fff = _mm_set1_epi32(0x00000FFF);
    const __m128i c8000 = _mm_set1_epi32((int) 0x80000000u);
    const __m128i c7f   = _mm_set1_epi32(0x7F000000);
    const __m128i c7e00 = _mm_set1_epi32(0x00007E00);

    const __m128i w    = _mm_castps_si128(v);
    const __m128i shl1 = _mm_add_epi32(w, w);
    const __m128i sign = _mm_and_si128(w, c8000);

    __m128i bias = _mm_max_epu32(_mm_and_si128(shl1, cff), c710);   // unsigned max
    bias = _mm_add_epi32(_mm_srli_epi32(bias, 1), c078);

    base = _mm_add_ps(_mm_castsi128_ps(bias), base);
    const __m128i bits    = _mm_castps_si128(base);
    const __m128i nonsign = _mm_add_epi32(_mm_and_si128(_mm_srli_epi32(bits, 13), c7c00),
                                          _mm_and_si128(bits, c0fff));
    // shl1_w > 0xFF000000, unsigned
    const __m128i isnan = _mm_cmpgt_epi32(_mm_xor_si128(shl1, c8000), c7f);

    return _mm_or_si128(_mm_blendv_epi8(nonsign, c7e00, isnan), _mm_srli_epi32(sign, 16));
}

// fp32 -> fp16, 4 lanes -> 4 packed fp16 values in the low 64 bits
static inline __m128i ggml_snb_f32_to_f16_x4(__m128 v) {
    const __m128 cabs   = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
    const __m128 c2p112 = _mm_castsi128_ps(_mm_set1_epi32(0x77800000)); // 2^112
    const __m128 c2m110 = _mm_castsi128_ps(_mm_set1_epi32(0x08800000)); // 2^-110
    const __m128 base = _mm_mul_ps(_mm_mul_ps(_mm_and_ps(v, cabs), c2p112), c2m110);
    const __m128i r = ggml_snb_f32_to_f16_core4(v, base);
    return _mm_packus_epi32(r, r);
}

#if defined(__AVX__)
// fp32 -> fp16, 8 lanes, packed into 8 fp16 values
static inline void ggml_snb_f32_to_f16_x8(void * px, __m256 v) {
    const __m256 cabs   = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 c2p112 = _mm256_castsi256_ps(_mm256_set1_epi32(0x77800000)); // 2^112
    const __m256 c2m110 = _mm256_castsi256_ps(_mm256_set1_epi32(0x08800000)); // 2^-110
    const __m256 base = _mm256_mul_ps(_mm256_mul_ps(_mm256_and_ps(v, cabs), c2p112), c2m110);

    const __m128i r0 = ggml_snb_f32_to_f16_core4(_mm256_castps256_ps128(v),
                                                 _mm256_castps256_ps128(base));
    const __m128i r1 = ggml_snb_f32_to_f16_core4(_mm256_extractf128_ps(v, 1),
                                                 _mm256_extractf128_ps(base, 1));
    _mm_storeu_si128((__m128i *) px, _mm_packus_epi32(r0, r1));
}
#endif // __AVX__

#endif
