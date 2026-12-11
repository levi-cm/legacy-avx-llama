/* VEX-encoded 128-bit integer compares are AVX1; only the 256-bit form is AVX2.
 * This is the regression probe for the old false positive that flagged every
 * vpcmpeqb (also covers vpinsrb/vpextrb/vpmulld/vpmuldq xmm forms).
 * snb_scan --self-test expects NO hits here. */
#include <immintrin.h>

int probe_xmm_vpcmpeqb(const signed char * a, const signed char * b, signed char * out) {
    __m128i x = _mm_loadu_si128((const __m128i *) a);
    __m128i y = _mm_loadu_si128((const __m128i *) b);
    __m128i eq = _mm_cmpeq_epi8(x, y);
    _mm_storeu_si128((__m128i *) out, eq);
    return _mm_movemask_epi8(eq);
}
