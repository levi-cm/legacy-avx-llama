/* AVX1 probe: 256-bit FP arithmetic is legal on Sandy Bridge.
 * snb_scan --self-test expects NO hits in the object compiled from this file. */
#include <immintrin.h>

float probe_legal_avx1(const float * a, const float * b, float * out, int n) {
    const int n8 = n & ~7;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n8; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    _mm256_storeu_ps(out, acc);
    return out[0];
}
