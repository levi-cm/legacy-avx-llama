/* AVX2 probe: 256-bit integer multiply/broadcast do not exist on Sandy Bridge.
 * snb_scan --self-test expects hits (vpmulld/vpaddd/vpbroadcastd ymm). */
#include <immintrin.h>

int probe_avx2_int(const int * a, const int * b, int * out, int k) {
    __m256i x = _mm256_loadu_si256((const __m256i *) a);
    __m256i y = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *) b), _mm256_set1_epi32(k));
    __m256i p = _mm256_mullo_epi32(x, y);
    _mm256_storeu_si256((__m256i *) out, p);
    return _mm256_movemask_ps(_mm256_castsi256_ps(p));
}
