/* FMA3 probe (Haswell): not available on Sandy Bridge.
 * snb_scan --self-test expects hits (vfmadd*). */
#include <immintrin.h>

void probe_fma(const float * a, const float * b, const float * c, float * out, int n) {
    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                                                  _mm256_loadu_ps(b + i),
                                                  _mm256_loadu_ps(c + i)));
    }
}
