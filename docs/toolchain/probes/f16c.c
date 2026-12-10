/* F16C probe (Ivy Bridge): fp16 <-> fp32 conversion does not exist on Sandy Bridge.
 * The project therefore uses bf16/fp32 scales, never F16C.
 * snb_scan --self-test expects hits (vcvtph2ps / vcvtps2ph). */
#include <immintrin.h>

void probe_f16c(const unsigned short * h, float * out, int n) {
    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (h + i))));
    }
}
