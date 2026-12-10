// Unit tests for the bf16 <-> fp32 conversion paths and the bf16 dot product on the
// AVX1 (Sandy Bridge) build, i.e. for the kernels that must not use AVX2/FMA/F16C.
//
// The task-014 change rewrites the AVX1 bf16 widening from
//     pmovzxwd + pslld 16 + vinsertf128     (pslld is a p0 uop on SNB, competes with vmulps)
// to
//     punpck{l,h}wd against zero + vinsertf128   (p15 only, no p0 uops)
// and vectorises ggml_cpu_bf16_to_fp32 / ggml_cpu_fp32_to_bf16 for AVX1.
//
// Bit-exactness is the whole point, so every check below compares the *bits* of the result
// against the scalar reference implementation:
//   1. all 65536 bf16 patterns  -> fp32   (exhaustive)
//   2. fp32 -> bf16: every high-16-bit pattern crossed with the low-16-bit patterns that
//      decide rounding, plus all the fp32 boundary classes (NaN payloads, ties, subnormals)
//   3. fp32 -> bf16 on N random fp32 patterns (default 1e8, argv[1] overrides)
//   4. ggml_vec_dot_bf16 against a reference that reproduces the exact lane structure and
//      accumulation order of the AVX1 kernel (so it also compares old vs new widening)
//
// usage: test-bf16-snb [n_random]

#include "ggml.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_n_fail = 0;

// scalar bf16 -> fp32: "it just left shifts" (same as GGML_BF16_TO_FP32)
static inline float ref_bf16_to_fp32(ggml_bf16_t x) {
    const uint32_t u = (uint32_t) x.bits << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static bool same_bits(float a, float b) {
    return memcmp(&a, &b, sizeof(float)) == 0;
}

static void fail_bits(const char * what, int64_t i, uint32_t in, uint16_t got, uint16_t want) {
    if (g_n_fail < 20) {
        printf("FAIL %s: i=%" PRId64 " in=0x%08x got=0x%04x want=0x%04x\n", what, i, in, got, want);
    }
    g_n_fail++;
}

// ---------------------------------------------------------------------------------------------
// 1. bf16 -> fp32, all 65536 patterns
// ---------------------------------------------------------------------------------------------
static void test_bf16_to_fp32_all(void) {
    const int n = 1 << 16;

    std::vector<ggml_bf16_t> x(n);
    std::vector<float>       y(n, 0.0f);

    for (int i = 0; i < n; i++) {
        x[i].bits = (uint16_t) i;
    }

    ggml_cpu_bf16_to_fp32(x.data(), y.data(), n);

    for (int i = 0; i < n; i++) {
        const float want = ref_bf16_to_fp32(x[i]);
        if (!same_bits(y[i], want)) {
            uint32_t got_bits, want_bits;
            memcpy(&got_bits,  &y[i],   sizeof(float));
            memcpy(&want_bits, &want,   sizeof(float));
            if (g_n_fail < 20) {
                printf("FAIL bf16->fp32: in=0x%04x got=0x%08x want=0x%08x\n", i, got_bits, want_bits);
            }
            g_n_fail++;
        }
    }

    printf("  bf16->fp32 exhaustive (%d patterns): %s\n", n, g_n_fail == 0 ? "ok" : "FAILED");
}

// ---------------------------------------------------------------------------------------------
// 2./3. fp32 -> bf16
// ---------------------------------------------------------------------------------------------
static void check_fp32_to_bf16(const char * what, const float * src, ggml_bf16_t * got,
                               ggml_bf16_t * ref, int64_t n) {
    // ggml_fp32_to_bf16_row_ref() is the scalar reference of GGML_FP32_TO_BF16
    ggml_fp32_to_bf16_row_ref(src, ref, n);
    ggml_cpu_fp32_to_bf16(src, got, n);

    for (int64_t i = 0; i < n; i++) {
        if (got[i].bits != ref[i].bits) {
            uint32_t in_bits;
            memcpy(&in_bits, &src[i], sizeof(float));
            fail_bits(what, i, in_bits, got[i].bits, ref[i].bits);
        }
    }
}

static void test_fp32_to_bf16_edges(void) {
    // high 16 bits: every pattern; low 16 bits: the ones that decide rounding, incl. ties
    // and the smallest/largest low halves (subnormals, sNaN/qNaN payloads, inf/NaN boundary)
    const uint16_t lo_patterns[] = {
        0x0000, 0x0001, 0x0040, 0x007f, 0x0080, 0x00ff, 0x0100, 0x7fff, 0x8000, 0x8001, 0xff80, 0xfffe, 0xffff,
    };
    const int n_lo = (int) (sizeof(lo_patterns)/sizeof(lo_patterns[0]));
    const int n    = (1 << 16) * n_lo;

    std::vector<float>       src(n);
    std::vector<ggml_bf16_t> got(n), ref(n);

    int k = 0;
    for (uint32_t hi = 0; hi < (1u << 16); hi++) {
        for (int l = 0; l < n_lo; l++) {
            const uint32_t u = (hi << 16) | lo_patterns[l];
            memcpy(&src[k++], &u, sizeof(float));
        }
    }

    check_fp32_to_bf16("fp32->bf16 edges", src.data(), got.data(), ref.data(), n);
    printf("  fp32->bf16 systematic edge classes (%d patterns): %s\n", n, g_n_fail == 0 ? "ok" : "FAILED");
}

static void test_fp32_to_bf16_random(int64_t n_random) {
    // chunks are deliberately not a multiple of 8 so the scalar tail is exercised too
    const int64_t chunk = 4093;

    std::vector<float>       src(chunk);
    std::vector<ggml_bf16_t> got(chunk), ref(chunk);

    std::mt19937_64 rng(0x14bf16ull);

    for (int64_t done = 0; done < n_random; done += chunk) {
        const int64_t n = (n_random - done < chunk) ? n_random - done : chunk;

        for (int64_t i = 0; i < n; i++) {
            // uniform random bit patterns: NaNs, infinities, subnormal and normal floats
            const uint64_t r = rng();
            const uint32_t u = (uint32_t) (r >> 32);
            memcpy(&src[i], &u, sizeof(float));
        }

        check_fp32_to_bf16("fp32->bf16 random", src.data(), got.data(), ref.data(), n);
    }

    printf("  fp32->bf16 random (%" PRId64 " patterns): %s\n", n_random, g_n_fail == 0 ? "ok" : "FAILED");
}

// ---------------------------------------------------------------------------------------------
// 4. ggml_vec_dot_bf16
// ---------------------------------------------------------------------------------------------

// Reference implementation of the AVX1 kernel in ggml_vec_dot_bf16: four ymm accumulators over
// 32 elements per iteration, then the same reduction tree, then the scalar tail. The AVX1 loop
// keeps this exact order, so the result must be bit-identical.
static float ref_vec_dot_bf16(int n, const ggml_bf16_t * x, const ggml_bf16_t * y) {
    double sumf = 0.0;

    int i = 0;
    if (n >= 32) {
        float c[4][8];
        memset(c, 0, sizeof(c));

        for (; i + 32 <= n; i += 32) {
            for (int k = 0; k < 4; k++) {
                for (int j = 0; j < 8; j++) {
                    const int idx = i + 8*k + j;
                    c[k][j] += ref_bf16_to_fp32(x[idx]) * ref_bf16_to_fp32(y[idx]);
                }
            }
        }

        float g[8];
        for (int j = 0; j < 8; j++) {
            // c1 = (c1 + c3) + (c2 + c4), per lane
            g[j] = (c[0][j] + c[2][j]) + (c[1][j] + c[3][j]);
        }
        float h[4];
        for (int j = 0; j < 4; j++) {
            h[j] = g[j + 4] + g[j];       // _mm_add_ps(_mm256_extractf128_ps(c1, 1), lo(c1))
        }
        h[0] = h[0] + h[2];               // _mm_add_ps(g, _mm_movehl_ps(g, g))
        h[1] = h[1] + h[3];
        h[0] = h[0] + h[1];               // _mm_add_ss(g, _mm_movehdup_ps(g))

        sumf += (double) h[0];
    }

    for (; i < n; i++) {
        sumf += (double) (ref_bf16_to_fp32(x[i]) * ref_bf16_to_fp32(y[i]));
    }

    return (float) sumf;
}

static void test_vec_dot_bf16(void) {
    const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(GGML_TYPE_BF16);
    const ggml_vec_dot_t vec_dot = traits->vec_dot;

    if (vec_dot == nullptr) {
        printf("FAIL ggml_vec_dot_bf16: no vec_dot in the CPU traits of GGML_TYPE_BF16\n");
        g_n_fail++;
        return;
    }

    std::mt19937_64 rng(0xd07bf16ull);

    // finite bf16 values only: the widening itself is covered exhaustively by test 1,
    // and NaN payloads are not meaningful in a sum
    auto rnd_bf16 = [&rng]() {
        // exponent 1..254, random sign and mantissa -> normal finite bf16
        const uint16_t sign = (uint16_t) ((rng() >> 7) & 0x8000);
        const uint16_t exp  = (uint16_t) (1 + (rng() % 254));
        const uint16_t man  = (uint16_t) (rng() & 0x7f);
        ggml_bf16_t v;
        v.bits = (uint16_t) (sign | (exp << 7) | man);
        return v;
    };

    const int lengths[] = {
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129,
        255, 256, 257, 384, 511, 512, 1000, 4096, 4096 + 7, 5120, 5120 + 31, 8192,
    };

    for (int t = 0; t < 8; t++) {
        for (size_t li = 0; li < sizeof(lengths)/sizeof(lengths[0]); li++) {
            const int n = lengths[li];

            std::vector<ggml_bf16_t> x(n > 0 ? n : 1);
            std::vector<ggml_bf16_t> y(n > 0 ? n : 1);

            for (int i = 0; i < n; i++) {
                x[i] = rnd_bf16();
                y[i] = rnd_bf16();
            }

            float got  = 0.0f;
            float want = ref_vec_dot_bf16(n, x.data(), y.data());

            vec_dot(n, &got, 0, x.data(), 0, y.data(), 0, 1);

            if (!same_bits(got, want)) {
                printf("FAIL vec_dot_bf16: n=%d got=%.9g want=%.9g\n", n, got, want);
                g_n_fail++;
            }
        }
    }

    printf("  ggml_vec_dot_bf16 vs reference lane structure (n=0..8192): %s\n", g_n_fail == 0 ? "ok" : "FAILED");
}

int main(int argc, char ** argv) {
    int64_t n_random = 100000000;

    if (argc > 1) {
        n_random = atoll(argv[1]);
        if (n_random < 0) {
            n_random = 0;
        }
    }

    printf("test-bf16-snb: avx=%d avx2=%d avx512=%d f16c=%d fma=%d, random fp32->bf16 patterns: %" PRId64 "\n",
           ggml_cpu_has_avx(), ggml_cpu_has_avx2(), ggml_cpu_has_avx512(), ggml_cpu_has_f16c(),
           ggml_cpu_has_fma(), n_random);

    test_bf16_to_fp32_all();
    test_fp32_to_bf16_edges();
    test_fp32_to_bf16_random(n_random);
    test_vec_dot_bf16();

    if (g_n_fail != 0) {
        printf("test-bf16-snb: %d FAILURES\n", g_n_fail);
        return 1;
    }

    printf("test-bf16-snb: all tests passed\n");
    return 0;
}
