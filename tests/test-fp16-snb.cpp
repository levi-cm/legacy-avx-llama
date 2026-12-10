// test-fp16-snb.cpp: bit-exactness of the SNB (AVX1, no F16C) software fp16 <-> fp32 converters
// in ggml/src/ggml-cpu/simd-fp16-snb.h.
//
// Reference: ggml_compute_fp16_to_fp32 / ggml_compute_fp32_to_fp16, reached here through the
// public ggml_fp16_to_fp32 / ggml_fp32_to_fp16. Those two are exactly what the SNB build uses
// as GGML_CPU_FP16_TO_FP32 / GGML_CPU_FP32_TO_FP16, and ggml_table_f32_f16[] is initialised
// from GGML_COMPUTE_FP16_TO_FP32 in ggml_cpu_init(), so "== table" and "== compute" are the
// same statement (the table is not exported from the ggml-cpu library, hence this route).
//
// Coverage
//   fp16 -> fp32: all 65536 inputs, through the 8-lane and both 4-lane paths
//                 (normals, subnormals, +-0, +-inf, NaN payloads incl. signalling ones)
//   fp32 -> fp16: default  - every fp16 rounding boundary +-2 ulp, the special patterns, and
//                             2^24 pseudo-random bit patterns
//                 --full   - all 2^32 bit patterns (native only, minutes under SDE)
//
// Exit code 0 = bit-identical everywhere, 1 = mismatch (first 10 are printed).
//
// Build/run (SNB flags, ISA oracle):
//   scripts/snb-build.sh .dev/build-snb test-fp16-snb
//   sde.exe -snb -- .dev/build-snb/bin/test-fp16-snb

#include "ggml.h"
#include "simd-fp16-snb.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <chrono>

static int      g_fail    = 0;
static int      g_shown   = 0;
static uint64_t g_checked = 0;   // conversion results compared
static uint64_t g_f16_in  = 0;   // distinct fp16 inputs used

static inline uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float f32_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void report(const char * path, uint16_t in, uint32_t want, uint32_t got) {
    g_fail++;
    if (g_shown++ < 10) {
        printf("MISMATCH %s: in=0x%04x want=0x%08x got=0x%08x\n", path, in, want, got);
    }
}

// 8 fp16 values through the 8-lane path and through two 4-lane calls
static void check_f16_block(const uint16_t * h) {
    alignas(32) float out8[8];
    _mm256_storeu_ps(out8, ggml_snb_f16_to_f32_x8(h));

    alignas(16) float out4a[4];
    alignas(16) float out4b[4];
    _mm_storeu_ps(out4a, ggml_snb_f16_to_f32_x4(h));
    _mm_storeu_ps(out4b, ggml_snb_f16_to_f32_x4(h + 4));

    for (int i = 0; i < 8; i++) {
        const uint32_t want = f32_bits(ggml_fp16_to_fp32((ggml_fp16_t) h[i]));
        if (f32_bits(out8[i]) != want) {
            report("f16->f32 x8", h[i], want, f32_bits(out8[i]));
        }
        const uint32_t got4 = f32_bits(i < 4 ? out4a[i] : out4b[i - 4]);
        if (got4 != want) {
            report("f16->f32 x4", h[i], want, got4);
        }
    }
    g_checked += 16;
    g_f16_in += 8;
}

// 8 fp32 values through the 8-lane path and through two 4-lane calls
static void check_f32_block(const float * v) {
    alignas(16) uint16_t out8[8];
    ggml_snb_f32_to_f16_x8(out8, _mm256_loadu_ps(v));

    alignas(16) uint16_t out4a[8];
    _mm_storel_epi64((__m128i *) (out4a + 0), ggml_snb_f32_to_f16_x4(_mm_loadu_ps(v + 0)));
    _mm_storel_epi64((__m128i *) (out4a + 4), ggml_snb_f32_to_f16_x4(_mm_loadu_ps(v + 4)));

    for (int i = 0; i < 8; i++) {
        const uint32_t in   = f32_bits(v[i]);
        const uint32_t want = (uint32_t) ggml_fp32_to_fp16(v[i]);
        if ((uint32_t) out8[i] != want) {
            report("f32->f16 x8", (uint16_t) (in & 0xFFFF), want, out8[i]);
        }
        if ((uint32_t) out4a[i] != want) {
            report("f32->f16 x4", (uint16_t) (in & 0xFFFF), want, out4a[i]);
        }
    }
    g_checked += 16;
}

static void check_f16_all(void) {
    uint16_t buf[8];
    for (uint32_t base = 0; base < (1u << 16); base += 8) {
        for (int i = 0; i < 8; i++) {
            buf[i] = (uint16_t) (base + i);
        }
        check_f16_block(buf);
    }
}

static void check_f32_patterns(const uint32_t * pat, size_t n) {
    float buf[8];
    for (size_t i = 0; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; j++) {
            buf[j] = f32_from_bits(pat[i + j]);
        }
        check_f32_block(buf);
    }
    // tail
    for (size_t i = n & ~(size_t) 7; i < n; i++) {
        float one[8] = {0};
        one[0] = f32_from_bits(pat[i]);
        check_f32_block(one);
    }
}

// every fp16 value itself, its neighbours +-1,+-2 ulp, and the sign-flipped versions
static void check_f32_f16_boundaries(std::vector<uint32_t> & out) {
    for (uint32_t h = 0; h < (1u << 16); h++) {
        const uint32_t u = f32_bits(ggml_fp16_to_fp32((ggml_fp16_t) h));
        const uint32_t m = u & 0x7FFFFFFFu;
        out.push_back(u);
        out.push_back(u ^ 0x80000000u);
        for (uint32_t d = 1; d <= 2; d++) {
            out.push_back(m + d);
            out.push_back(m - d);
            out.push_back((m + d) ^ 0x80000000u);
            out.push_back((m - d) ^ 0x80000000u);
        }
    }
    static const uint32_t special[] = {
        0x00000000u, 0x80000000u,             // +-0
        0x00000001u, 0x007FFFFFu,             // min/max subnormal
        0x00800000u, 0x00800001u,             // min normal
        0x3F800000u, 0xBF800000u,             // +-1
        0x387FC000u, 0x387FE000u,             // 2^-14 neighbourhood
        0x477FE000u, 0x477FF000u,             // 65504 / next
        0x477FFFFFu, 0x47800000u,             // overflow boundary
        0x7F7FFFFFu,                          // max float
        0x7F800000u, 0xFF800000u,             // +-inf
        0x7F800001u, 0x7FBFFFFFu,             // signalling NaN
        0x7FC00000u, 0x7FFFFFFFu,             // quiet NaN, all-ones NaN
        0xFFC00000u, 0xFF800001u,             // negative NaNs
    };
    for (uint32_t s : special) {
        out.push_back(s);
    }
}

int main(int argc, char ** argv) {
    bool     full     = false;
    uint64_t n_random = 1ull << 24;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--full") == 0) {
            full = true;
        } else if (strcmp(argv[i], "--rand") == 0 && i + 1 < argc) {
            n_random = strtoull(argv[++i], nullptr, 0);
        } else {
            printf("usage: %s [--full] [--rand N]\n", argv[0]);
            return 2;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();

    printf("fp16 -> fp32: all 65536 inputs, 8-lane and 4-lane\n");
    check_f16_all();
    printf("  %llu inputs, %llu results compared\n",
           (unsigned long long) g_f16_in, (unsigned long long) g_checked);

    printf("fp32 -> fp16: %s, 8-lane and 4-lane\n", full ? "all 2^32 patterns" : "boundaries + random");
    if (full) {
        // every bit pattern, in blocks of 8 consecutive patterns
        float buf[8];
        for (uint64_t base = 0; base < (1ull << 32); base += 8) {
            for (int j = 0; j < 8; j++) {
                buf[j] = f32_from_bits((uint32_t) (base + (uint64_t) j));
            }
            check_f32_block(buf);
        }
    } else {
        std::vector<uint32_t> pat;
        pat.reserve(1u << 20);
        check_f32_f16_boundaries(pat);
        printf("  fp16 boundaries + specials: %zu patterns\n", pat.size());
        check_f32_patterns(pat.data(), pat.size());

        const uint64_t before = g_checked;
        std::vector<uint32_t> rnd;
        rnd.reserve(1u << 16);
        uint64_t s = 0x9E3779B97F4A7C15ull;
        for (uint64_t i = 0; i < n_random; i++) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            rnd.push_back((uint32_t) s);
            if (rnd.size() == rnd.capacity()) {
                check_f32_patterns(rnd.data(), rnd.size());
                rnd.clear();
            }
        }
        check_f32_patterns(rnd.data(), rnd.size());
        printf("  random patterns: %llu (%llu results compared)\n",
               (unsigned long long) n_random, (unsigned long long) (g_checked - before));
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("checked %llu conversion results in %.1f s\n", (unsigned long long) g_checked, secs);

    if (g_fail) {
        printf("FAILED: %d mismatch(es)\n", g_fail);
        return 1;
    }
    printf("OK: bit-identical to the scalar reference\n");
    return 0;
}
