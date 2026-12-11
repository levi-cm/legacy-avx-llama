// Bit-exactness test for the AVX1 (Sandy Bridge) quantize_row_q8_K.
//
// q8_K is the src1 (activation) packing type of every K-quant matmul (Q2_K..Q6_K, the i-quants,
// TQ1_0/TQ2_0), so it runs ~1 000x per token at batch 1 and its output must be *bit-identical*
// to the reference implementation, otherwise every K-quant model answer changes.
//
// The test compares the CPU backend's from_float(GGML_TYPE_Q8_K) -- the AVX1 implementation on a
// Sandy Bridge build, the reference elsewhere -- against quantize_row_q8_K_ref
// (ggml_get_type_traits(GGML_TYPE_Q8_K)->from_float_ref) on adversarial and random rows, byte for
// byte, including the untouched-bsums behaviour of an all-zero block (both buffers are pre-filled
// with a sentinel so that "not written" is compared too).
//
// Properties that the reference has and that the vector code must reproduce:
//   * `max` is the signed value of the *first* element attaining the abs-max, and only its sign
//     survives: iscale = -127/max, d = 1/iscale. A block with +amax and -amax present hinges on
//     which one comes first;
//   * rounding is nearest_int() = round-half-to-even; cvtps2dq is RNE under the default MXCSR,
//     which is what this code relies on (the test checks the tie direction explicitly);
//   * an all-zero block writes d = 0 and the zeroed qs, and leaves bsums alone;
//   * bsums are 16 exact integer sums per block (|sum| <= 16*127).
//
// NaN and +-Inf inputs are outside the contract (the reference's nearest_int() decodes the
// mantissa bits of the rounded NaN, cvtps2dq yields INT_MIN; both are garbage downstream). The
// AVX q8_0/q8_1 packers in the same file have the same property.
//
// Run under the ISA oracle with: bash scripts/oracle-run.sh --sde -- tests/test-quantize-q8k-snb

#include "ggml.h"
#include "ggml-cpu.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <limits>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244) // possible loss of data
#endif

static const float INF  = std::numeric_limits<float>::infinity();
static const float QNAN = std::numeric_limits<float>::quiet_NaN();

static int n_failed = 0;
static int n_cases  = 0;

// ---------------------------------------------------------------------------------------------
// deterministic RNG (xorshift32), so the test is reproducible under SDE and on any host
static uint32_t rng_state = 0x12345678u;
static uint32_t rng_u32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}
static float rng_uniform(float lo, float hi) { // [lo, hi)
    return lo + (hi - lo) * (float) (rng_u32() >> 8) / 16777216.0f;
}
static float rng_normal(void) { // sum of 12 uniforms - 6, in [-6, 6)
    float s = 0.0f;
    for (int i = 0; i < 12; ++i) {
        s += rng_uniform(0.0f, 1.0f);
    }
    return s - 6.0f;
}
static float rng_pick(const float * v, int n) { return v[rng_u32() % (uint32_t) n]; }

// ---------------------------------------------------------------------------------------------
static size_t g_block_size = 0; // ggml_type_size(q8_K) = 4 (d) + 256 (qs) + 16*2 (bsums)
static size_t g_row_size   = 0;

// byte offsets inside a block, only used to say *where* a mismatch is
enum region { R_D = 0, R_QS, R_BSUMS, R_OTHER };
static region region_of(size_t off_in_block) {
    if (off_in_block < 4)                      return R_D;
    if (off_in_block < 4 + 256)                return R_QS;
    if (off_in_block < 4 + 256 + 32)           return R_BSUMS;
    return R_OTHER;
}
static const char * region_name(region r) {
    switch (r) {
        case R_D:     return "d";
        case R_QS:    return "qs";
        case R_BSUMS: return "bsums";
        default:      return "?";
    }
}

typedef void (*from_float_t)(const float *, void *, int64_t);

// view of one packed q8_K block, for the range/bsum/tie checks (layout: d, qs[256], bsums[16]);
// memcpy instead of casting so that alignment or packing differences cannot matter
static void unpack_block(const uint8_t * blk, float * d, int8_t * qs, int16_t * bsums) {
    memcpy(d, blk, sizeof(float));
    memcpy(qs, blk + 4, 256);
    memcpy(bsums, blk + 4 + 256, 32);
}

// compare the packed output of the CPU backend's q8_K from_float against the reference
static void check_row(const char * name, const float * x, int64_t n) {
    assert(n % 256 == 0);
    const size_t size = (size_t) ggml_row_size(GGML_TYPE_Q8_K, n);

    std::vector<uint8_t> buf_ref(size, 0xA5); // sentinel: "not written" must match too
    std::vector<uint8_t> buf_imp(size, 0xA5);

    const struct ggml_type_traits *     tt     = ggml_get_type_traits(GGML_TYPE_Q8_K);
    const struct ggml_type_traits_cpu * tt_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);

    if (tt->from_float_ref == NULL || tt_cpu->from_float == NULL) {
        printf("  %-46s FAILED (no from_float_ref/from_float for q8_K)\n", name);
        ++n_failed;
        return;
    }

    tt->from_float_ref(x, buf_ref.data(), n);
    tt_cpu->from_float(x, buf_imp.data(), n);

    ++n_cases;
    if (memcmp(buf_ref.data(), buf_imp.data(), size) == 0) {
        printf("  %-46s ok   (%lld floats, %zu bytes)\n", name, (long long) n, size);
        return;
    }

    size_t n_diff = 0;
    size_t first  = size;
    for (size_t i = 0; i < size; ++i) {
        if (buf_ref[i] != buf_imp[i]) {
            if (first == size) {
                first = i;
            }
            ++n_diff;
        }
    }
    const size_t blk   = first / g_block_size;
    const size_t inb   = first % g_block_size;
    printf("  %-46s FAILED (%lld floats, %zu/%zu bytes differ, first at block %zu offset %zu -> %s)\n",
           name, (long long) n, n_diff, size, blk, inb, region_name(region_of(inb)));
    printf("      ref %02x imp %02x at %zu ; block floats:", buf_ref[first], buf_imp[first], first);
    for (int j = 0; j < 8 && blk*256 + j < (size_t) n; ++j) {
        printf(" %g", x[blk*256 + j]);
    }
    printf("\n");
    ++n_failed;
}

// structural invariants of a packed row, checked on the *reference* output (so that a vector bug
// cannot hide behind a matching reference bug)
static void check_invariants(const char * name, const float * x, int64_t n) {
    std::vector<uint8_t> buf((size_t) ggml_row_size(GGML_TYPE_Q8_K, n), 0x5A);
    ggml_get_type_traits(GGML_TYPE_Q8_K)->from_float_ref(x, buf.data(), n);

    int bad = 0;
    for (int64_t b = 0; b < n/256; ++b) {
        const uint8_t * blk = buf.data() + b*g_block_size;
        float   d;
        int8_t  qs[256];
        int16_t bs[16];
        unpack_block(blk, &d, qs, bs);
        for (int j = 0; j < 256; ++j) {
            if (qs[j] < -127 || qs[j] > 127) {
                ++bad;
            }
        }
        uint32_t dbits = 0;
        memcpy(&dbits, blk, sizeof(uint32_t));
        if (dbits != 0u) { // all-zero blocks keep bsums untouched, like the reference does
            for (int g = 0; g < 16; ++g) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) {
                    sum += qs[g*16 + j];
                }
                if (sum != bs[g]) {
                    ++bad;
                }
            }
        }
    }
    ++n_cases;
    if (bad) {
        printf("  %-46s FAILED (%d invariant violations)\n", name, bad);
        ++n_failed;
    } else {
        printf("  %-46s ok   (qs range, bsums)\n", name);
    }
}

// ---------------------------------------------------------------------------------------------
// scenario helpers
static void fill_zeros(float * x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        x[i] = 0.0f;
    }
}

static void fill_neg_zeros(float * x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        x[i] = -0.0f;
    }
}

struct spike_t { int idx; float v; };
static void fill_spikes(float * x, int64_t n, spike_t a, spike_t b = spike_t{-1, 0.0f}) {
    fill_zeros(x, n);
    x[a.idx % n] = a.v;
    if (b.idx >= 0) {
        x[b.idx % n] = b.v;
    }
}

static void fill_const(float * x, int64_t n, float v) {
    for (int64_t i = 0; i < n; ++i) {
        x[i] = v;
    }
}

// x[j] = -sign*(j + 0.5) with amax = 127 -> iscale = +-1 -> every scaled value is an exact .5 tie
static void fill_half_ties(float * x, int64_t n, bool positive_max) {
    for (int64_t i = 0; i < n; ++i) {
        const float v = -(float) (i % 16) - 0.5f;
        x[i] = v;
    }
    x[0] = positive_max ? 127.0f : -127.0f;
}

static void fill_random(float * x, int64_t n, float lo, float hi) {
    for (int64_t i = 0; i < n; ++i) {
        x[i] = rng_uniform(lo, hi);
    }
}

static void fill_random_normal(float * x, int64_t n, float scale) {
    for (int64_t i = 0; i < n; ++i) {
        x[i] = scale * rng_normal();
    }
}

// ---------------------------------------------------------------------------------------------
int main(void) {
    ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        printf("ggml_init failed\n");
        return 1;
    }

    g_block_size = ggml_type_size(GGML_TYPE_Q8_K);
    g_row_size   = ggml_row_size(GGML_TYPE_Q8_K, 256);

    printf("q8_K bit-exactness test: block = %zu bytes, row(256) = %zu bytes, blck_size = %lld\n",
           g_block_size, g_row_size, (long long) ggml_blck_size(GGML_TYPE_Q8_K));

    if (g_block_size != 4 + 256 + 32) {
        printf("unexpected q8_K block size (report regions will be rough)\n");
    }

    const int64_t N1 = 256;   // one block
    const int64_t N4 = 1024;  // four blocks
    const int64_t NG = 6144;  // GLM-5.3 activation width (24 blocks)

    std::vector<float> x(NG);

    printf("\n[1] degenerate blocks\n");
    fill_zeros(x.data(), N4);
    check_row("all zeros (4 blocks)", x.data(), N4);
    fill_neg_zeros(x.data(), N4);
    check_row("all -0.0", x.data(), N4);
    fill_const(x.data(), N1, 1.0f);
    check_row("all 1.0 (every element is the argmax)", x.data(), N1);
    fill_const(x.data(), N1, -3.5f);
    check_row("all -3.5 (negative argmax)", x.data(), N1);
    fill_const(x.data(), NG, 0.0f);
    check_row("6144 zeros", x.data(), NG);

    printf("\n[2] single spikes (argmax position and sign)\n");
    for (int64_t idx : { (int64_t) 0, (int64_t) 1, (int64_t) 7, (int64_t) 8, (int64_t) 127,
                         (int64_t) 128, (int64_t) 255 }) {
        fill_spikes(x.data(), N1, {(int) idx, 1.0f});
        char nm[96];
        snprintf(nm, sizeof(nm), "spike +1.0 at %lld", (long long) idx);
        check_row(nm, x.data(), N1);
        fill_spikes(x.data(), N1, {(int) idx, -1.0f});
        snprintf(nm, sizeof(nm), "spike -1.0 at %lld", (long long) idx);
        check_row(nm, x.data(), N1);
    }
    fill_spikes(x.data(), N4, {300, 2.5f});
    check_row("spike in the second block", x.data(), N4);

    printf("\n[3] +-amax ties (which sign does the reference pick?)\n");
    fill_spikes(x.data(), N1, {0,  1.0f}, {1, -1.0f});
    check_row("tie: +1 then -1", x.data(), N1);
    fill_spikes(x.data(), N1, {0, -1.0f}, {1,  1.0f});
    check_row("tie: -1 then +1", x.data(), N1);
    fill_spikes(x.data(), N1, {1,  1.0f}, {0, -1.0f});
    check_row("tie: -1@0 then +1@1", x.data(), N1);
    fill_spikes(x.data(), N1, {5, -7.25f}, {200, 7.25f});
    check_row("tie: -7.25@5 then +7.25@200", x.data(), N1);
    fill_spikes(x.data(), N1, {200, 7.25f}, {5, -7.25f});
    check_row("tie: +7.25@200 then -7.25@5", x.data(), N1);
    fill_spikes(x.data(), N4, {0, -2.0f}, {256, 2.0f});
    check_row("tie across blocks (-2@0, +2@256)", x.data(), N4);

    printf("\n[4] exact .5 ties after scaling (round-half-to-even, not round-half-away)\n");
    fill_half_ties(x.data(), N1, true);
    check_row("x[j] = -(j+.5), amax=+127", x.data(), N1);
    fill_half_ties(x.data(), N1, false);
    check_row("x[j] = -(j+.5), amax=-127", x.data(), N1);
    {
        // semantic check: amax = 127 at index 0, so iscale = -1, d = -1 and the scaled value of
        // x[j] = -(j%16) - 0.5 is the exact tie k + 0.5 (k = j%16). RNE gives k for even k and k+1
        // for odd k; round-half-away would give k+1 for every k.
        fill_half_ties(x.data(), N1, true);
        std::vector<uint8_t> q((size_t) ggml_row_size(GGML_TYPE_Q8_K, N1), 0);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), q.data(), N1);
        float   d;
        int8_t  qs[256];
        int16_t bs[16];
        unpack_block(q.data(), &d, qs, bs);
        int bad = 0;
        if (d != -1.0f) {
            ++bad;
        }
        if (qs[0] != -127) { // the argmax itself
            ++bad;
        }
        for (int j = 1; j < 32; ++j) {
            const int k = j % 16;
            if (qs[j] != (int8_t) (k + (k & 1))) {
                ++bad;
            }
        }
        ++n_cases;
        if (bad) {
            printf("  %-46s FAILED (%d bad values, d = %g, q[1] = %d q[2] = %d)\n",
                   "RNE tie direction", bad, d, qs[1], qs[2]);
            ++n_failed;
        } else {
            printf("  %-46s ok   (32 ties per block, half-to-even)\n", "RNE tie direction");
        }
    }

    printf("\n[5] magnitudes\n");
    fill_const(x.data(), N1, 3.4028235e38f);
    check_row("FLT_MAX everywhere", x.data(), N1);
    fill_spikes(x.data(), N1, {3, -3.4028235e38f}, {200, 3.0e38f});
    check_row("+-3.4e38 tie", x.data(), N1);
    fill_random(x.data(), N1, -1e30f, 1e30f);
    check_row("uniform +-1e30", x.data(), N1);
    fill_spikes(x.data(), N1, {9, 1.0e-38f});
    check_row("single 1e-38 spike", x.data(), N1);
    for (int64_t i = 0; i < N1; ++i) {
        x[i] = (float) (i + 1) * 1.4e-45f; // smallest denormals
    }
    check_row("denormals only", x.data(), N1);
    for (int64_t i = 0; i < N1; ++i) {
        x[i] = (i & 1) ? 1.0e-40f : -2.0e-41f;
    }
    check_row("denormals, both signs", x.data(), N1);
    for (int64_t i = 0; i < N1; ++i) {
        x[i] = (i == 0) ? 1.0f : (float) ((i % 7) - 3) * 1.0e-42f;
    }
    check_row("normal + denormal mix", x.data(), N1);
    {
        const float pool[] = { 1.0e-45f, 1.0e-30f, 1.0e-10f, 1.0f, 1.0e10f, 1.0e30f, 3.0e38f };
        for (int64_t i = 0; i < N4; ++i) {
            x[i] = rng_pick(pool, 7) * ((rng_u32() & 1) ? 1.0f : -1.0f);
        }
        check_row("10^-45 .. 3e38 dynamic range", x.data(), N4);
    }

    printf("\n[5b] non-finite data (must fall back to the reference and still match it)\n");
    fill_random(x.data(), N1, -1.0f, 1.0f);
    x[77] = INF;
    check_row("one +inf", x.data(), N1);
    fill_random(x.data(), N1, -1.0f, 1.0f);
    x[78] = -INF;
    check_row("one -inf", x.data(), N1);
    fill_random(x.data(), N1, -1.0f, 1.0f);
    x[79] = QNAN;
    check_row("one NaN", x.data(), N1);
    fill_const(x.data(), N1, INF);
    check_row("all +inf", x.data(), N1);
    fill_zeros(x.data(), N1);
    x[0] = QNAN;
    check_row("NaN only (rest zeros)", x.data(), N1);

    printf("\n[6] random rows\n");
    fill_random(x.data(), NG, -1.0f, 1.0f);
    check_row("uniform [-1,1) 6144", x.data(), NG);
    fill_random_normal(x.data(), NG, 1.0f);
    check_row("normal 6144", x.data(), NG);
    fill_random(x.data(), N4, -0.0001f, 0.0001f);
    check_row("uniform [-1e-4,1e-4)", x.data(), N4);
    {
        fill_random(x.data(), NG, -1.0f, 1.0f);
        x[1234] = 1.0e6f; // one huge outlier
        check_row("uniform + 1e6 outlier", x.data(), NG);
        fill_random(x.data(), NG, -1.0f, 1.0f);
        for (int64_t i = 0; i < NG; i += 97) {
            x[i] = -x[i]; // many near-ties
        }
        check_row("sign-flipped every 97th", x.data(), NG);
    }
    {
        // half-integers: every scaled value is close to a tie
        for (int64_t i = 0; i < NG; ++i) {
            x[i] = (float) ((int32_t) (rng_u32() % 255) - 127) + 0.5f;
        }
        check_row("half-integer grid", x.data(), NG);
    }

    printf("\n[7] fuzz (random mix of the cases above)\n");
    {
        int64_t n_blocks = 0;
        for (int iter = 0; iter < 400; ++iter) {
            const int64_t nblk = 1 + (int64_t) (rng_u32() % 4);
            const int64_t n = nblk * 256;
            n_blocks += nblk;
            switch (rng_u32() % 8) {
                case 0: fill_random(x.data(), n, -1.0f, 1.0f); break;
                case 1: fill_random_normal(x.data(), n, rng_uniform(1e-3f, 1e3f)); break;
                case 2: fill_zeros(x.data(), n); break;
                case 3: fill_spikes(x.data(), n, {(int) (rng_u32() % (uint32_t) n), rng_uniform(-9.0f, 9.0f)}); break;
                case 4: {
                    fill_spikes(x.data(), n,
                                {(int) (rng_u32() % (uint32_t) n),   rng_uniform(0.5f, 9.0f)},
                                {(int) (rng_u32() % (uint32_t) n),  -rng_uniform(0.5f, 9.0f)});
                    break;
                }
                case 5: fill_half_ties(x.data(), n, (rng_u32() & 1) != 0); break;
                case 6: fill_const(x.data(), n, rng_uniform(-1e3f, 1e3f)); break;
                default: {
                    static const float pool[] = {
                        -1.0f, 1.0f, -0.0f, 0.0f, 1.0e-42f, -1.0e-42f, 1.0e38f, -1.0e38f, 0.5f, -0.5f
                    };
                    fill_random(x.data(), n, -1.0f, 1.0f);
                    const uint32_t nflip = rng_u32() % 20;
                    for (uint32_t k = 0; k < nflip; ++k) {
                        x[rng_u32() % (uint32_t) n] = rng_pick(pool, 10);
                    }
                    break;
                }
            }
            char nm[96];
            snprintf(nm, sizeof(nm), "fuzz #%d (%lld blocks)", iter, (long long) nblk);
            check_row(nm, x.data(), n);
        }
        printf("  (%lld fuzz blocks total)\n", (long long) n_blocks);
    }

    printf("\n[8] structural invariants on the reference output\n");
    fill_random(x.data(), NG, -1.0f, 1.0f);
    check_invariants("uniform [-1,1) 6144", x.data(), NG);
    fill_zeros(x.data(), N4);
    check_invariants("all zeros", x.data(), N4);
    fill_spikes(x.data(), NG, {100, 1.0f});
    check_invariants("single spike 6144", x.data(), NG);

    printf("\n%d checks, %d failed\n", n_cases, n_failed);
    ggml_free(ctx);

    if (n_failed) {
        printf("FAILED\n");
        return 1;
    }
    printf("OK: the packed q8_K bytes are bit-identical to the reference\n");
    return 0;
}
