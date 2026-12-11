// Scalar-reference test for the Q8_0 flash-attention decode kernels (task 026).
//
//   tests/test-fa-q8_0-hc.cpp
//
// The kernels in ggml/src/ggml-cpu/fa-q8_0-hc.h do
//   out[h]   = sum_b (dk[b]*dq[h][b]) * sum_i k[b][i]*q[h][b][i]   (KQ, per shared head h)
//   y[t][d] += w[t] * dv[b] * (float)v[b][d]                        (V, per state t = i_q1*n_h + i_h)
// for every block b, head h and state t. This file compares them with plainly written scalar
// loops for the block counts, head counts and query rows the flash-attention decode path uses
// (DK/32 = 1..18 blocks, 1..8 shared heads, 1..4 query rows) and the fp16 block scale conversion
// against GGML_CPU_FP16_TO_FP32, i.e. the 256 KB table it replaces.
//
// The KQ comparison is not bit-exact by design: the vector kernel accumulates the block products
// in a different order, which is the "summation order inside the dot product may change" of the
// task spec, so it is checked to a relative 1e-5 (far below the nmse 5e-4 of the backend-ops
// flash-attention test). The V mad uses identical operands in identical order and is checked to
// a last-bit wobble.

#include "fa-q8_0-hc.h"

#include "ggml-impl.h"  // GGML_COMPUTE_FP16_TO_FP32/FP32_TO_FP16, the scalar reference

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_fail = 0;

static void check_close(const char * what, size_t i, double got, double want, double tol_rel) {
    const double err = std::fabs(got - want);
    const double ref = std::fmax(1.0, std::fabs(want));
    if (err > tol_rel * ref) {
        if (n_fail < 20) {
            printf("  FAIL %s[%zu]: got %.9g want %.9g (abs err %.3g)\n", what, i, got, want, err);
        }
        n_fail++;
    }
}

#if defined(__AVX__)

// random q8_0 row with block scales in the range of a real KV cache
static void fill_row(block_q8_0 * row, int64_t nb, std::mt19937 & rng, float dscale) {
    std::uniform_int_distribution<int>     qi(-127, 127);
    std::uniform_real_distribution<float>  di(0.5f*dscale, 1.5f*dscale);
    for (int64_t b = 0; b < nb; ++b) {
        row[b].d = GGML_COMPUTE_FP32_TO_FP16(di(rng));
        for (int i = 0; i < QK8_0; ++i) {
            row[b].qs[i] = (int8_t) qi(rng);
        }
    }
}

static void test_row_scales(std::mt19937 & rng) {
    printf("row scales (fp16 -> fp32) vs the table, nb = 1..18\n");
    for (int nb = 1; nb <= 18; ++nb) {
        std::vector<block_q8_0> row(nb);
        fill_row(row.data(), nb, rng, 1e-2f);
        std::vector<float> got(nb, 0.0f);
        ggml_fa_q8_0_row_scales(row.data(), nb, got.data());
        for (int b = 0; b < nb; ++b) {
            // the scalar reference ggml_table_f32_f16[] is filled from (ggml-cpu.c)
            const float ref = GGML_COMPUTE_FP16_TO_FP32(row[b].d);
            if (memcmp(&got[b], &ref, sizeof(float)) != 0) {
                printf("  FAIL scales nb=%d b=%d: got %.9g want %.9g\n", nb, b, got[b], ref);
                n_fail++;
            }
        }
    }
}

template <int H>
static void test_kq(int nb, std::mt19937 & rng) {
    std::vector<block_q8_0> k(nb), q(H*nb);
    std::vector<float> dk(nb), dq(H*nb), got(H), want(H);
    fill_row(k.data(), nb, rng, 1e-2f);
    ggml_fa_q8_0_row_scales(k.data(), nb, dk.data());
    for (int h = 0; h < H; ++h) {
        fill_row(q.data() + h*nb, nb, rng, 1e-3f);
        ggml_fa_q8_0_row_scales(q.data() + h*nb, nb, dq.data() + h*nb);
    }

    ggml_fa_q8_0_kq_hc<H>(nb, k.data(), dk.data(), q.data(), dq.data(), got.data());

    for (int h = 0; h < H; ++h) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            int sumi = 0;
            for (int i = 0; i < QK8_0; ++i) {
                sumi += (int) k[b].qs[i]*(int) q[h*nb + b].qs[i];
            }
            acc += (double) (dk[b]*dq[h*nb + b])*(double) sumi;
        }
        want[h] = (float) acc;
    }
    for (int h = 0; h < H; ++h) {
        check_close("kq", h, got[h], want[h], 1e-5);
    }
}

template <int H>
static void test_vmad(int nb, int n_q, int n_h, std::mt19937 & rng) {
    const int64_t DV = (int64_t) nb*QK8_0;
    const int     n_state = n_q*n_h;

    std::vector<block_q8_0> v(nb);
    std::vector<float> dv(nb), w(n_state), y0((size_t) n_state*DV), got, want;

    fill_row(v.data(), nb, rng, 1e-2f);
    ggml_fa_q8_0_row_scales(v.data(), nb, dv.data());

    std::uniform_real_distribution<float> wi(0.0f, 1.0f);
    std::uniform_real_distribution<float> yi(-1.0f, 1.0f);
    for (int t = 0; t < n_state; ++t) {
        w[t] = wi(rng);
    }
    for (size_t i = 0; i < y0.size(); ++i) {
        y0[i] = yi(rng);
    }

    std::vector<__m256> wv(n_state);
    for (int t = 0; t < n_state; ++t) {
        wv[t] = _mm256_set1_ps(w[t]);
    }

    got = y0;
    ggml_fa_q8_0_vmad_hc<H>(nb, n_q, n_h, DV, v.data(), dv.data(), wv.data(), got.data());

    want = y0;
    for (int i_q1 = 0; i_q1 < n_q; ++i_q1) {
        for (int i_h = 0; i_h < H; ++i_h) {
            const int t = i_q1*n_h + i_h;
            for (int b = 0; b < nb; ++b) {
                const float d = dv[b];
                for (int i = 0; i < QK8_0; ++i) {
                    const size_t at = (size_t) t*DV + b*QK8_0 + i;
                    want[at] += w[t]*(d*(float) v[b].qs[i]);
                }
            }
        }
    }
    for (size_t i = 0; i < got.size(); ++i) {
        check_close("vmad", i, got[i], want[i], 1e-7);
    }
}

#endif // __AVX__

int main() {
#if !defined(__AVX__)
    printf("%s: SKIP (no AVX1 build, the heads-as-columns kernels are compiled out)\n", __FILE__);
    return 0;
#else
    std::mt19937 rng(1234);

    test_row_scales(rng);

    printf("KQ dot: one shared q8_0 K row x H quantized Q rows\n");
    for (int nb : { 1, 2, 3, 4, 5, 9, 16, 18 }) {
        test_kq<1>(nb, rng);
        test_kq<2>(nb, rng);
        test_kq<3>(nb, rng);
        test_kq<4>(nb, rng);
        test_kq<6>(nb, rng);
        test_kq<8>(nb, rng);
    }

    printf("V mad: one shared q8_0 V row into n_q x H accumulators\n");
    for (int nb : { 1, 2, 3, 4, 16 }) {
        test_vmad<1>(nb, 1, 1, rng);
        test_vmad<2>(nb, 1, 2, rng);
        test_vmad<4>(nb, 1, 4, rng);
        test_vmad<4>(nb, 3, 4, rng);
        test_vmad<8>(nb, 1, 8, rng);
        test_vmad<3>(nb, 2, 8, rng); // partial head block: 3 of 8 heads, 2 query rows
        test_vmad<5>(nb, 4, 8, rng);
    }

    if (n_fail == 0) {
        printf("%s: all kernel checks passed\n", __FILE__);
        return 0;
    }
    printf("%s: %d checks FAILED\n", __FILE__, n_fail);
    return 1;
#endif
}
