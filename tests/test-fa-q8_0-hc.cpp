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
// flash-attention test). The V mad uses identical operands in identical order and is checked for
// bit identity across keys.
//
// Task 041 adds ggml_fa_q8_0_hc_merge_state(), the log-sum-exp combine of the per-KV-chunk
// partials, and with it three properties the batch-invariance contract of task 027/031 rests on:
//   1. one chunk merges to the accumulator bit for bit (n_chunks == 1 == no chunking),
//   2. fully masked chunks - at the end, in the middle, or all of them - change nothing,
//   3. chunked == single pass for the actual attention output (1e-5, different summation order).

#include "fa-q8_0-hc.h"   // pulls in common.h: GGML_FA_HC_MAX_*/KV_CHUNK_ROWS/PARTIAL_HDR

#include "ggml-impl.h"  // GGML_COMPUTE_FP16_TO_FP32/FP32_TO_FP16, the scalar reference

#include <algorithm>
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

// Match the 32-byte alignment of the production VKQ and chunk-partial buffers.
struct aligned_floats {
    explicit aligned_floats(size_t n) : storage(n + 7) {}
    float * data() { return (float *) (((uintptr_t) storage.data() + 31) & ~(uintptr_t) 31); }
    std::vector<float> storage;
};

template <int K>
static void test_vmad(int nb, int n_q, int n_h, int nh, std::mt19937 & rng) {
    const int DV = nb*QK8_0;
    const int n_state = n_q*n_h;

    ggml_fa_vrow rows[K];
    std::vector<block_q8_0> v(K*nb);
    std::vector<float> dv(K*nb), want(n_state*DV);
    aligned_floats storage(want.size());
    float * got = storage.data();
    std::uniform_real_distribution<float> yi(-1.0f, 1.0f), wi(0.0f, 1.0f);
    for (float & initial : want) {
        initial = yi(rng);
    }
    std::copy(want.begin(), want.end(), got);

    for (int k = 0; k < K; ++k) {
        // Walk V addresses in reverse in key order as sparse attention can.
        block_q8_0 * row = v.data() + (K - 1 - k)*nb;
        fill_row(row, nb, rng, 1e-2f);
        rows[k].v = row;
        ggml_fa_q8_0_row_scales(row, nb, dv.data() + k*nb);
        for (int t = 0; t < n_state; ++t) {
            const float w = (t + k)%5 == 0 ? 0.0f : wi(rng); // masked for just this state
            rows[k].w[t] = _mm256_set1_ps(w);
            if (t%n_h < nh) {
                for (int d = 0; d < DV; ++d) {
                    const int b = d/QK8_0;
                    want[t*DV + d] += w*(dv[k*nb + b]*(float) row[b].qs[d%QK8_0]);
                }
            }
        }
    }
    if (K == GGML_FA_HC_V_KEYS) {
        ggml_fa_q8_0_vmad_full(nb, n_q, n_h, nh, rows, dv.data(), got);
    } else {
        ggml_fa_q8_0_vmad_keys<K>(nb, n_q, n_h, nh, rows, dv.data(), got);
    }
    if (memcmp(got, want.data(), want.size()*sizeof(float)) != 0) {
        printf("  FAIL vmad keys=%d nb=%d n_q=%d heads=%d/%d: differs from scalar key order\n",
               K, nb, n_q, nh, n_h);
        ++n_fail;
    }
}

// ---- KV-chunk merge (task 041) --------------------------------------------------------------
//
// One (query row, head) over `n_cols` KV columns: the score of every column (-INFINITY = masked)
// and the dequantized V row of every column. The chunk partials are produced with the same online
// softmax update the kernel uses, the merge is ggml_fa_q8_0_hc_merge_state, and the reference is a
// plain double-precision single pass over all columns.
struct merge_case {
    int64_t nb_v;
    int64_t DV;
    int64_t n_cols;
    std::vector<float>              scores;
    std::vector<std::vector<float>> v;
};

static void merge_partials_online(const merge_case & c, int64_t c0, int64_t c1, float * p) {
    float M = -INFINITY;
    float S = 0.0f;
    std::vector<float> VKQ(c.DV, 0.0f);

    for (int64_t k = c0; k < c1; ++k) {
        const float s = c.scores[k];
        if (s == -INFINITY) {
            continue;
        }
        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {
            ms = expf(M - s);
            M = s;
        } else {
            vs = expf(s - M);
        }
        for (int64_t d = 0; d < c.DV; ++d) {
            VKQ[d] = VKQ[d]*ms + vs*c.v[k][d];
        }
        S = S*ms + vs;
    }

    p[0] = M;
    p[1] = S;
    memcpy(p + GGML_FA_HC_PARTIAL_HDR, VKQ.data(), c.DV*sizeof(float));
}

static void attn_ref(const merge_case & c, std::vector<float> & out) {
    float M = -INFINITY;
    for (int64_t k = 0; k < c.n_cols; ++k) {
        if (c.scores[k] != -INFINITY) {
            M = std::max(M, c.scores[k]);
        }
    }

    std::vector<double> V(c.DV, 0.0);
    double S = 0.0;
    for (int64_t k = 0; k < c.n_cols; ++k) {
        if (c.scores[k] == -INFINITY) {
            continue;
        }
        const double w = std::exp((double) c.scores[k] - (double) M);
        S += w;
        for (int64_t d = 0; d < c.DV; ++d) {
            V[d] += w*(double) c.v[k][d];
        }
    }

    out.assign(c.DV, 0.0f);
    if (S != 0.0) {
        for (int64_t d = 0; d < c.DV; ++d) {
            out[d] = (float) (V[d]/S);
        }
    }
}

// chunk the columns the way ggml_fa_q8_0_hc_kv_chunks() does (chunk_rows = ceil(n_cols/n_chunks)),
// merge with the kernel and normalize
static void merge_chunked(const merge_case & c, int64_t n_chunks, std::vector<float> & out) {
    const int64_t chunk_rows = (c.n_cols + n_chunks - 1)/n_chunks;
    const int64_t p_stride   = GGML_FA_HC_PARTIAL_HDR + c.DV;

    aligned_floats partials((size_t) n_chunks*p_stride);
    for (int64_t ck = 0; ck < n_chunks; ++ck) {
        const int64_t i0 = ck*chunk_rows;
        const int64_t i1 = std::min(i0 + chunk_rows, c.n_cols);
        merge_partials_online(c, i0, i1, partials.data() + ck*p_stride);
    }

    aligned_floats VKQ(c.DV);
    float M = -INFINITY;
    float S = 0.0f;
    ggml_fa_q8_0_hc_merge_state(c.nb_v, n_chunks, partials.data(), p_stride, VKQ.data(), &M, &S);

    out.assign(c.DV, 0.0f);
    const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
    for (int64_t d = 0; d < c.DV; ++d) {
        out[d] = VKQ.data()[d]*S_inv;
    }
}

static merge_case make_merge_case(int nb_v, int64_t n_cols, int64_t mask_from, std::mt19937 & rng) {
    merge_case c;
    c.nb_v   = nb_v;
    c.DV     = nb_v*QK8_0;
    c.n_cols = n_cols;
    c.scores.resize(n_cols);
    c.v.resize(n_cols, std::vector<float>(c.DV));

    // logits in the range of a real attention row, V rows as q8_0 dequantizes them
    std::uniform_real_distribution<float> si(-12.0f, 4.0f);
    std::uniform_int_distribution<int>    qi(-127, 127);
    for (int64_t k = 0; k < n_cols; ++k) {
        c.scores[k] = k >= mask_from ? -INFINITY : si(rng);
        for (int64_t d = 0; d < c.DV; ++d) {
            c.v[k][d] = 1e-2f*(float) qi(rng);
        }
    }
    return c;
}

static void test_merge(std::mt19937 & rng) {
    printf("KV-chunk merge: 1..8 chunks vs the single pass, masked chunks skipped\n");

    for (int nb_v : { 1, 2, 16 }) {
        for (int64_t n_cols : { 1, 7, 37, 64 }) {
            // a short visible range with an interior masked gap (kv_rows can do that)
            const int64_t mask_from = n_cols > 4 ? n_cols - 3 : n_cols;
            merge_case c = make_merge_case(nb_v, n_cols, mask_from, rng);
            for (int64_t k = 5; k < std::min(n_cols, (int64_t) 7); ++k) {
                c.scores[k] = -INFINITY;
            }

            std::vector<float> ref;
            attn_ref(c, ref);

            for (int64_t n_chunks : { 1, 2, 3, 5, 8 }) {
                if (n_chunks > n_cols) {
                    continue;
                }
                std::vector<float> got;
                merge_chunked(c, n_chunks, got);
                for (int64_t d = 0; d < c.DV; ++d) {
                    check_close("merge", (size_t) d, got[d], ref[d], 1e-5);
                }
            }

            // 1. n_chunks == 1 reproduces the single-chunk accumulator bit for bit
            {
                const int64_t p_stride = GGML_FA_HC_PARTIAL_HDR + c.DV;
                aligned_floats p(p_stride), got(c.DV);
                merge_partials_online(c, 0, n_cols, p.data());
                float M = 0.0f;
                float S = 0.0f;
                ggml_fa_q8_0_hc_merge_state(c.nb_v, 1, p.data(), p_stride, got.data(), &M, &S);
                if (memcmp(got.data(), p.data() + GGML_FA_HC_PARTIAL_HDR, c.DV*sizeof(float)) != 0) {
                    printf("  FAIL merge identity nb_v=%d n_cols=%lld: 1 chunk != the accumulator\n",
                           nb_v, (long long) n_cols);
                    n_fail++;
                }
                if (memcmp(&M, p.data(), sizeof(float)) != 0 || memcmp(&S, p.data() + 1, sizeof(float)) != 0) {
                    printf("  FAIL merge identity nb_v=%d n_cols=%lld: M/S changed\n", nb_v, (long long) n_cols);
                    n_fail++;
                }
            }

            // 2. fully masked chunks after / in the middle of the contributing ones are skipped:
            //    the merge result is the one of the non-empty chunks only (this is what a longer
            //    K/V tensor of a speculative verification batch adds)
            {
                const int64_t p_stride = GGML_FA_HC_PARTIAL_HDR + c.DV;
                aligned_floats a(4*p_stride), b(4*p_stride);
                merge_partials_online(c, 0, n_cols/2, a.data() + 0*p_stride);
                merge_partials_online(c, n_cols/2, n_cols, a.data() + 1*p_stride);

                merge_partials_online(c, 0, n_cols/2, b.data() + 0*p_stride);
                merge_partials_online(c, n_cols/2, n_cols, b.data() + 1*p_stride);
                // b2/b3: empty chunks (M = -inf, S = 0)
                b.data()[2*p_stride + 0] = -INFINITY;
                b.data()[2*p_stride + 1] = 0.0f;
                b.data()[3*p_stride + 0] = -INFINITY;
                b.data()[3*p_stride + 1] = 0.0f;

                aligned_floats va(c.DV), vb(c.DV);
                float Ma = 0.0f, Sa = 0.0f, Mb = 0.0f, Sb = 0.0f;
                ggml_fa_q8_0_hc_merge_state(c.nb_v, 2, a.data(), p_stride, va.data(), &Ma, &Sa);
                ggml_fa_q8_0_hc_merge_state(c.nb_v, 4, b.data(), p_stride, vb.data(), &Mb, &Sb);
                if (memcmp(va.data(), vb.data(), c.DV*sizeof(float)) != 0 ||
                    memcmp(&Sa, &Sb, sizeof(float)) != 0 || memcmp(&Ma, &Mb, sizeof(float)) != 0) {
                    printf("  FAIL merge masked tail nb_v=%d n_cols=%lld: empty chunks changed the result\n",
                           nb_v, (long long) n_cols);
                    n_fail++;
                }
            }

            // 3. a row with no visible column at all: S = 0 and a zero output
            {
                merge_case z = c;
                for (int64_t k = 0; k < n_cols; ++k) {
                    z.scores[k] = -INFINITY;
                }
                std::vector<float> got;
                merge_chunked(z, 3 > n_cols ? n_cols : 3, got);
                for (int64_t d = 0; d < z.DV; ++d) {
                    if (got[d] != 0.0f) {
                        printf("  FAIL merge all masked nb_v=%d n_cols=%lld: out[%lld] = %.9g\n",
                               nb_v, (long long) n_cols, (long long) d, got[d]);
                        n_fail++;
                        break;
                    }
                }
            }
        }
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

    printf("V mad: 1..4 ordered keys vs bit-exact scalar, including partial head blocks\n");
    for (int nb : { 1, 2, 3, 4, 16, 18 }) {
        for (int nh = 1; nh <= GGML_FA_HC_MAX_HEADS; ++nh) {
            for (int nq = 1; nq <= GGML_FA_HC_MAX_Q; ++nq) {
                test_vmad<1>(nb, nq, nh, nh, rng);
                test_vmad<2>(nb, nq, 8, nh, rng);
                test_vmad<3>(nb, nq, 8, nh, rng);
                test_vmad<4>(nb, nq, 8, nh, rng);
                test_vmad<4>(nb, nq, nh, nh, rng);
            }
        }
    }

    test_merge(rng);

    if (n_fail == 0) {
        printf("%s: all kernel checks passed\n", __FILE__);
        return 0;
    }
    printf("%s: %d checks FAILED\n", __FILE__, n_fail);
    return 1;
#endif
}
