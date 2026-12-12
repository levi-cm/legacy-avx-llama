// task 039: kernel test for ggml/src/ggml-cpu/fa-prefill-snb.h (flash-attention prefill on shared
// q8_0 K/V rows, Sandy Bridge AVX1). Every case runs ggml_fa_pf_run on one work unit and compares it
// with a double-precision softmax(Q K^T * scale + mask) V over the *dequantized* q8_0 rows, with the
// same sink and empty-row conventions as ggml_compute_forward_flash_attn_ext_f16_one_chunk.
//
// Cases: heads 1..32 (incl. non-multiples of 8 and 16), DK/DV pairs of the target models
// (576/512 GLM MLA with V a view of K, 512/512 DSV4.1 with V = K) and of the tiny models, separate V,
// key counts around the tile size, dense / sparse / empty / single-key masks, finite mask biases,
// sinks on and off, large score ranges (online-softmax rescale). Run it under SDE -snb as well.

#include "ggml.h"
#include "fa-prefill-snb.h"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
// Capture synchronous graph-construction assertions before any kernel dispatch.
static std::jmp_buf fa_assert_jump;
static const char * fa_assert_expected;
static bool fa_assert_matched;

static void fa_assert_callback(const char * message) {
    fa_assert_matched = strstr(message, fa_assert_expected) != nullptr;
    std::longjmp(fa_assert_jump, 1);
}

static bool fa_expect_assert(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k,
                             ggml_tensor * v, ggml_tensor * m, const char * expected) {
    fa_assert_expected = expected;
    fa_assert_matched = false;
    const auto prev = ggml_set_abort_callback(fa_assert_callback);
    if (setjmp(fa_assert_jump) == 0) {
        ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f);
    }
    ggml_set_abort_callback(prev);
    return fa_assert_matched;
}

static bool test_fa_shape_contract() {
    ggml_context * ctx = ggml_init({ 64*1024, nullptr, true });
    GGML_ASSERT(ctx);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 96, 3, 6, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 96, 9, 2, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 32, 9, 3, 1);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 12, 4);
    // Independently broadcastable K/V head groups and padded masks are valid.
    bool ok = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f, 0.0f, 0.0f) != nullptr;
    // Indexed attention uses the row-list length rather than the backing cache width.
    ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 5, 1);
    ggml_tensor * indexed_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 5, 4);
    ok &= ggml_flash_attn_ext_rows(ctx, q, k, v, indexed_mask, rows, 1.0f, 0.0f, 0.0f) != nullptr;
    ggml_tensor * bad_v_heads = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 32, 9, 4, 1);
    ggml_tensor * bad_v_rows = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, 32, 8, 3, 1);
    ggml_tensor * bad_m_keys = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 3);
    ggml_tensor * bad_m_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 9, 2);
    ok &= fa_expect_assert(ctx, q, k, bad_v_heads, m, "q->ne[2] % v->ne[2]");
    ok &= fa_expect_assert(ctx, q, k, bad_v_rows, m, "v->ne[1] >= k->ne[1]");
    ok &= fa_expect_assert(ctx, q, k, v, bad_m_keys, "mask->ne[0] >=");
    ok &= fa_expect_assert(ctx, q, k, v, bad_m_rows, "mask->ne[1] >= q->ne[1]");
    ggml_free(ctx);
    printf("fa-shape-contract: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

#if defined(__AVX__)

struct fa_case {
    int64_t nh, dk, dv, n_kv;
    bool    v_is_k;
    int     mask_kind; // 0 dense, 1 sparse 10 %, 2 all hidden, 3 one key, 4 exactly TILE keys, 5 sparse + biases
    bool    sinks;
    float   q_range;
};

static double run_case(const fa_case & c, uint32_t seed, double * max_abs_out, double * max_score_out) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    const int64_t nb_k  = c.dk / QK8_0;
    const int64_t row_b = nb_k * (int64_t) sizeof(block_q8_0);
    const int64_t nb_v  = c.dv / QK8_0;
    const int64_t vrow_b = nb_v * (int64_t) sizeof(block_q8_0);

    // K rows (q8_0) with a row stride larger than the row (like a cache view), V rows separate
    const size_t k_rs = (size_t) row_b + 64;
    const size_t v_rs = (size_t) vrow_b + 32;
    std::vector<uint8_t> kbuf(k_rs * c.n_kv), vbuf(v_rs * c.n_kv);
    std::vector<float> tmp(std::max(c.dk, c.dv));
    for (int64_t i = 0; i < c.n_kv; ++i) {
        for (int64_t d = 0; d < c.dk; ++d) tmp[d] = u(gen);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), kbuf.data() + i*k_rs, 0, 1, c.dk, nullptr);
        for (int64_t d = 0; d < c.dv; ++d) tmp[d] = u(gen);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), vbuf.data() + i*v_rs, 0, 1, c.dv, nullptr);
    }
    // dequantized copies for the reference
    const auto * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    std::vector<float> kf(c.n_kv * c.dk), vf(c.n_kv * c.dv);
    for (int64_t i = 0; i < c.n_kv; ++i) {
        tr->to_float(kbuf.data() + i*k_rs, kf.data() + i*c.dk, c.dk);
        if (c.v_is_k) {
            tr->to_float(kbuf.data() + i*k_rs, tmp.data(), c.dk);
            memcpy(vf.data() + i*c.dv, tmp.data(), c.dv*sizeof(float));
        } else {
            tr->to_float(vbuf.data() + i*v_rs, vf.data() + i*c.dv, c.dv);
        }
    }

    // Q: heads at a stride larger than dk
    const size_t q_hs = (size_t) (c.dk + 8) * sizeof(float);
    std::vector<float> qbuf((c.dk + 8) * c.nh);
    for (auto & x : qbuf) x = c.q_range * u(gen);

    // mask (fp16 bits)
    std::vector<uint16_t> mask(c.n_kv);
    std::vector<float> maskf(c.n_kv);
    std::uniform_real_distribution<float> ub(-4.0f, 0.0f);
    for (int64_t i = 0; i < c.n_kv; ++i) {
        float m = 0.0f;
        switch (c.mask_kind) {
            case 0: m = 0.0f; break;
            case 1: m = (gen() % 10 == 0) ? 0.0f : -INFINITY; break;
            case 2: m = -INFINITY; break;
            case 3: m = (i == c.n_kv/2) ? 0.0f : -INFINITY; break;
            case 4: m = (i % std::max<int64_t>(1, c.n_kv / GGML_FA_PF_TILE) == 0 && i / std::max<int64_t>(1, c.n_kv / GGML_FA_PF_TILE) < GGML_FA_PF_TILE) ? 0.0f : -INFINITY; break;
            case 5: m = (gen() % 3 == 0) ? ub(gen) : -INFINITY; break;
        }
        mask[i]  = ggml_fp32_to_fp16(m);
        maskf[i] = ggml_fp16_to_fp32(mask[i]);
    }

    std::vector<float> sinks(c.nh);
    for (auto & x : sinks) x = 3.0f * u(gen);

    const float scale = 1.0f / sqrtf((float) c.dk);

    // output with a head stride larger than dv
    const size_t out_hs = (size_t) (c.dv + 16) * sizeof(float);
    std::vector<float> out((c.dv + 16) * c.nh, 12345.0f);

    std::vector<float> wbuf(ggml_fa_pf_wsize(c.dk, c.dv) + 8);

    ggml_fa_pf_unit unit;
    unit.q      = qbuf.data();
    unit.q_hs   = q_hs;
    unit.nh     = c.nh;
    unit.dk     = c.dk;
    unit.dv     = c.dv;
    unit.k      = (const char *) kbuf.data();
    unit.k_rs   = k_rs;
    unit.v      = (const char *) vbuf.data();
    unit.v_rs   = v_rs;
    unit.v_is_k = c.v_is_k;
    unit.mask   = mask.data();
    unit.n_kv   = c.n_kv;
    unit.scale  = scale;
    unit.sinks  = c.sinks ? sinks.data() : nullptr;
    unit.out    = out.data();
    unit.out_hs = out_hs;
    // misaligned workspace base on purpose: the kernel aligns it itself
    ggml_fa_pf_run(unit, wbuf.data() + 1);

    if (c.nh == 16) {
        // Cover empty lists, exact capacity and overflow for the same masks as the stream path.
        const int32_t count = (int32_t) std::count_if(mask.begin(), mask.end(), [](uint16_t m) { return m != 0xFC00; });
        std::vector<int32_t> cols(c.n_kv);
        if (ggml_fa_pf_collect_cols(mask.data(), c.n_kv, cols.data(), count) != count) {
            return INFINITY;
        }
        std::vector<float> listed(out.size(), 12345.0f);
        unit.out = listed.data();
        ggml_fa_pf_run(unit, wbuf.data() + 1, cols.data(), count);
        if (memcmp(out.data(), listed.data(), out.size()*sizeof(float)) != 0 ||
            (count > 0 && ggml_fa_pf_collect_cols(mask.data(), c.n_kv, cols.data(), count - 1) != -1)) {
            return INFINITY;
        }
    }

    double max_err = 0.0, max_abs = 0.0, max_score = 0.0;
    std::vector<double> s(c.n_kv), o(c.dv);
    for (int64_t h = 0; h < c.nh; ++h) {
        const float * qh = (const float *) ((const char *) qbuf.data() + h*q_hs);
        double M = -INFINITY;
        for (int64_t i = 0; i < c.n_kv; ++i) {
            if (std::isinf(maskf[i]) && maskf[i] < 0) { s[i] = -INFINITY; continue; }
            double acc = 0.0, aabs = 0.0;
            for (int64_t d = 0; d < c.dk; ++d) {
                acc  += (double) qh[d] * kf[i*c.dk + d];
                aabs += fabs((double) qh[d] * kf[i*c.dk + d]);
            }
            s[i] = acc * scale + maskf[i];
            M = std::max(M, s[i]);
            // fp32 rounding of the score is bounded by eps * sum |q_d k_d| (not by |score|: cancellation)
            max_score = std::max(max_score, aabs * scale + fabs(maskf[i]));
        }
        double L = 0.0;
        std::fill(o.begin(), o.end(), 0.0);
        if (M > -INFINITY) {
            for (int64_t i = 0; i < c.n_kv; ++i) {
                if (s[i] == -INFINITY) continue;
                const double p = exp(s[i] - M);
                L += p;
                for (int64_t d = 0; d < c.dv; ++d) o[d] += p * vf[i*c.dv + d];
            }
        }
        if (c.sinks) {
            const double sk = sinks[h];
            if (sk > M) {
                const double ms = M == -INFINITY ? 0.0 : exp(M - sk);
                for (auto & x : o) x *= ms;
                L = L*ms + 1.0;
            } else {
                L += exp(sk - M);
            }
        }
        const double inv = L == 0.0 ? 0.0 : 1.0 / L;
        const float * got = (const float *) ((const char *) out.data() + h*out_hs);
        for (int64_t d = 0; d < c.dv; ++d) {
            const double ref = o[d] * inv;
            const double e = fabs(ref - got[d]);
            if (!(e <= max_err)) max_err = std::isnan(e) ? INFINITY : std::max(max_err, e);
            max_abs = std::max(max_abs, fabs(ref));
        }
        // the padding between heads must stay untouched
        for (int64_t d = c.dv; d < c.dv + 16; ++d) {
            if (got[d] != 12345.0f) return INFINITY;
        }
    }
    *max_abs_out   = max_abs;
    *max_score_out = max_score;
    return max_err;
}

int main(void) {
    if (!test_fa_shape_contract()) return 1;
    struct dims { int64_t dk, dv; bool v_is_k; };
    const dims dd[] = {
        { 576, 512, true  },  // GLM-5.3 MLA: V = first 512 of the 576-d latent
        { 512, 512, true  },  // DSV4.1 CSA: K = V
        {  64,  64, true  },  // tiny deepseek41
        {  64,  32, true  },  // tiny glm-dsa
        {  96,  64, false },
        { 128, 128, false },  // GQA-style separate V
        {  32,  32, false },
    };
    const int64_t heads[] = { 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32 };
    const int64_t nkvs[]  = { 1, 5, 31, 32, 33, 100, 257, 1000 };

    int n = 0, fails = 0;
    double worst = 0.0;
    uint32_t seed = 1;
    for (const auto & d : dd) {
        for (int64_t nh : heads) {
            for (int64_t n_kv : nkvs) {
                for (int mk = 0; mk < 6; ++mk) {
                    for (int sk = 0; sk < 2; ++sk) {
                        // keep the run short: big shapes only with a subset of the head counts
                        if (d.dk >= 512 && !(nh == 1 || nh == 9 || nh == 16 || nh == 32)) continue;
                        if (d.dk >= 512 && n_kv == 1000 && mk != 1) continue;
                        const float qr = (mk == 0 && sk == 1) ? 40.0f : 1.0f; // big scores: rescale path
                        fa_case c { nh, d.dk, d.dv, n_kv, d.v_is_k, mk, sk == 1, qr };
                        double max_abs = 0.0, max_score = 0.0;
                        const double err = run_case(c, seed++, &max_abs, &max_score);
                        // fp32 scores carry a rounding error proportional to sum |q_d k_d| * scale, which exp()
                        // turns into a relative error of the probabilities: the bound grows with it
                        const double tol = 2e-6 * std::max(1.0, max_abs) * std::max(1.0, max_score / 4.0);
                        ++n;
                        worst = std::max(worst, err / std::max(1.0, max_abs));
                        if (!(err <= tol)) {
                            if (++fails <= 20) {
                                printf("FAIL dk=%lld dv=%lld v_is_k=%d nh=%lld n_kv=%lld mask=%d sinks=%d q_range=%g: max err %.3e (tol %.3e)\n",
                                       (long long) d.dk, (long long) d.dv, (int) d.v_is_k, (long long) nh, (long long) n_kv,
                                       mk, sk, qr, err, tol);
                            }
                        }
                    }
                }
            }
        }
    }
    printf("fa-prefill-snb: %d cases, %d failed, worst max-abs error %.3e (relative to max |out|, >= 1)\n", n, fails, worst);
    return fails == 0 ? 0 : 1;
}

#else

int main(void) {
    printf("fa-prefill-snb: not an AVX build, skipped\n");
    return test_fa_shape_contract() ? 0 : 1;
}

#endif
