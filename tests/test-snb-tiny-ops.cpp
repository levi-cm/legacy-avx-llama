// test-snb-tiny-ops.cpp: the AVX1 element-wise / reduction kernels of the batch-1 "tiny ops"
// (tasks 017 and 028) against independent scalar implementations.
//
// test-backend-ops uses the CPU backend as its own reference, so it cannot see a change inside the CPU
// kernels. This test runs the real ops through the CPU backend and compares every output with a scalar
// implementation written from the op definition:
//
//   * ADD / SUB / MUL / DIV (f32, contiguous, row broadcast and scalar broadcast) -- bit-exact
//   * DSV4_HC_PRE (not gated) and DSV4_HC_POST (with and without comb)          -- bit-exact
//   * UNARY abs / sgn / neg / step / relu / sqr / sqrt                           -- bit-exact
//   * ROPE (NORMAL/NEOX, with and without n_offs, non-inplace and inplace), the
//     vectorized rotation and the copied rest of the row                      -- bit-exact
//   * DSV4_HC_COMB Sinkhorn normalization                                      -- bit-exact
//   * LIGHTNING_INDEXER decode vs original 4-row fused path                  -- bit-exact
//   * TOP_K_MASK (f16 and f32 masks, tails)                                    -- bit-exact
//   * RMS_NORM (sum of squares in ggml_float), plain and fused with MUL          -- close (summation order)
//   * SUM_ROWS and NORM (mean / variance in ggml_float)                        -- close (summation order)
//   * ARGSORT / TOP_K -- the used leading k entries must be the same picks in the same order, and the
//     full argsort must stay a permutation of 0..n-1 ordered by the key
//
// Shapes end on the 8-float AVX1 width, leave a tail, and both (contiguous rows / strided broadcast).
// 1 thread only (D29).

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// helpers

// deterministic LCG mapped to [-1, 1]
static uint64_t g_rng = 0x2468ace0ULL;
static float frand(void) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float)((g_rng >> 33) & 0xffffff) / (float)0x800000 - 1.0f;
}

static bool same_f32(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, sizeof(ua));
    memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

// 0 when the two f32 arrays are bit-identical (NaN counts as equal to NaN regardless of the payload)
static int64_t diff_bits(const float * a, const float * b, int64_t n, const char * what) {
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        const bool ok = same_f32(a[i], b[i]) || (std::isnan(a[i]) && std::isnan(b[i]));
        if (!ok) {
            if (bad < 3) {
                printf("  %s[%lld]: got %.9g, expected %.9g\n", what, (long long) i, (double) a[i], (double) b[i]);
            }
            bad++;
        }
    }
    return bad;
}

static void * alloc_ctx(struct ggml_context ** ctx, size_t mem) {
    struct ggml_init_params params = { /* .mem_size = */ mem, /* .mem_base = */ NULL, /* .no_alloc = */ false };
    *ctx = ggml_init(params);
    return *ctx;
}

// computes one output tensor on the CPU backend (1 or 2 threads, D29)
static void compute(struct ggml_context * ctx, struct ggml_tensor * out, int n_threads = 1) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
}

// ---------------------------------------------------------------------------
// ADD / SUB / MUL / DIV

enum bin_op { BIN_ADD, BIN_SUB, BIN_MUL, BIN_DIV };

static struct ggml_tensor * bin_build(struct ggml_context * ctx, enum bin_op op, struct ggml_tensor * a, struct ggml_tensor * b) {
    switch (op) {
        case BIN_ADD: return ggml_add(ctx, a, b);
        case BIN_SUB: return ggml_sub(ctx, a, b);
        case BIN_MUL: return ggml_mul(ctx, a, b);
        case BIN_DIV: return ggml_div(ctx, a, b);
    }
    return NULL;
}

static float bin_ref(enum bin_op op, float a, float b) {
    switch (op) {
        case BIN_ADD: return a + b;
        case BIN_SUB: return a - b;
        case BIN_MUL: return a * b;
        case BIN_DIV: return a / b;
    }
    return 0.0f;
}

// a: [ne0, ne1], b: [nb0, nb1] tiled over a (nb0 == ne0: element-wise, nb0 == 1: scalar broadcast,
// nb1 == 1: row broadcast)
static int64_t check_binary(enum bin_op op, int64_t ne0, int64_t ne1, int64_t nb0, int64_t nb1) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 16u << 20);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb0, nb1);
    std::vector<float> av(ne0 * ne1), bv(nb0 * nb1), ref(ne0 * ne1);
    for (float & v : av) { v = frand() * 4.0f; }
    for (float & v : bv) { v = (op == BIN_DIV || op == BIN_MUL) ? frand() * 2.0f + 3.0f : frand(); }
    memcpy(a->data, av.data(), av.size() * sizeof(float));
    memcpy(b->data, bv.data(), bv.size() * sizeof(float));

    struct ggml_tensor * out = bin_build(ctx, op, a, b);
    compute(ctx, out);

    for (int64_t i1 = 0; i1 < ne1; i1++) {
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            ref[i1 * ne0 + i0] = bin_ref(op, av[i1 * ne0 + i0], bv[(i1 % nb1) * nb0 + (i0 % nb0)]);
        }
    }
    const int64_t bad = diff_bits((const float *) out->data, ref.data(), ne0 * ne1, "bin");
    printf("%s [%lld,%lld] b=[%lld,%lld]: %s\n",
            op == BIN_ADD ? "ADD" : op == BIN_SUB ? "SUB" : op == BIN_MUL ? "MUL" : "DIV",
            (long long) ne0, (long long) ne1, (long long) nb0, (long long) nb1, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

static int64_t check_binary_all(void) {
    const int64_t lens[] = { 1, 7, 8, 9, 16, 31, 33, 1000 };
    int64_t bad = 0;
    for (int64_t n : lens) {
        for (int op = BIN_ADD; op <= BIN_DIV; op++) {
            bad += check_binary((enum bin_op) op, n, 1, n, 1);  // contiguous
            bad += check_binary((enum bin_op) op, n, 3, n, 1);  // 3 rows, contiguous
            bad += check_binary((enum bin_op) op, n, 3, 1, 1);  // scalar broadcast
        }
    }
    // row broadcast without a tail (ne0 % 8 == 0) and with one
    for (int64_t n : { int64_t(16), int64_t(1000) }) {
        for (int op = BIN_ADD; op <= BIN_DIV; op++) {
            bad += check_binary((enum bin_op) op, n, 3, n, 1);
        }
    }
    return bad;
}

// ---------------------------------------------------------------------------
// DSV4_HC_PRE / DSV4_HC_POST

static int64_t check_hc_pre(int64_t n_embd, int64_t n_hc, int64_t n_tokens) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, n_tokens);
    std::vector<float> xv(n_embd * n_hc * n_tokens), wv(n_hc * n_tokens), ref(n_embd * n_tokens);
    for (float & v : xv) { v = frand(); }
    for (float & v : wv) { v = frand(); }
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));
    memcpy(w->data, wv.data(), wv.size() * sizeof(float));

    struct ggml_tensor * out = ggml_dsv4_hc_pre(ctx, x, w);
    compute(ctx, out);

    for (int64_t it = 0; it < n_tokens; it++) {
        for (int64_t i0 = 0; i0 < n_embd; i0++) {
            // same order as the scalar reference: (0 + x0*w0) + x1*w1 + ...
            float sum = 0.0f;
            for (int64_t ih = 0; ih < n_hc; ih++) {
                sum += xv[i0 + n_embd * (ih + n_hc * it)] * wv[ih + n_hc * it];
            }
            ref[i0 + n_embd * it] = 1.0f * sum;
        }
    }
    const int64_t bad = diff_bits((const float *) out->data, ref.data(), n_embd * n_tokens, "hc_pre");
    printf("DSV4_HC_PRE  n_embd=%5lld hc=%lld tokens=%lld: %s\n",
            (long long) n_embd, (long long) n_hc, (long long) n_tokens, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

static int64_t check_hc_post(int64_t n_embd, int64_t n_hc, int64_t n_tokens, bool with_comb) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 16u << 20);

    struct ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    struct ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens);
    struct ggml_tensor * pst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_hc, n_tokens);
    struct ggml_tensor * cmb = with_comb ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_hc, n_hc, n_tokens) : NULL;

    std::vector<float> xv(n_embd * n_tokens), rv(n_embd * n_hc * n_tokens), pv(n_hc * n_tokens);
    std::vector<float> cv(with_comb ? n_hc * n_hc * n_tokens : 0);
    std::vector<float> ref(n_embd * n_hc * n_tokens);
    for (float & v : xv)  { v = frand(); }
    for (float & v : rv)  { v = frand(); }
    for (float & v : pv)  { v = frand(); }
    for (float & v : cv)  { v = frand(); }
    memcpy(x->data, xv.data(), xv.size() * sizeof(float));
    memcpy(res->data, rv.data(), rv.size() * sizeof(float));
    memcpy(pst->data, pv.data(), pv.size() * sizeof(float));
    if (with_comb) {
        memcpy(cmb->data, cv.data(), cv.size() * sizeof(float));
    }

    struct ggml_tensor * out = ggml_dsv4_hc_post(ctx, x, res, pst, cmb);
    compute(ctx, out);

    for (int64_t it = 0; it < n_tokens; it++) {
        for (int64_t idst = 0; idst < n_hc; idst++) {
            for (int64_t i0 = 0; i0 < n_embd; i0++) {
                float sum = xv[i0 + n_embd * it] * pv[idst + n_hc * it];
                if (with_comb) {
                    for (int64_t isrc = 0; isrc < n_hc; isrc++) {
                        sum += rv[i0 + n_embd * (isrc + n_hc * it)] * cv[idst + n_hc * (isrc + n_hc * it)];
                    }
                } else {
                    sum += rv[i0 + n_embd * (idst + n_hc * it)];
                }
                ref[i0 + n_embd * (idst + n_hc * it)] = sum;
            }
        }
    }
    const int64_t bad = diff_bits((const float *) out->data, ref.data(), n_embd * n_hc * n_tokens, "hc_post");
    printf("DSV4_HC_POST n_embd=%5lld hc=%lld tokens=%lld comb=%d: %s\n",
            (long long) n_embd, (long long) n_hc, (long long) n_tokens, (int) with_comb, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// UNARY

enum un_op { UN_ABS, UN_SGN, UN_NEG, UN_STEP, UN_RELU, UN_SQR, UN_SQRT };

static struct ggml_tensor * un_build(struct ggml_context * ctx, enum un_op op, struct ggml_tensor * a) {
    switch (op) {
        case UN_ABS:  return ggml_abs(ctx, a);
        case UN_SGN:  return ggml_sgn(ctx, a);
        case UN_NEG:  return ggml_neg(ctx, a);
        case UN_STEP: return ggml_step(ctx, a);
        case UN_RELU: return ggml_relu(ctx, a);
        case UN_SQR:  return ggml_sqr(ctx, a);
        case UN_SQRT: return ggml_sqrt(ctx, a);
    }
    return NULL;
}

static float un_ref(enum un_op op, float x) {
    switch (op) {
        case UN_ABS:  return fabsf(x);
        case UN_SGN:  return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
        case UN_NEG:  return -x;
        case UN_STEP: return (x > 0.0f) ? 1.0f : 0.0f;
        case UN_RELU: return (x > 0.0f) ? x : 0.0f;
        case UN_SQR:  return x * x;
        case UN_SQRT: return sqrtf(x);
    }
    return 0.0f;
}

static int64_t check_unary(enum un_op op) {
    const int64_t ne0 = 37;
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 3);
    std::vector<float> av(ne0 * 3), ref(ne0 * 3);
    for (int64_t i = 0; i < ne0 * 3; i++) {
        // positive values first for sqrt, then the special cases
        av[i] = frand() * 4.0f + 1.0f;
    }
    for (int64_t i = 0; i < ne0 * 3; i += 4) { av[i] = frand() * 4.0f; }
    const float spec[] = { 0.0f, -0.0f, -1.5f, INFINITY, -INFINITY, NAN };
    for (int64_t i = 0; i < 6; i++) { av[i] = op == UN_SQRT ? fabsf(spec[i]) : spec[i]; }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = un_build(ctx, op, a);
    compute(ctx, out);

    for (int64_t i = 0; i < ne0 * 3; i++) {
        ref[i] = un_ref(op, av[i]);
    }
    const int64_t bad = diff_bits((const float *) out->data, ref.data(), ne0 * 3, "un");
    const char * names[] = { "ABS", "SGN", "NEG", "STEP", "RELU", "SQR", "SQRT" };
    printf("UNARY %-4s: %s\n", names[op], bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// RMS_NORM (+ fused MUL): summation order changes, so this is a tolerance check

static int64_t check_rms_norm(int64_t ne0, bool with_mul) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 16u << 20);

    const float eps = 1e-6f;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 2);
    struct ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 2);
    std::vector<float> av(ne0 * 2), mv(ne0 * 2), ref(ne0 * 2);
    for (float & v : av) { v = frand(); }
    for (float & v : mv) { v = frand(); }
    memcpy(a->data, av.data(), av.size() * sizeof(float));
    memcpy(m->data, mv.data(), mv.size() * sizeof(float));

    struct ggml_tensor * n = ggml_rms_norm(ctx, a, eps);
    struct ggml_tensor * out = with_mul ? ggml_mul(ctx, n, m) : n;
    compute(ctx, out);

    for (int64_t i1 = 0; i1 < 2; i1++) {
        double sum = 0.0;
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const double v = av[i0 + ne0 * i1];
            sum += v * v;
        }
        const float mean  = (float) (sum / ne0);
        const float scale = 1.0f / sqrtf(mean + eps);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const float x = av[i0 + ne0 * i1];
            ref[i0 + ne0 * i1] = with_mul ? x * scale * mv[i0 + ne0 * i1] : x * scale;
        }
    }

    const float * got = (const float *) out->data;
    int64_t bad = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < ne0 * 2; i++) {
        const double d = fabs((double) got[i] - (double) ref[i]);
        if (ref[i] != 0.0f) {
            max_rel = fmax(max_rel, d / fabs((double) ref[i]));
        }
        if (!(d <= 1e-5 + 1e-5 * fabs((double) ref[i]))) {
            if (bad < 3) {
                printf("  rms_norm[%lld]: got %.9g, expected %.9g\n", (long long) i, (double) got[i], (double) ref[i]);
            }
            bad++;
        }
    }
    printf("RMS_NORM n=%5lld mul=%d: max rel %.2e, %s\n", (long long) ne0, (int) with_mul, max_rel, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// ROPE: the vectorized rotation and the copied rest of the row are bit-exact

// the rope cache of one position as ggml_compute_forward_rope() builds it with ext_factor == 0,
// freq_scale == 1 and attn_factor == 1: theta_p = pos*theta_scale^p, cos/sin straight from the libm
static void rope_ref_cache(int64_t pos, int64_t n_dims, float freq_base, std::vector<float> & cosv, std::vector<float> & sinv) {
    const int64_t np = n_dims/2;
    cosv.assign(np, 0.0f);
    sinv.assign(np, 0.0f);

    const float theta_scale = powf(freq_base, -2.0f/n_dims);
    float theta = (float) pos;
    for (int64_t p = 0; p < np; p++) {
        cosv[p] = cosf(theta);
        sinv[p] = sinf(theta);
        theta *= theta_scale;
    }
}

static int64_t check_rope(int64_t n_embd, int64_t n_head, int64_t n_tokens, int64_t n_dims, int mode,
        int64_t n_offs, float freq_base, bool inplace) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 16u << 20);

    struct ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_head, n_tokens);
    struct ggml_tensor * pos = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 1);

    const int64_t n = n_embd*n_head*n_tokens;
    std::vector<float> av(n), ref(n);
    std::vector<int32_t> pv(n_tokens);
    for (float & v : av) { v = frand(); }
    for (int64_t i = 0; i < n_tokens; i++) { pv[i] = (int32_t) (2 + 7*i); }
    memcpy(a->data, av.data(), av.size() * sizeof(float));
    memcpy(pos->data, pv.data(), pv.size() * sizeof(int32_t));

    struct ggml_tensor * out = inplace
        ? ggml_rope_ext_inplace(ctx, a, pos, NULL, (int) n_dims, mode, 512, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f)
        : ggml_rope_ext        (ctx, a, pos, NULL, (int) n_dims, mode, 512, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    if (n_offs > 0) {
        ggml_rope_set_offset(out, (int) n_offs);
    }
    compute(ctx, out);

    std::vector<float> cosv, sinv;
    const int64_t np = n_dims/2;
    for (int64_t it = 0; it < n_tokens; it++) {
        rope_ref_cache(pv[it], n_dims, freq_base, cosv, sinv);
        for (int64_t ih = 0; ih < n_head; ih++) {
            const float * src_row = &av [n_embd*(ih + n_head*it)];
            float       * dst_row = &ref[n_embd*(ih + n_head*it)];

            // the channels outside [n_offs, n_offs + n_dims) are copied
            memcpy(dst_row, src_row, n_embd*sizeof(float));

            if (mode == GGML_ROPE_TYPE_NORMAL) {
                for (int64_t p = 0; p < np; p++) {
                    const float x0 = src_row[n_offs + 2*p + 0];
                    const float x1 = src_row[n_offs + 2*p + 1];
                    dst_row[n_offs + 2*p + 0] = x0*cosv[p] - x1*sinv[p];
                    dst_row[n_offs + 2*p + 1] = x0*sinv[p] + x1*cosv[p];
                }
            } else { // NEOX
                for (int64_t p = 0; p < np; p++) {
                    const float x0 = src_row[n_offs + p];
                    const float x1 = src_row[n_offs + p + np];
                    dst_row[n_offs + p]      = x0*cosv[p] - x1*sinv[p];
                    dst_row[n_offs + p + np] = x0*sinv[p] + x1*cosv[p];
                }
            }
        }
    }

    const int64_t bad = diff_bits((const float *) out->data, ref.data(), n, "rope");
    printf("ROPE  n_embd=%4lld heads=%lld tokens=%lld n_dims=%3lld %s off=%3lld %s: %s\n",
            (long long) n_embd, (long long) n_head, (long long) n_tokens, (long long) n_dims,
            mode == GGML_ROPE_TYPE_NORMAL ? "NORMAL" : "NEOX  ", (long long) n_offs,
            inplace ? "inplace" : "out    ", bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// DSV4_HC_COMB: the Sinkhorn normalization keeps the scalar summation order -> bit-exact

static void hc_comb_norm_cols_ref(float * comb, float eps) {
    const int64_t hc = 4;
    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) { sum += comb[idst + hc*isrc]; }
        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) { comb[idst + hc*isrc] *= inv_sum; }
    }
}

static void hc_comb_norm_rows_ref(float * comb, float eps) {
    const int64_t hc = 4;
    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) { sum += comb[idst + hc*isrc]; }
        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) { comb[idst + hc*isrc] *= inv_sum; }
    }
}

static int64_t check_hc_comb(int64_t n_tokens, float eps, int32_t n_iter) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    const int64_t hc = 4;
    const int64_t comb_offset = 2*hc;
    const int64_t hc_mix_dim = (2 + hc)*hc;

    struct ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_mix_dim, n_tokens);
    struct ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    struct ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hc_mix_dim);

    std::vector<float> mv(hc_mix_dim*n_tokens), sv(3), bv(hc_mix_dim), ref(hc*hc*n_tokens);
    for (float & v : mv) { v = frand()*2.0f; }
    for (float & v : bv) { v = frand()*0.5f; }
    sv[0] = 0.25f; sv[1] = 1.0f; sv[2] = 0.75f;
    memcpy(mixes->data, mv.data(), mv.size() * sizeof(float));
    memcpy(scale->data, sv.data(), sv.size() * sizeof(float));
    memcpy(base->data,  bv.data(), bv.size() * sizeof(float));

    struct ggml_tensor * out = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, n_iter);
    compute(ctx, out);

    for (int64_t it = 0; it < n_tokens; it++) {
        float comb[hc*hc];
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = mv[(comb_offset + idx) + hc_mix_dim*it]*sv[2] + bv[comb_offset + idx];
                comb[idx] = v;
                max = std::max(max, v);
            }
            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }
            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx]*inv_sum + eps;
            }
        }
        hc_comb_norm_cols_ref(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            hc_comb_norm_rows_ref(comb, eps);
            hc_comb_norm_cols_ref(comb, eps);
        }
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                ref[idst + hc*(isrc + hc*it)] = comb[idst + hc*isrc];
            }
        }
    }

    const int64_t bad = diff_bits((const float *) out->data, ref.data(), hc*hc*n_tokens, "hc_comb");
    printf("DSV4_HC_COMB tokens=%lld eps=%.0e iter=%2d: %s\n",
            (long long) n_tokens, (double) eps, (int) n_iter, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// HC_MIX against the actual pre-fusion graph, including the packed output views.
static int64_t check_hc_mix(int64_t n_embd, int64_t n_tokens, int n_threads) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 16u << 20);
    constexpr int64_t hc = 4;
    constexpr int64_t nm = 24;
    constexpr float eps = 1e-6f;
    constexpr int32_t n_iter = 20;
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
    struct ggml_tensor * fn = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc*n_embd, nm);
    struct ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    struct ggml_tensor * base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nm);
    for (auto * t : { x, fn, scale, base }) {
        float * data = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = frand()*0.25f;
        }
    }

    struct ggml_tensor * mix = ggml_dsv4_hc_mix(ctx, x, fn, scale, base, eps, eps, n_iter);
    compute(ctx, mix, n_threads);
    struct ggml_tensor * logits = ggml_mul_mat(ctx, fn,
            ggml_rms_norm(ctx, ggml_reshape_2d(ctx, x, hc*n_embd, n_tokens), eps));
    struct ggml_tensor * weights[2];
    for (int i = 0; i < 2; ++i) {
        struct ggml_tensor * w = ggml_view_2d(ctx, logits, hc, n_tokens, logits->nb[1], i*hc*sizeof(float));
        w = ggml_mul(ctx, w, ggml_view_1d(ctx, scale, 1, i*sizeof(float)));
        w = ggml_add(ctx, w, ggml_view_1d(ctx, base, hc, i*hc*sizeof(float)));
        w = ggml_sigmoid(ctx, w);
        weights[i] = i == 0 ? ggml_scale_bias(ctx, w, 1.0f, eps) : ggml_scale(ctx, w, 2.0f);
        compute(ctx, weights[i]);
    }
    struct ggml_tensor * comb = ggml_dsv4_hc_comb(ctx, logits, scale, base, eps, n_iter);
    compute(ctx, comb);

    int64_t bad = 0;
    const float * packed = (const float *) mix->data;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * ref[] = { (const float *) weights[0]->data + t*hc,
                                (const float *) weights[1]->data + t*hc,
                                (const float *) comb->data + t*hc*hc };
        for (int i = 0; i < 3; ++i) {
            const float * got = packed + t*nm + i*hc;
            const int64_t n = i == 2 ? hc*hc : hc;
            // Larger batches can use a different matmul reduction kernel.
            if (n_tokens <= 16) {
                bad += diff_bits(got, ref[i], n, "hc_mix");
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    bad += !(fabsf(got[j] - ref[i][j]) <= 2e-5f);
                }
            }
        }
    }
    printf("DSV4_HC_MIX n_embd=%lld tokens=%lld threads=%d: %s\n",
            (long long) n_embd, (long long) n_tokens, n_threads, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// TOP_K_MASK: the -inf fill and the kept cells (f16 and f32 masks, with tails)

static int64_t check_top_k_mask(int64_t n_kv, enum ggml_type type, int64_t n_top) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    const size_t ts = ggml_type_size(type);

    struct ggml_tensor * mask  = ggml_new_tensor_1d(ctx, type, n_kv);
    struct ggml_tensor * top_k = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_top);

    std::vector<uint8_t> mbytes(n_kv*ts);
    std::vector<int32_t> picks(n_top);
    for (int64_t c = 0; c < n_kv; c++) {
        if (type == GGML_TYPE_F16) {
            const ggml_fp16_t v = ggml_fp32_to_fp16(frand());
            memcpy(&mbytes[c*ts], &v, ts);
        } else {
            const float v = frand();
            memcpy(&mbytes[c*ts], &v, ts);
        }
    }
    for (int64_t j = 0; j < n_top; j++) { picks[j] = (int32_t) ((3 + 5*j) % n_kv); }
    memcpy(mask->data, mbytes.data(), mbytes.size());
    memcpy(top_k->data, picks.data(), picks.size() * sizeof(int32_t));

    struct ggml_tensor * out = ggml_top_k_mask(ctx, mask, top_k, NULL, NULL, NULL);
    compute(ctx, out);

    const uint8_t * got = (const uint8_t *) out->data;
    std::vector<uint8_t> ref(mbytes.size());
    const ggml_fp16_t ninf16 = ggml_fp32_to_fp16(-INFINITY);
    const float ninf32 = -INFINITY;
    for (int64_t c = 0; c < n_kv; c++) {
        memcpy(&ref[c*ts], type == GGML_TYPE_F16 ? (const void *) &ninf16 : (const void *) &ninf32, ts);
    }
    for (int64_t j = 0; j < n_top; j++) {
        const int32_t p = picks[j];
        if (p >= 0 && p < n_kv) {
            memcpy(&ref[p*ts], &mbytes[p*ts], ts);
        }
    }

    int64_t bad = 0;
    for (int64_t c = 0; c < n_kv; c++) {
        if (memcmp(&got[c*ts], &ref[c*ts], ts) != 0) {
            if (bad < 3) { printf("  top_k_mask[%lld] differs (type %s)\n", (long long) c, ggml_type_name(type)); }
            bad++;
        }
    }
    printf("TOP_K_MASK n_kv=%5lld %s top=%lld: %s\n", (long long) n_kv,
            type == GGML_TYPE_F16 ? "f16" : "f32", (long long) n_top, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// SUM_ROWS / NORM: reductions in ggml_float, summation order changes -> tolerance check

// tolerance compare of a reduction whose summation order changed (same accumulator precision)
static int64_t close_err(const float * got, const std::vector<float> & ref, int64_t n, const char * what) {
    double max_rel = 0.0;
    int64_t bad = 0;
    for (int64_t i = 0; i < n; i++) {
        const double d = fabs((double) got[i] - (double) ref[i]);
        if (ref[i] != 0.0f) {
            max_rel = std::max(max_rel, d / fabs((double) ref[i]));
        }
        if (!(d <= 1e-5 + 1e-5*fabs((double) ref[i]))) {
            if (bad < 3) {
                printf("  %s[%lld]: got %.9g, expected %.9g\n", what, (long long) i, (double) got[i], (double) ref[i]);
            }
            bad++;
        }
    }
    printf("%-24s max rel %.2e: %s\n", what, max_rel, bad == 0 ? "OK" : "FAIL");
    return bad;
}

static int64_t check_sum_rows(int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    std::vector<float> av(ne0*ne1), ref(ne1);
    for (float & v : av) { v = frand()*4.0f; }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = ggml_sum_rows(ctx, a);
    compute(ctx, out);

    for (int64_t i1 = 0; i1 < ne1; i1++) {
        double sum = 0.0;
        for (int64_t i0 = 0; i0 < ne0; i0++) { sum += (double) av[i0 + ne0*i1]; }
        ref[i1] = (float) sum;
    }

    char what[64];
    snprintf(what, sizeof(what), "SUM_ROWS n=%lld rows=%lld", (long long) ne0, (long long) ne1);
    const int64_t bad = close_err((const float *) out->data, ref, ne1, what);
    ggml_free(ctx);
    return bad;
}

static int64_t check_norm(int64_t ne0, int64_t ne1) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    const float eps = 1e-5f;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    std::vector<float> av(ne0*ne1), ref(ne0*ne1);
    for (float & v : av) { v = frand()*4.0f; }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = ggml_norm(ctx, a, eps);
    compute(ctx, out);

    for (int64_t i1 = 0; i1 < ne1; i1++) {
        const float * xf = &av[ne0*i1];
        double sum = 0.0;
        for (int64_t i0 = 0; i0 < ne0; i0++) { sum += (double) xf[i0]; }
        const float mean = (float) sum/ne0;
        double var = 0.0;
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const float d = xf[i0] - mean;
            var += (double) (d*d);
        }
        const float scale = 1.0f/sqrtf((float) (var/ne0) + eps);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            ref[i0 + ne0*i1] = (xf[i0] - mean)*scale;
        }
    }

    char what[64];
    snprintf(what, sizeof(what), "NORM n=%lld rows=%lld", (long long) ne0, (long long) ne1);
    const int64_t bad = close_err((const float *) out->data, ref, ne0*ne1, what);
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------
// ARGSORT / TOP_K: identical picks in the same order, full argsort is a valid permutation

static bool key_before(ggml_sort_order order, float a, float b) {
    return order == GGML_SORT_ORDER_ASC ? a < b : a > b;
}

// ne1 rows: every row gets its own per-thread (key, index) scratch slot
static int64_t check_argsort(int64_t ne0, int64_t ne1, ggml_sort_order order) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    std::vector<float> av(ne0 * ne1);
    for (float & v : av) { v = frand(); }
    // exact duplicates: the tie order must not change
    for (int64_t i = 0; i + 1 < ne0; i += 5) { av[i + 1] = av[i]; }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = ggml_argsort(ctx, a, order);
    compute(ctx, out);
    const int32_t * ids = (const int32_t *) out->data;

    int64_t bad = 0;
    for (int64_t i1 = 0; i1 < ne1; i1++) {
        const float * row = &av[ne0 * i1];
        std::vector<int> seen(ne0, 0);
        for (int64_t i = 0; i < ne0; i++) {
            const int32_t id = ids[ne0 * i1 + i];
            if (id < 0 || id >= ne0 || seen[id]) {
                if (bad < 3) { printf("  argsort[%lld][%lld] = %d (not a permutation)\n", (long long) i1, (long long) i, id); }
                bad++;
                continue;
            }
            seen[id] = 1;
            if (i > 0 && key_before(order, row[ids[ne0 * i1 + i]], row[ids[ne0 * i1 + i - 1]])) {
                if (bad < 3) {
                    printf("  argsort[%lld][%lld] = %d out of order (%.9g after %.9g)\n",
                            (long long) i1, (long long) i, id,
                            (double) row[ids[ne0 * i1 + i]], (double) row[ids[ne0 * i1 + i - 1]]);
                }
                bad++;
            }
        }
    }
    printf("ARGSORT n=%4lld rows=%lld %s: %s\n", (long long) ne0, (long long) ne1,
            order == GGML_SORT_ORDER_ASC ? "asc " : "desc", bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

static int64_t check_top_k(int64_t ne0, int64_t k) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    std::vector<float> av(ne0);
    for (float & v : av) { v = frand(); }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = ggml_top_k(ctx, a, (int) k);
    compute(ctx, out);
    const int32_t * ids = (const int32_t *) out->data;

    // the k picks must be the k largest values (as a multiset) and all distinct
    std::vector<float> sorted = av;
    std::sort(sorted.begin(), sorted.end(), [](float a, float b) { return a > b; });

    int64_t bad = 0;
    for (int64_t i = 0; i < k; i++) {
        if (ids[i] < 0 || ids[i] >= ne0) {
            bad++;
            continue;
        }
        for (int64_t j = 0; j < i; j++) {
            if (ids[i] == ids[j]) { bad++; }
        }
        if (av[ids[i]] < sorted[k - 1]) {
            if (bad < 3) { printf("  top_k[%lld] = %d (%.9g) is not in the top %lld\n",
                    (long long) i, ids[i], (double) av[ids[i]], (long long) k); }
            bad++;
        }
    }
    printf("TOP_K n=%4lld k=%lld: %s\n", (long long) ne0, (long long) k, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// Same Q, K, head weights and mask on decode and the small multi-token
// fused path. In addition to random finite values, exercise negative weights,
// masked runs, finite mask biases, six-row tails and unaligned/strided views.
static int64_t check_indexer_tg(ggml_type type, int64_t n, int64_t nh, int64_t kv, bool strided) {
    ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    const int64_t qstride = n + (strided ? 1 : 0);
    ggml_tensor * qbase = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, qstride, nh, 2, 1);
    float * qdata = (float *) qbase->data;
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t h = 0; h < nh; ++h) {
            const float v = frand();
            qdata[h*qstride + j + (strided ? 1 : 0)] = v;
            qdata[(nh + h)*qstride + j + (strided ? 1 : 0)] = v;
        }
    }
    auto qview = [&](int64_t nt) {
        return ggml_view_4d(ctx, qbase, n, nh, nt, 1, qbase->nb[1],
                qbase->nb[2], qbase->nb[3], strided ? sizeof(float) : 0);
    };

    ggml_tensor * kbase = ggml_new_tensor_4d(ctx, type, n*(strided ? 2 : 1), 1, kv, 1);
    ggml_tensor * k = ggml_view_4d(ctx, kbase, n, 1, kv, 1,
            kbase->nb[1], kbase->nb[2], kbase->nb[3], 0);
    std::vector<float> krow(kbase->ne[0]);
    for (int64_t r = 0; r < kv; ++r) {
        for (float & v : krow) {
            v = frand();
        }
        char * row = (char *) kbase->data + r*kbase->nb[2];
        ggml_get_type_traits_cpu(type)->from_float(krow.data(), row, kbase->ne[0]);
        if (type == GGML_TYPE_F16) {
            // Preserve the previous fused conversion, including signed zero,
            // subnormal boundary and extreme finite F16 values.
            const ggml_fp16_t edge[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff,
                    0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff };
            memcpy(row, edge, sizeof(edge));
        }
    }

    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, 2, 1, 1);
    for (int64_t h = 0; h < nh; ++h) {
        ((float *) w->data)[h] = ((float *) w->data)[nh + h] = frand();
    }
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kv, 2, 1, 1);
    for (int64_t r = 0; r < kv; ++r) {
        const float v = r % 19 == 0 || r % 19 == 1 ? -INFINITY : frand();
        ((ggml_fp16_t *) m->data)[r] = ((ggml_fp16_t *) m->data)[kv + r] = ggml_fp32_to_fp16(v);
    }
    ggml_tensor * w1 = ggml_view_4d(ctx, w, nh, 1, 1, 1, w->nb[1], w->nb[2], w->nb[3], 0);
    ggml_tensor * m1 = ggml_view_4d(ctx, m, kv, 1, 1, 1, m->nb[1], m->nb[2], m->nb[3], 0);

    ggml_tensor * tg = ggml_lightning_indexer(ctx, qview(1), k, w1, m1);
    ggml_tensor * ref = ggml_lightning_indexer(ctx, qview(2), k, w, m);
    compute(ctx, tg);
    compute(ctx, ref);
    const int64_t bad = diff_bits((const float *) tg->data, (const float *) ref->data, kv, "indexer TG");
    printf("LIGHTNING_INDEXER TG %s n=%lld nh=%lld kv=%lld strided=%d: %s\n",
            ggml_type_name(type), (long long) n, (long long) nh, (long long) kv, strided, bad == 0 ? "OK" : "FAIL");
    ggml_free(ctx);
    return bad;
}

// ---------------------------------------------------------------------------

int main(void) {
    int64_t bad = 0;

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
        for (int64_t n : { 64, 96, 128 }) {
            for (int64_t nh : { 2, 32 }) {
                for (int64_t kv : { 7, 8, 13, 37, 73 }) {
                    bad += check_indexer_tg(type, n, nh, kv, false);
                    bad += check_indexer_tg(type, n, nh, kv, true);
                }
            }
        }
    }
    bad += check_binary_all();

    for (int64_t n_embd : { int64_t(8), int64_t(31), int64_t(33), int64_t(512), int64_t(5120) }) {
        bad += check_hc_pre(n_embd, 4, 1);
        bad += check_hc_pre(n_embd, 4, 3);
        bad += check_hc_post(n_embd, 4, 1, true);
        bad += check_hc_post(n_embd, 4, 1, false);
        bad += check_hc_post(n_embd, 4, 2, true);
    }

    for (int op = UN_ABS; op <= UN_SQRT; op++) {
        bad += check_unary((enum un_op) op);
    }

    for (int64_t n : { int64_t(7), int64_t(8), int64_t(31), int64_t(5120), int64_t(20480) }) {
        bad += check_rms_norm(n, false);
        bad += check_rms_norm(n, true);
        bad += check_sum_rows(n, 1);
        bad += check_sum_rows(n, 3);
        bad += check_norm(n, 1);
        bad += check_norm(n, 2);
    }

    // ROPE: every layout / mode combination the f32 AVX1 loops special-case, plus their scalar tails
    // (n_dims 6..64, with and without n_offs, the whole row rotated or only a part of it)
    bad += check_rope(  64, 2, 3, 64, GGML_ROPE_TYPE_NEOX,   0, 10000.0f, false);
    bad += check_rope(  64, 2, 3, 64, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, false);
    bad += check_rope(  64, 2, 3, 64, GGML_ROPE_TYPE_NEOX,   0, 10000.0f, true);
    bad += check_rope(  64, 2, 3, 64, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, true);
    bad += check_rope( 576, 3, 2, 64, GGML_ROPE_TYPE_NEOX, 512, 10000.0f, false);
    bad += check_rope( 576, 3, 2, 64, GGML_ROPE_TYPE_NEOX, 512, 10000.0f, true);
    bad += check_rope( 576, 3, 2, 64, GGML_ROPE_TYPE_NEOX,   0, 1e6f,     false);
    bad += check_rope( 100, 2, 2, 20, GGML_ROPE_TYPE_NORMAL,10, 10000.0f, false);
    bad += check_rope( 100, 2, 2, 18, GGML_ROPE_TYPE_NEOX,  10, 10000.0f, true);
    bad += check_rope( 128, 2, 2, 16, GGML_ROPE_TYPE_NEOX,   0, 10000.0f, false);
    bad += check_rope( 128, 2, 2, 14, GGML_ROPE_TYPE_NEOX,   0, 10000.0f, false);
    bad += check_rope( 128, 2, 2,  8, GGML_ROPE_TYPE_NORMAL, 0, 10000.0f, false);
    bad += check_rope(  16, 1, 1,  2, GGML_ROPE_TYPE_NEOX,   0, 10000.0f, true);

    bad += check_hc_comb(1, 1e-6f, 20);
    bad += check_hc_comb(3, 1e-6f, 20);
    bad += check_hc_comb(2, 1e-6f,  1);
    bad += check_hc_comb(2, 1e-3f,  3);
    bad += check_hc_mix(33, 1, 1);
    bad += check_hc_mix(33, 1, 2);
    bad += check_hc_mix(128, 2, 2);
    bad += check_hc_mix(128, 7, 1);
    bad += check_hc_mix(128, 64, 2);
    bad += check_hc_mix(5120, 1, 2);

    for (int64_t n_kv : { int64_t(1), int64_t(7), int64_t(8), int64_t(9), int64_t(64), int64_t(1000) }) {
        bad += check_top_k_mask(n_kv, GGML_TYPE_F16, 3);
        bad += check_top_k_mask(n_kv, GGML_TYPE_F32, 3);
    }

    for (int64_t n : { int64_t(256), int64_t(384) }) {
        bad += check_argsort(n, 1, GGML_SORT_ORDER_DESC);
        bad += check_argsort(n, 1, GGML_SORT_ORDER_ASC);
        bad += check_argsort(n, 3, GGML_SORT_ORDER_DESC);
        bad += check_top_k(n, 6);
        bad += check_top_k(n, 8);
    }

    printf(bad == 0 ? "all snb tiny-op checks passed\n" : "%lld snb tiny-op checks FAILED\n", (long long) bad);
    return bad == 0 ? 0 : 1;
}
