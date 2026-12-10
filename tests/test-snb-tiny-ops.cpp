// test-snb-tiny-ops.cpp: the AVX1 element-wise / reduction kernels of the batch-1 "tiny ops" (task 017)
// against independent scalar implementations.
//
// test-backend-ops uses the CPU backend as its own reference, so it cannot see a change inside the CPU
// kernels. This test runs the real ops through the CPU backend and compares every output with a scalar
// implementation written from the op definition:
//
//   * ADD / SUB / MUL / DIV (f32, contiguous, row broadcast and scalar broadcast) -- bit-exact
//   * DSV4_HC_PRE (not gated) and DSV4_HC_POST (with and without comb)          -- bit-exact
//   * UNARY abs / sgn / neg / step / relu / sqr / sqrt                           -- bit-exact
//   * RMS_NORM (sum of squares in ggml_float), plain and fused with MUL          -- close (summation order)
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

// computes one output tensor on the CPU backend with 1 thread
static void compute(struct ggml_context * ctx, struct ggml_tensor * out) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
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
// ARGSORT / TOP_K: identical picks in the same order, full argsort is a valid permutation

static bool key_before(ggml_sort_order order, float a, float b) {
    return order == GGML_SORT_ORDER_ASC ? a < b : a > b;
}

static int64_t check_argsort(int64_t ne0, ggml_sort_order order) {
    struct ggml_context * ctx;
    alloc_ctx(&ctx, 8u << 20);

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    std::vector<float> av(ne0);
    for (float & v : av) { v = frand(); }
    // exact duplicates: the tie order must not change
    for (int64_t i = 0; i + 1 < ne0; i += 5) { av[i + 1] = av[i]; }
    memcpy(a->data, av.data(), av.size() * sizeof(float));

    struct ggml_tensor * out = ggml_argsort(ctx, a, order);
    compute(ctx, out);
    const int32_t * ids = (const int32_t *) out->data;

    int64_t bad = 0;
    std::vector<int> seen(ne0, 0);
    for (int64_t i = 0; i < ne0; i++) {
        const int32_t id = ids[i];
        if (id < 0 || id >= ne0 || seen[id]) {
            if (bad < 3) { printf("  argsort[%lld] = %d (not a permutation)\n", (long long) i, id); }
            bad++;
            continue;
        }
        seen[id] = 1;
        if (i > 0 && key_before(order, av[ids[i]], av[ids[i - 1]])) {
            if (bad < 3) {
                printf("  argsort[%lld] = %d out of order (%.9g after %.9g)\n",
                        (long long) i, id, (double) av[ids[i]], (double) av[ids[i - 1]]);
            }
            bad++;
        }
    }
    printf("ARGSORT n=%4lld %s: %s\n", (long long) ne0, order == GGML_SORT_ORDER_ASC ? "asc " : "desc", bad == 0 ? "OK" : "FAIL");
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

// ---------------------------------------------------------------------------

int main(void) {
    int64_t bad = 0;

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
    }

    for (int64_t n : { int64_t(256), int64_t(384) }) {
        bad += check_argsort(n, GGML_SORT_ORDER_DESC);
        bad += check_argsort(n, GGML_SORT_ORDER_ASC);
        bad += check_top_k(n, 6);
        bad += check_top_k(n, 8);
    }

    printf(bad == 0 ? "all snb tiny-op checks passed\n" : "%lld snb tiny-op checks FAILED\n", (long long) bad);
    return bad == 0 ? 0 : 1;
}
