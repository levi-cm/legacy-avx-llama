// Task 034: Q6_K repack-at-load (CPU_REPACK extra buffer) vs the plain Q6_K path.
//
// test-backend-ops never allocates weights in the CPU_REPACK buffer type, so it cannot see repacked kernels.
// This test puts the same Q6_K weights once in a plain CPU buffer and once in CPU_REPACK, runs MUL_MAT and
// MUL_MAT_ID through the CPU backend, and compares:
//   plain   : plain buffer, regular ggml-cpu path (ggml_vec_dot_q6_K_q8_K)
//   rep     : CPU_REPACK buffer, optimized repacked kernel
//   rep_ref : CPU_REPACK buffer with use_ref (scalar kernel on the repacked layout)
// It fails if a supported shape is not actually repacked (tensor->extra == NULL), so it cannot pass vacuously.
// The integer dot product of a block is identical on all three paths (int32 exact); only the fp32 summation
// order differs, so the NMSE bound is tight (see docs/research/kernel-q6_K-tg.md).
//
// usage: test-q6_K-repack [n_threads (default 1)]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(42);

static ggml_backend_buffer_type_t find_repack_buft(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * b = get_extra(dev); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") == 0) {
            return *b;
        }
    }
    return nullptr;
}

// quantized weights: per 256-block magnitudes over ~2^-9..2^9 so that d and the int8 sub-block scales differ
// between rows and blocks (Q6_K needs its own quantizer here, unlike MXFP4)
static std::vector<uint8_t> random_q6_K(int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale(-6.0f, 6.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 256; ++b) {
            const float s = std::exp2(scale(rng));
            for (int s16 = 0; s16 < 16; ++s16) {
                const float ss = s * std::exp2(0.5f * u(rng));   // distinct sub-block scales
                for (int j = 0; j < 16; ++j) {
                    f[r * k + b * 256 + s16 * 16 + j] = ss * u(rng);
                }
            }
        }
    }
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q6_K, k) * nrows);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, f.data(), q.data(), 0, nrows, k, nullptr);
    return q;
}

static std::vector<float> random_f32(size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = d(rng);
    }
    return v;
}

struct cmp_result {
    double nmse;
    double max_abs;
};

static cmp_result compare(const std::vector<float> & ref, const std::vector<float> & out) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) ref[i] - (double) out[i];
        if (!std::isfinite(out[i])) {
            return { INFINITY, INFINITY };
        }
        num += d * d;
        den += (double) ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    return { den > 0 ? num / den : num, mx };
}

struct test_ctx {
    ggml_backend_t             backend;
    ggml_backend_dev_t         dev;
    ggml_backend_buffer_type_t repack_buft;
    void (*set_use_ref)(ggml_backend_t, bool);
};

// is_id = false: MUL_MAT  w[k, n], x[k, m, b2]
// is_id = true : MUL_MAT_ID w[k, n, n_exp], x[k, n11, n_tok], ids[n_used, n_tok]; n11 = 1 (broadcast) or n_used
// dup=1: every token's id row names the same two experts, so one expert accumulates up to n_used/2 * n_tokens
// rows - the row map must be sized n_ids * n_tokens, not n_tokens (duplicate ids within a row are allowed)
static bool run_case(test_ctx & tc, bool is_id, int64_t k, int64_t n, int64_t m, int64_t b2, int64_t n_exp, int n_used, int64_t n11, bool dup = false) {
    char name[256];
    if (is_id) {
        snprintf(name, sizeof(name), "MUL_MAT_ID k=%lld n=%lld n_exp=%lld n_used=%d n11=%lld n_tok=%lld", (long long) k, (long long) n,
                 (long long) n_exp, n_used, (long long) n11, (long long) m);
    } else {
        snprintf(name, sizeof(name), "MUL_MAT    k=%lld n=%lld m=%lld b2=%lld", (long long) k, (long long) n, (long long) m, (long long) b2);
    }

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_wp = ggml_init(ip);  // plain weights
    ggml_context * ctx_wr = ggml_init(ip);  // repacked weights
    ggml_context * ctx    = ggml_init(ip);  // activations, ids, graph

    const int64_t ne2 = is_id ? n_exp : 1;
    ggml_tensor * wp = ggml_new_tensor_3d(ctx_wp, GGML_TYPE_Q6_K, k, n, ne2);
    ggml_tensor * wr = ggml_new_tensor_3d(ctx_wr, GGML_TYPE_Q6_K, k, n, ne2);
    ggml_tensor * x;
    ggml_tensor * ids = nullptr;
    ggml_tensor * op_p;
    ggml_tensor * op_r;
    if (is_id) {
        x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n11, m);
        ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, m);
        op_p = ggml_mul_mat_id(ctx, wp, x, ids);
        op_r = ggml_mul_mat_id(ctx, wr, x, ids);
    } else {
        x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, m, b2);
        op_p = ggml_mul_mat(ctx, wp, x);
        op_r = ggml_mul_mat(ctx, wr, x);
    }

    ggml_backend_buffer_t buf_wp = ggml_backend_alloc_ctx_tensors(ctx_wp, tc.backend);
    ggml_backend_buffer_t buf_wr = ggml_backend_alloc_ctx_tensors_from_buft(ctx_wr, tc.repack_buft);
    ggml_backend_buffer_t buf    = ggml_backend_alloc_ctx_tensors(ctx, tc.backend);

    bool ok = true;
    if (!ggml_backend_dev_supports_op(tc.dev, op_r) || wr->extra == nullptr) {
        printf("  %-72s FAIL (not repacked: supports_op=%d extra=%p)\n", name, ggml_backend_dev_supports_op(tc.dev, op_r), wr->extra);
        ok = false;
    }

    if (ok) {
        const std::vector<uint8_t> wq = random_q6_K(k, n * ne2);
        ggml_backend_tensor_set(wp, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());  // repack happens here

        const std::vector<float> xv = random_f32(ggml_nelements(x));
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));

        if (is_id) {
            std::vector<int32_t> iv(n_used * m);
            std::vector<int32_t> perm(n_exp);
            for (int64_t t = 0; t < m; ++t) {
                for (int64_t e = 0; e < n_exp; ++e) {
                    perm[e] = (int32_t) e;
                }
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int j = 0; j < n_used; ++j) {
                    iv[t * n_used + j] = dup ? (int32_t) (j & 1) : perm[j];
                }
            }
            // a few -1 (skipped) slots
            if (m >= 2 && n_used >= 2) {
                iv[n_used + 1] = -1;
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        }

        auto compute = [&](ggml_tensor * op, bool use_ref) {
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, op);
            tc.set_use_ref(tc.backend, use_ref);
            const ggml_status st = ggml_backend_graph_compute(tc.backend, gf);
            tc.set_use_ref(tc.backend, false);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            std::vector<float> out(ggml_nelements(op));
            ggml_backend_tensor_get(op, out.data(), 0, out.size() * sizeof(float));
            return out;
        };

        const std::vector<float> o_plain   = compute(op_p, false);
        const std::vector<float> o_rep     = compute(op_r, false);
        const std::vector<float> o_rep_ref = compute(op_r, true);

        // the integer dot products are identical on all paths, only the fp32 summation order differs
        const double max_nmse = 1e-12;
        const cmp_result r1 = compare(o_plain, o_rep);
        const cmp_result r2 = compare(o_plain, o_rep_ref);
        const cmp_result r3 = compare(o_rep_ref, o_rep);
        ok = r1.nmse <= max_nmse && r2.nmse <= max_nmse && r3.nmse <= max_nmse;
        printf("  %-72s nmse rep=%.2e ref=%.2e rep-vs-ref=%.2e  %s\n", name, r1.nmse, r2.nmse, r3.nmse, ok ? "OK" : "FAIL");
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_wr);
    ggml_backend_buffer_free(buf_wp);
    ggml_free(ctx);
    ggml_free(ctx_wr);
    ggml_free(ctx_wp);
    return ok;
}

// Protocol 6b / #27: a repacked kernel takes over every batch size, so a token's result must not depend on how many
// tokens are in the batch (speculative verification runs 5..16 tokens and compares against n = 1). This kernel is
// per column, so the check must be exact.
static bool check_batch_invariance(test_ctx & tc) {
    const int64_t k = 1024, n = 12, n_tok = 8;

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, k, n);
    ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * x8 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
    ggml_tensor * o1 = ggml_mul_mat(ctx, w, x1);
    ggml_tensor * o8 = ggml_mul_mat(ctx, w, x8);

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, tc.backend);

    const std::vector<uint8_t> wq = random_q6_K(k, n);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());

    std::vector<float> xv(k * n_tok);
    {
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (auto & v : xv) {
            v = d(rng);
        }
    }
    ggml_backend_tensor_set(x1, xv.data(), 0, k * sizeof(float));
    ggml_backend_tensor_set(x8, xv.data(), 0, xv.size() * sizeof(float));

    auto compute = [&](ggml_tensor * op) {
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, op);
        const ggml_status st = ggml_backend_graph_compute(tc.backend, gf);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
        std::vector<float> out(ggml_nelements(op));
        ggml_backend_tensor_get(op, out.data(), 0, out.size() * sizeof(float));
        return out;
    };
    const std::vector<float> r1 = compute(o1);
    const std::vector<float> r8 = compute(o8);

    bool same = true;
    for (int64_t i = 0; i < n; ++i) {
        if (r1[i] != r8[i]) {
            same = false;
            printf("    row %lld: n=1 %.9g vs n=%lld %.9g\n", (long long) i, r1[i], (long long) n_tok, r8[i]);
        }
    }
    printf("  %-72s %s\n", "batch invariance: n=1 vs n=8 first token bit-identical", same ? "OK" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return same;
}

// shapes the repack must refuse (row count not a multiple of 4): the loader then keeps them in the plain buffer
static bool check_unsupported(test_ctx & tc, int64_t k, int64_t n) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, k, n);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * op = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    const bool sup = ggml_backend_dev_supports_op(tc.dev, op);
    printf("  %-72s %s\n", ("unsupported shape k=" + std::to_string(k) + " n=" + std::to_string(n) + " refused").c_str(), sup ? "FAIL" : "OK");
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return !sup;
}

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? atoi(argv[1]) : 1;

    ggml_backend_t backend = ggml_backend_cpu_init();
    GGML_ASSERT(backend);
    ggml_backend_cpu_set_n_threads(backend, n_threads);

    test_ctx tc;
    tc.backend     = backend;
    tc.dev         = ggml_backend_get_device(backend);
    tc.repack_buft = find_repack_buft(tc.dev);
    tc.set_use_ref = (void (*)(ggml_backend_t, bool)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(tc.dev), "ggml_backend_cpu_set_use_ref");
    if (!tc.repack_buft || !tc.set_use_ref) {
        printf("CPU_REPACK buffer type or ggml_backend_cpu_set_use_ref not available\n");
        return 1;
    }

    printf("test-q6_K-repack: %d thread(s)\n", n_threads);

    int n_fail = 0;
    int n_run  = 0;
    auto tally = [&](bool ok) { n_run++; n_fail += ok ? 0 : 1; };

    // MUL_MAT: k covers one block, a few, an odd count and a wide row; m = 1..4 (GEMV), 5/8/17 (chunked)
    const int64_t ks[] = { 256, 512, 768, 4096 };
    const int64_t ns[] = { 4, 12, 52 };
    const int64_t ms[] = { 1, 2, 3, 4, 5, 8, 17 };
    for (int64_t k : ks) {
        for (int64_t n : ns) {
            for (int64_t m : ms) {
                tally(run_case(tc, false, k, n, m, 1, 0, 0, 0));
            }
        }
    }
    // larger row count (row tiles and thread split), batched src1
    tally(run_case(tc, false, 1024, 1028, 1, 1, 0, 0, 0));
    tally(run_case(tc, false, 1024, 1028, 9, 1, 0, 0, 0));
    tally(run_case(tc, false, 512, 64, 3, 2, 0, 0, 0));

    // MUL_MAT_ID: broadcast src1 (up/gate, n11 = 1) and per-slot src1 (down, n11 = n_used)
    const int64_t toks[] = { 1, 2, 3, 9 };
    for (int64_t t : toks) {
        tally(run_case(tc, true, 256, 64, t, 1, 8, 2, 1));
        tally(run_case(tc, true, 512, 36, t, 1, 8, 2, 2));
        tally(run_case(tc, true, 1024, 20, t, 1, 6, 3, 3));
    }
    tally(run_case(tc, true, 512, 128, 33, 1, 16, 4, 1));
    // duplicate expert ids within a token's row: one expert gets up to n_used/2 * n_tokens rows
    for (int64_t t : toks) {
        tally(run_case(tc, true, 256, 64, t, 1, 8, 2, 1, true));
        tally(run_case(tc, true, 512, 36, t, 1, 8, 4, 2, true));
    }
    tally(run_case(tc, true, 1024, 128, 17, 1, 16, 4, 1, true));
    tally(run_case(tc, true, 256, 64, 33, 1, 8, 8, 1, true));

    tally(check_batch_invariance(tc));

    tally(check_unsupported(tc, 256, 6));
    tally(check_unsupported(tc, 512, 2));

    ggml_backend_free(backend);

    printf("%d/%d tests passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
