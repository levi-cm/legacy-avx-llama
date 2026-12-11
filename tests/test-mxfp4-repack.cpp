// Task 008: MXFP4 repack-at-load (CPU_REPACK extra buffer) vs the plain MXFP4 path.
//
// test-backend-ops never allocates weights in the CPU_REPACK buffer type, so it cannot see repacked kernels.
// This test puts the same MXFP4 weights once in a plain CPU buffer and once in CPU_REPACK, runs MUL_MAT and
// MUL_MAT_ID through the CPU backend, and compares:
//   plain   : plain buffer, regular ggml-cpu path (vec_dot_mxfp4_q8_0)
//   rep     : CPU_REPACK buffer, optimized repacked kernel
//   rep_ref : CPU_REPACK buffer with use_ref (scalar kernel on the repacked layout)
// It fails if a supported shape is not actually repacked (tensor->extra == NULL), so it cannot pass vacuously.
//
// usage: test-mxfp4-repack [n_threads (default 1)]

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

static std::vector<uint8_t> random_mxfp4(int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale(-6.0f, 6.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 32; ++b) {
            // per-block magnitudes spread over ~2^-9..2^9 so the E8M0 scales differ between rows and blocks
            const float s = std::exp2(scale(rng));
            for (int j = 0; j < 32; ++j) {
                f[r * k + b * 32 + j] = s * u(rng);
            }
        }
    }
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_MXFP4, k) * nrows);
    ggml_quantize_chunk(GGML_TYPE_MXFP4, f.data(), q.data(), 0, nrows, k, nullptr);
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

// "exact" inputs: every block scale is a power of two and every integer dot product is small enough to be represented
// exactly in fp32, so all three paths must agree bit for bit. Any mismatch is a real arithmetic difference, not
// summation order.
//   weights: all E8M0 exponents equal (e = 130 -> dx = 4), random nibbles
//   src1   : per 32-value block q in [-127, 127] with q[0] = 127 -> q8_0 d = 0.9921875/127 = 2^-7 exactly
static std::vector<uint8_t> exact_mxfp4(int64_t k, int64_t nrows) {
    const int64_t nb = k / 32;
    std::vector<uint8_t> q((size_t) ggml_row_size(GGML_TYPE_MXFP4, k) * nrows);
    std::uniform_int_distribution<int> u(0, 255);
    for (int64_t r = 0; r < nrows; ++r) {
        uint8_t * row = q.data() + r * ggml_row_size(GGML_TYPE_MXFP4, k);
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * blk = row + b * 17;  // block_mxfp4: 1 byte E8M0 + 16 bytes of nibbles
            blk[0] = 130;
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = (uint8_t) u(rng);
            }
        }
    }
    return q;
}

static std::vector<float> exact_f32(size_t n) {
    std::uniform_int_distribution<int> u(-127, 127);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i += 32) {
        for (size_t j = 0; j < 32 && i + j < n; ++j) {
            const int q = j == 0 ? 127 : u(rng);  // q[0] fixes amax -> d = 2^-7
            v[i + j] = (float) q * 0x1p-7f;
        }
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
static bool run_case(test_ctx & tc, bool is_id, int64_t k, int64_t n, int64_t m, int64_t b2, int64_t n_exp, int n_used, int64_t n11,
                     bool exact = false) {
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
    ggml_tensor * wp = ggml_new_tensor_3d(ctx_wp, GGML_TYPE_MXFP4, k, n, ne2);
    ggml_tensor * wr = ggml_new_tensor_3d(ctx_wr, GGML_TYPE_MXFP4, k, n, ne2);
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
        const std::vector<uint8_t> wq = exact ? exact_mxfp4(k, n * ne2) : random_mxfp4(k, n * ne2);
        ggml_backend_tensor_set(wp, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());  // repack happens here

        const std::vector<float> xv = exact ? exact_f32(ggml_nelements(x)) : random_f32(ggml_nelements(x));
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
                    iv[t * n_used + j] = perm[j];
                }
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
        const double max_nmse = exact ? 0.0 : 1e-10;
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

// Task 036 (D1: 1-3 parallel streams): the R4 kernel decodes the weights once and dots them with up to 4
// packed activation columns (kernel-mxfp4-tg.md §3). A column of a batched MUL_MAT / MUL_MAT_ID must
// therefore be *bit-identical* to the same column computed on its own - that is what makes
// `llama-server -np 2..3` free of loss on the kernel side (the server puts one token of every slot in
// one ubatch). Compares the columns of an m = 4 batch against four m = 1 runs, bitwise.
static bool run_columns_case(test_ctx & tc, bool is_id, int64_t k, int64_t n, int64_t n_exp) {
    char name[256];
    if (is_id) {
        snprintf(name, sizeof(name), "MUL_MAT_ID k=%lld n=%lld n_exp=%lld n_used=1: 4 columns == 1 column bitwise",
                 (long long) k, (long long) n, (long long) n_exp);
    } else {
        snprintf(name, sizeof(name), "MUL_MAT    k=%lld n=%lld: 4 columns == 1 column bitwise",
                 (long long) k, (long long) n);
    }

    ggml_init_params ip = { 32 * ggml_tensor_overhead() + 8 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    const int64_t m = 4;
    ggml_tensor * w   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_MXFP4, k, n, is_id ? n_exp : 1);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, m);       // one column per stream
    ggml_tensor * ids = is_id ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, m) : nullptr;
    ggml_tensor * op_m = is_id ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);

    ggml_tensor * op_1[4];
    for (int64_t c = 0; c < m; ++c) {
        ggml_tensor * xc = ggml_view_2d(ctx, x, k, 1, x->nb[1], c * x->nb[2]);
        if (is_id) {
            ggml_tensor * ic = ggml_view_2d(ctx, ids, 1, 1, ids->nb[1], c * ids->nb[1]);
            op_1[c] = ggml_mul_mat_id(ctx, w, xc, ic);
        } else {
            op_1[c] = ggml_mul_mat(ctx, w, xc);
        }
    }

    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, tc.backend);

    bool ok = true;
    int  n_bad = 0;
    if (!ggml_backend_dev_supports_op(tc.dev, op_m) || w->extra == nullptr) {
        printf("  %-72s FAIL (not repacked)\n", name);
        ok = false;
    }

    if (ok) {
        const std::vector<uint8_t> wq = random_mxfp4(k, n * (is_id ? n_exp : 1));
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());

        const std::vector<float> xv = random_f32((size_t) k * m);
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        if (is_id) {
            const std::vector<int32_t> iv(m, 0);   // every column on expert 0 -> one kernel call, 4 columns
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        }

        auto compute = [&](ggml_tensor * op) {
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, op);
            const ggml_status st = ggml_backend_graph_compute(tc.backend, gf);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            std::vector<float> out(ggml_nelements(op));
            ggml_backend_tensor_get(op, out.data(), 0, out.size() * sizeof(float));
            return out;
        };

        // both dst layouts are [n, 1, m] (MUL_MAT_ID: [n, n_ids = 1, m]), so column c starts at c*n
        const std::vector<float> o_m = compute(op_m);
        for (int64_t c = 0; c < m; ++c) {
            const std::vector<float> o_1 = compute(op_1[c]);
            for (int64_t i = 0; i < n; ++i) {
                if (memcmp(&o_1[i], &o_m[c * n + i], sizeof(float)) != 0) {
                    n_bad++;
                    break;
                }
            }
        }
        ok = n_bad == 0;
        printf("  %-72s %s\n", name, ok ? "OK" : ("FAIL (" + std::to_string(n_bad) + " of 4 columns differ)").c_str());
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return ok;
}

// shapes the repack must refuse (row count not a multiple of 4): the loader then keeps them in the plain buffer
static bool check_unsupported(test_ctx & tc, int64_t k, int64_t n) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_MXFP4, k, n);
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

    printf("test-mxfp4-repack: %d thread(s)\n", n_threads);

    int n_fail = 0;
    int n_run  = 0;
    auto tally = [&](bool ok) { n_run++; n_fail += ok ? 0 : 1; };

    // MUL_MAT: k covers 1 block (tail only), odd block counts, gpt-oss 2880 (90 blocks); m = 1..4 (GEMV), 5/8/17 (chunked)
    const int64_t ks[] = { 32, 96, 256, 2880 };
    const int64_t ns[] = { 4, 12, 36 };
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
    tally(run_case(tc, false, 256, 64, 3, 2, 0, 0, 0));

    // MUL_MAT_ID: broadcast src1 (up/gate, n11 = 1) and per-slot src1 (down, n11 = n_used)
    const int64_t toks[] = { 1, 2, 3, 9 };
    for (int64_t t : toks) {
        tally(run_case(tc, true, 256, 64, t, 1, 8, 2, 1));
        tally(run_case(tc, true, 128, 36, t, 1, 8, 2, 2));
        tally(run_case(tc, true, 96, 20, t, 1, 6, 3, 3));
    }
    tally(run_case(tc, true, 512, 128, 33, 1, 16, 4, 1));

    // task 030: prompt-processing GEMM. Column counts that exercise the 8-column GEMM tile and its odd tail
    // (4-column GEMV columns are the old path); n = rows, m = src1 columns.
    const int64_t mpp[] = { 5, 6, 7, 8, 9, 16, 17, 64, 512 };
    for (int64_t m : mpp) {
        tally(run_case(tc, false, 256, 64, m, 1, 0, 0, 0));
    }
    tally(run_case(tc, false, 1024, 132, 16, 1, 0, 0, 0));  // row tiles x 2 GEMM column chunks, odd group count
    tally(run_case(tc, false, 2880, 68, 512, 1, 0, 0, 0));  // gpt-oss k, many columns

    // MUL_MAT_ID with uneven per-expert row counts: 8 experts, 2 used per token, 64 and 512 tokens
    for (int64_t t : { 64, 512 }) {
        tally(run_case(tc, true, 512, 64, t, 1, 8, 2, 1));
        tally(run_case(tc, true, 256, 128, t, 1, 8, 2, 2));
    }
    tally(run_case(tc, true, 96, 20, 5, 1, 4, 1, 1));  // 1 expert per token, 5 rows -> odd column tail
    tally(run_case(tc, true, 256, 64, 3, 1, 8, 3, 1));  // 3 experts per token, 3 tokens -> uneven groups

    // exact mode: power-of-two scales and exactly representable integer sums -> all paths bit-identical
    tally(run_case(tc, false, 64, 64, 8, 1, 0, 0, 0, true));
    tally(run_case(tc, false, 256, 64, 16, 1, 0, 0, 0, true));
    tally(run_case(tc, false, 1024, 64, 5, 1, 0, 0, 0, true));
    tally(run_case(tc, false, 1024, 64, 512, 1, 0, 0, 0, true));
    tally(run_case(tc, true, 256, 64, 64, 1, 8, 2, 1, true));

    // task 036: bitwise column invariance of the shared-weight kernel (what makes -np 2..3 lossless)
    for (int64_t k : ks) {
        for (int64_t n : ns) {
            tally(run_columns_case(tc, false, k, n, 0));
        }
    }
    tally(run_columns_case(tc, false, 1024, 1028, 0));
    tally(run_columns_case(tc, true, 256, 64, 8));
    tally(run_columns_case(tc, true, 96, 20, 6));
    tally(run_columns_case(tc, true, 512, 128, 16));

    tally(check_unsupported(tc, 256, 6));
    tally(check_unsupported(tc, 64, 2));

    ggml_backend_free(backend);

    printf("%d/%d tests passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
