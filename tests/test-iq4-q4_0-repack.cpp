// Task 035: Q4_0 / IQ4_NL / IQ4_XS repack-at-load (CPU_REPACK extra buffer) vs the plain path.
//
// test-backend-ops never allocates weights in the CPU_REPACK buffer type, so it cannot see repacked kernels.
// This test puts the same quantized weights once in a plain CPU buffer and once in CPU_REPACK, runs MUL_MAT
// and MUL_MAT_ID through the CPU backend, and compares:
//   plain   : plain buffer, regular ggml-cpu path (ggml_vec_dot_q4_0_q8_0 / ggml_vec_dot_iq4_nl_q8_0 /
//             ggml_vec_dot_iq4_xs_q8_K)
//   rep     : CPU_REPACK buffer, optimized repacked kernel
//   rep_ref : CPU_REPACK buffer with use_ref (scalar kernel on the repacked layout)
// It fails if a supported shape is not actually repacked (tensor->extra == NULL), so it cannot pass vacuously.
//
// The repacked kernels use the plain path's activation quantizer (q8_0 for Q4_0 / IQ4_NL, q8_K for IQ4_XS),
// so every integer dot product, and the fp16 block-scale conversion (bit-identical to
// ggml_compute_fp16_to_fp32), are identical on all three paths; only the fp32 summation order differs.
//
// n > GGML_CPU_BATCH_INVARIANT_N (16) columns run the prompt-processing GEMM of task 045 instead of the 4-column
// GEMV chunks; the `use_ref` path stays on the scalar GEMV, so rep-vs-ref also covers the GEMM. The m = 17/18/19/23
// cases walk the GEMM dispatch: 16 columns of GEMV + 8-column GEMM tiles and the odd trailing column on the GEMV.
//
// usage: test-iq4-q4_0-repack [n_threads (default 1)]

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

static std::vector<uint8_t> random_quant(ggml_type type, int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale(-6.0f, 6.0f);
    const int64_t nb = k / 32;
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            // per-block magnitudes spread over ~2^-9..2^9 so the fp16 scales differ between rows and blocks
            const float s = std::exp2(scale(rng));
            for (int j = 0; j < 32; ++j) {
                f[r * k + b * 32 + j] = s * u(rng);
            }
        }
    }
    std::vector<uint8_t> q(ggml_row_size(type, k) * nrows);
    const size_t written = ggml_quantize_chunk(type, f.data(), q.data(), 0, nrows, k, nullptr);
    GGML_ASSERT(written == q.size());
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

// independent reference: decode the plain GGUF blocks in double precision (no ggml code paths involved) and
// dot them with the f32 activations. On a correct repack, both the plain path and the repacked path agree
// with it to fp32 accuracy, which checks the layout independently of any of the kernels under test.
static const int8_t kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static std::vector<double> dequant_rows(ggml_type type, const std::vector<uint8_t> & q, int64_t k, int64_t nrows) {
    std::vector<double> w((size_t) k * nrows);
    const int block = type == GGML_TYPE_IQ4_XS ? 256 : 32;
    const size_t row_bytes = (size_t) (k / block);
    for (int64_t r = 0; r < nrows; ++r) {
        const uint8_t * p = q.data() + r * ggml_row_size(type, k);
        for (size_t b = 0; b < row_bytes; ++b) {
            const uint8_t * blk = p + b * ggml_row_size(type, block);
            const float     d   = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
            if (type == GGML_TYPE_IQ4_XS) {
                const uint16_t sh = *(const uint16_t *) (blk + 2);
                const uint8_t * sl = blk + 4;
                const uint8_t * qs = blk + 8;
                for (int i = 0; i < 8; ++i) {
                    const int l = ((sl[i / 2] >> (4 * (i % 2))) & 0xf) | (((sh >> (2 * i)) & 3) << 4);
                    for (int j = 0; j < 16; ++j) {
                        w[(size_t) r * k + b * 256 + i * 32 + j]      = (double) d * (l - 32) * kvalues_iq4nl[qs[i * 16 + j] & 0xf];
                        w[(size_t) r * k + b * 256 + i * 32 + 16 + j] = (double) d * (l - 32) * kvalues_iq4nl[qs[i * 16 + j] >>  4];
                    }
                }
            } else {
                const uint8_t * qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    const int v0 = type == GGML_TYPE_Q4_0 ? (qs[j] & 0xf) - 8 : kvalues_iq4nl[qs[j] & 0xf];
                    const int v1 = type == GGML_TYPE_Q4_0 ? (qs[j] >>  4) - 8 : kvalues_iq4nl[qs[j] >>  4];
                    w[(size_t) r * k + b * 32 + j]      = (double) d * v0;
                    w[(size_t) r * k + b * 32 + 16 + j] = (double) d * v1;
                }
            }
        }
    }
    return w;
}

// plain MUL_MAT: dst[k rows] = a[n, k] * b[k, m]; one src1 column per test
static std::vector<double> ref_dot(const std::vector<double> & w, int64_t k, int64_t n, const std::vector<float> & x) {
    std::vector<double> out(n);
    for (int64_t r = 0; r < n; ++r) {
        double s = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            s += w[(size_t) r * k + i] * (double) x[i];
        }
        out[r] = s;
    }
    return out;
}

static double nmse_vs_double(const std::vector<double> & ref, const std::vector<float> & out) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = ref[i] - (double) out[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0 ? num / den : num;
}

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
static bool run_case(test_ctx & tc, ggml_type type, bool is_id, int64_t k, int64_t n, int64_t m, int64_t b2, int64_t n_exp,
                     int n_used, int64_t n11, bool dup_ids = false) {
    char name[256];
    if (is_id) {
        snprintf(name, sizeof(name), "MUL_MAT_ID %-7s k=%-5lld n=%-4lld n_exp=%lld n_used=%d n11=%lld n_tok=%lld%s",
                 ggml_type_name(type), (long long) k, (long long) n, (long long) n_exp, n_used, (long long) n11,
                 (long long) m, dup_ids ? " dup" : "");
    } else {
        snprintf(name, sizeof(name), "MUL_MAT    %-7s k=%-5lld n=%-4lld m=%-2lld b2=%lld", ggml_type_name(type),
                 (long long) k, (long long) n, (long long) m, (long long) b2);
    }

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_wp = ggml_init(ip);  // plain weights
    ggml_context * ctx_wr = ggml_init(ip);  // repacked weights
    ggml_context * ctx    = ggml_init(ip);  // activations, ids, graph

    const int64_t ne2 = is_id ? n_exp : 1;
    ggml_tensor * wp = ggml_new_tensor_3d(ctx_wp, type, k, n, ne2);
    ggml_tensor * wr = ggml_new_tensor_3d(ctx_wr, type, k, n, ne2);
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
        printf("  %-84s FAIL (not repacked: supports_op=%d extra=%p)\n", name, ggml_backend_dev_supports_op(tc.dev, op_r), wr->extra);
        ok = false;
    }

    if (ok) {
        const std::vector<uint8_t> wq = random_quant(type, k, n * ne2);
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
                    // duplicate ids exercise the row map: the same expert may be selected twice for one token
                    iv[t * n_used + j] = (dup_ids && j > 0) ? iv[t * n_used + 0] : perm[j];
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

        const double max_nmse = 1e-10;
        const cmp_result r1 = compare(o_plain, o_rep);
        const cmp_result r2 = compare(o_plain, o_rep_ref);
        const cmp_result r3 = compare(o_rep_ref, o_rep);
        ok = r1.nmse <= max_nmse && r2.nmse <= max_nmse && r3.nmse <= max_nmse;
        // independent layout check: decode the GGUF blocks in double precision and compare both paths
        double d_plain = 0.0, d_rep = 0.0;
        if (!is_id && m == 1 && b2 == 1) {
            const std::vector<double> wd = dequant_rows(type, wq, k, n * ne2);
            std::vector<float> xs(xv.begin(), xv.begin() + k);
            const std::vector<double> rd = ref_dot(wd, k, n, xs);
            d_plain = nmse_vs_double(rd, o_plain);
            d_rep   = nmse_vs_double(rd, o_rep);
        }
        printf("  %-84s nmse rep=%.2e ref=%.2e rep-vs-ref=%.2e%s  %s\n", name, r1.nmse, r2.nmse, r3.nmse,
               (!is_id && m == 1 && b2 == 1) ? (" vs-double plain=" + std::to_string(d_plain) + " rep=" + std::to_string(d_rep)).c_str() : "",
               ok ? "OK" : "FAIL");
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_wr);
    ggml_backend_buffer_free(buf_wp);
    ggml_free(ctx);
    ggml_free(ctx_wr);
    ggml_free(ctx_wp);
    return ok;
}

// shapes the repack must refuse (row count not a multiple of 4): the loader then keeps them in the plain buffer
static bool check_unsupported(test_ctx & tc, ggml_type type, int64_t k, int64_t n) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, type, k, n);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * op = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    const bool sup = ggml_backend_dev_supports_op(tc.dev, op);
    printf("  %-84s %s\n", ("refused " + std::string(ggml_type_name(type)) + " k=" + std::to_string(k) + " n=" + std::to_string(n)).c_str(),
           sup ? "FAIL" : "OK");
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

    printf("test-iq4-q4_0-repack: %d thread(s)\n", n_threads);

    int n_fail = 0;
    int n_run  = 0;
    auto tally = [&](bool ok) { n_run++; n_fail += ok ? 0 : 1; };

    // Q4_0 / IQ4_NL: 32-weight blocks. k covers 1 block (tail only), odd block counts, and an 2880-row model layer
    // (gpt-oss); m = 1..4 (GEMV), 5/8/16 (4-column chunks over row tiles), 17+ (prompt-processing GEMM, task 045)
    const int64_t ms[] = { 1, 2, 3, 4, 5, 8, 16, 17 };
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL }) {
        const int64_t ks[] = { 32, 96, 256, 2880 };
        const int64_t ns[] = { 4, 12, 36 };
        for (int64_t k : ks) {
            for (int64_t n : ns) {
                for (int64_t m : ms) {
                    tally(run_case(tc, type, false, k, n, m, 1, 0, 0, 0));
                }
            }
        }
        // prompt processing: n > GGML_CPU_BATCH_INVARIANT_N (16) runs the GEMM, so cover even and odd column counts
        // (the odd tail column runs on the GEMV), a tile-boundary size, and a realistic ubatch
        for (int64_t m : { 18, 19, 23, 32, 33, 64, 512 }) {
            tally(run_case(tc, type, false, 256, 36, m, 1, 0, 0, 0));
        }
        tally(run_case(tc, type, false, 2880, 12, 33, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 33, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 17, 1, 0, 0, 0));
        // larger row count (row tiles and thread split), batched src1
        tally(run_case(tc, type, false, 1024, 1028, 1, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 9, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 33, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 256, 64, 3, 2, 0, 0, 0));
        tally(run_case(tc, type, false, 256, 64, 17, 2, 0, 0, 0));

        // MUL_MAT_ID: broadcast src1 (up/gate, n11 = 1) and per-slot src1 (down, n11 = n_used)
        const int64_t toks[] = { 1, 2, 3, 9 };
        for (int64_t t : toks) {
            tally(run_case(tc, type, true, 256, 64, t, 1, 8, 2, 1));
            tally(run_case(tc, type, true, 128, 36, t, 1, 8, 2, 2));
            tally(run_case(tc, type, true, 96, 20, t, 1, 6, 3, 3));
        }
        tally(run_case(tc, type, true, 512, 128, 33, 1, 16, 4, 1));
        // PP-sized MUL_MAT_ID: ncols = n_tok (broadcast) and ncols = n_used * n_tok (per-slot)
        tally(run_case(tc, type, true, 256, 64, 33, 1, 8, 2, 1));
        tally(run_case(tc, type, true, 256, 64, 17, 1, 8, 2, 2));
        tally(run_case(tc, type, true, 128, 36, 21, 1, 8, 4, 4));

        // duplicate expert ids in one token row (the row map must hold n_as x n_ids x n_tok rows)
        tally(run_case(tc, type, true, 256, 64, 9, 1, 8, 4, 1, true));
        tally(run_case(tc, type, true, 128, 36, 3, 1, 8, 8, 8, true));
        tally(run_case(tc, type, true, 256, 64, 19, 1, 8, 4, 1, true));

        tally(check_unsupported(tc, type, 256, 6));
        tally(check_unsupported(tc, type, 64, 2));
    }

    // IQ4_XS: 256-element super-blocks, 8 sub-blocks of 32 with 6-bit scales; k must be a multiple of 256
    {
        const ggml_type type = GGML_TYPE_IQ4_XS;
        const int64_t ks[] = { 256, 768, 1024, 3072 };
        const int64_t ns[] = { 4, 12, 36 };
        for (int64_t k : ks) {
            for (int64_t n : ns) {
                for (int64_t m : ms) {
                    tally(run_case(tc, type, false, k, n, m, 1, 0, 0, 0));
                }
            }
        }
        // prompt processing: the GEMM keeps the int32 sum over the 8 sub-blocks of a super-block
        for (int64_t m : { 18, 19, 23, 32, 33, 64, 512 }) {
            tally(run_case(tc, type, false, 256, 36, m, 1, 0, 0, 0));
            tally(run_case(tc, type, false, 3072, 12, m, 1, 0, 0, 0));
        }
        tally(run_case(tc, type, false, 1024, 1028, 33, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 17, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 1, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 9, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 1024, 1028, 33, 1, 0, 0, 0));
        tally(run_case(tc, type, false, 512, 64, 3, 2, 0, 0, 0));
        tally(run_case(tc, type, false, 512, 64, 17, 2, 0, 0, 0));

        const int64_t toks[] = { 1, 2, 3, 9 };
        for (int64_t t : toks) {
            tally(run_case(tc, type, true, 512, 64, t, 1, 8, 2, 1));
            tally(run_case(tc, type, true, 768, 36, t, 1, 8, 2, 2));
            tally(run_case(tc, type, true, 256, 20, t, 1, 6, 3, 3));
        }
        tally(run_case(tc, type, true, 1024, 128, 33, 1, 16, 4, 1));
        tally(run_case(tc, type, true, 512, 64, 33, 1, 8, 2, 1));
        tally(run_case(tc, type, true, 512, 64, 17, 1, 8, 2, 2));
        tally(run_case(tc, type, true, 256, 36, 21, 1, 8, 4, 4));

        tally(run_case(tc, type, true, 512, 64, 9, 1, 8, 4, 1, true));
        tally(run_case(tc, type, true, 256, 36, 3, 1, 8, 8, 8, true));
        tally(run_case(tc, type, true, 512, 64, 19, 1, 8, 4, 1, true));

        tally(check_unsupported(tc, type, 256, 6));
        tally(check_unsupported(tc, type, 512, 2));
    }

    ggml_backend_free(backend);

    printf("%d/%d tests passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
