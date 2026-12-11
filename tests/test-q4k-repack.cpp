// Task 025: Q4_K repack-at-load (CPU_REPACK extra buffer, "Q4_K R4 SNB" layout) vs the plain Q4_K path.
//
// test-backend-ops never allocates weights in the CPU_REPACK buffer type, so it cannot see repacked kernels.
// This test puts the same Q4_K weights once in a plain CPU buffer and once in CPU_REPACK, runs MUL_MAT and
// MUL_MAT_ID through the CPU backend, and compares:
//   plain   : plain buffer, regular ggml-cpu path (ggml_vec_dot_q4_K_q8_K, AVX1 on the SNB build)
//   rep     : CPU_REPACK buffer, repacked GEMV kernel (AVX1/SSSE3)
//   rep_ref : CPU_REPACK buffer with use_ref (scalar kernel on the repacked layout)
// For the "exact" cases (activations whose q8_K quantization is lossless: integers in [-127, 127] scaled by a
// power of two, one value +-127 per 256-block) it also compares against a scalar reference computed in double
// from the dequantized weights, which checks the whole quantized dot product, not just the layout.
// It fails if a supported shape is not actually repacked (tensor->extra == NULL), so it cannot pass vacuously,
// and if the repacked weights take more bytes than the plain ones (docs/tasks/README.md item 6a: TG on the target
// is memory-bound, a repack must stay byte-neutral).
//
// usage: test-q4k-repack [n_threads (default 1)]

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

// random Q4_K weights: per-super-block magnitudes spread over ~2^-6..2^6 so the 6-bit scales and mins differ
// between rows and blocks (a broken scale/min unpacking changes the result)
static std::vector<uint8_t> random_q4_K(int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> scale(-6.0f, 6.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 256; ++b) {
            const float s = std::exp2(scale(rng));
            for (int j = 0; j < 256; ++j) {
                f[r * k + b * 256 + j] = s * u(rng);
            }
        }
    }
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_K, k) * nrows);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, f.data(), q.data(), 0, nrows, k, nullptr);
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

// activations that survive q8_K quantization unchanged: per 256-block, s * integers with |integer| <= 127 and one
// element exactly +-127*s, so the q8_K block scale is exactly +-s (a power of two) and every quant is exact
static std::vector<float> exact_q8K_f32(int64_t k, int64_t ncols) {
    std::uniform_int_distribution<int> u(-126, 126);
    std::vector<float> v(k * ncols);
    for (int64_t c = 0; c < ncols; ++c) {
        for (int64_t b = 0; b < k / 256; ++b) {
            const float s = std::exp2((float) (b % 5) - 2.0f);  // 0.25 .. 4, exact in fp32
            for (int j = 0; j < 256; ++j) {
                v[c * k + b * 256 + j] = s * (float) u(rng);
            }
            v[c * k + b * 256 + (b % 256)] = s * 127.0f;  // amax = 127*s exactly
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
// dup = all ids of a token's row name the same expert, so one expert owns n_used * n_tok rows of the row map, i.e.
// exactly the capacity the per-expert map must have (ggml allows repeated ids; test-backend-ops has dup=1 cases)
static bool run_case(test_ctx & tc, bool is_id, int64_t k, int64_t n, int64_t m, int64_t b2, int64_t n_exp, int n_used,
                     int64_t n11, bool exact, bool dup = false) {
    char name[256];
    if (is_id) {
        snprintf(name, sizeof(name), "MUL_MAT_ID k=%lld n=%lld n_exp=%lld n_used=%d n11=%lld n_tok=%lld%s", (long long) k,
                 (long long) n, (long long) n_exp, n_used, (long long) n11, (long long) m, dup ? " dup" : "");
    } else {
        snprintf(name, sizeof(name), "MUL_MAT    k=%lld n=%lld m=%lld b2=%lld%s", (long long) k, (long long) n,
                 (long long) m, (long long) b2, exact ? " exact" : "");
    }

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_wp = ggml_init(ip);  // plain weights
    ggml_context * ctx_wr = ggml_init(ip);  // repacked weights
    ggml_context * ctx    = ggml_init(ip);  // activations, ids, graph

    const int64_t ne2 = is_id ? n_exp : 1;
    ggml_tensor * wp = ggml_new_tensor_3d(ctx_wp, GGML_TYPE_Q4_K, k, n, ne2);
    ggml_tensor * wr = ggml_new_tensor_3d(ctx_wr, GGML_TYPE_Q4_K, k, n, ne2);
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
        printf("  %-72s FAIL (not repacked: supports_op=%d extra=%p)\n", name, ggml_backend_dev_supports_op(tc.dev, op_r),
               wr->extra);
        ok = false;
    }

    // bytes rule (docs/tasks/README.md item 6a): a repack may not add bytes per weight. TG on the target is
    // memory-bound, so the repacked weights must occupy exactly the plain GGUF size (4.5 bpw for Q4_K).
    const size_t bytes_plain = ggml_backend_buffer_get_size(buf_wp);
    const size_t bytes_rep   = ggml_backend_buffer_get_size(buf_wr);
    if (bytes_rep != bytes_plain) {
        printf("  %-72s FAIL (bytes: repacked %zu > plain %zu, +%.1f %%)\n", name, bytes_rep, bytes_plain,
               100.0 * ((double) bytes_rep - (double) bytes_plain) / (double) bytes_plain);
        ok = false;
    }

    if (ok) {
        const std::vector<uint8_t> wq = random_q4_K(k, n * ne2);
        ggml_backend_tensor_set(wp, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());  // repack happens here

        const std::vector<float> xv = exact ? exact_q8K_f32(k, ggml_nelements(x) / k) : random_f32(ggml_nelements(x));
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
                    iv[t * n_used + j] = dup ? 0 : perm[j];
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
        const double max_nmse = 1e-10;
        const cmp_result r1 = compare(o_plain, o_rep);
        const cmp_result r2 = compare(o_plain, o_rep_ref);
        const cmp_result r3 = compare(o_rep_ref, o_rep);
        ok = r1.nmse <= max_nmse && r2.nmse <= max_nmse && r3.nmse <= max_nmse;
        printf("  %-72s nmse rep=%.2e ref=%.2e rep-vs-ref=%.2e  %s\n", name, r1.nmse, r2.nmse, r3.nmse, ok ? "OK" : "FAIL");

        if (ok && exact && !is_id) {
            // scalar reference: dequantized weights (fp32) times the exact integer activations, in double
            const int64_t nrows = n;
            const size_t  rowb  = ggml_row_size(GGML_TYPE_Q4_K, k);
            std::vector<float> wf(k * nrows);
            ggml_to_float_t to_float = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
            GGML_ASSERT(to_float != nullptr);
            for (int64_t r = 0; r < nrows; ++r) {
                to_float(wq.data() + r * rowb, wf.data() + r * k, k);
            }
            std::vector<float> ref((size_t) ggml_nelements(op_p));
            for (int64_t c = 0; c < m * b2; ++c) {
                for (int64_t r = 0; r < nrows; ++r) {
                    double sum = 0.0;
                    for (int64_t j = 0; j < k; ++j) {
                        sum += (double) wf[r * k + j] * (double) xv[c * k + j];
                    }
                    ref[c * nrows + r] = (float) sum;
                }
            }
            const cmp_result e1 = compare(ref, o_plain);
            const cmp_result e2 = compare(ref, o_rep);
            const cmp_result e3 = compare(ref, o_rep_ref);
            const double max_exact = 1e-12;
            const bool ok_e = e1.nmse <= max_exact && e2.nmse <= max_exact && e3.nmse <= max_exact;
            printf("  %-72s vs scalar ref (double): plain=%.2e rep=%.2e rep_ref=%.2e  %s\n", "", e1.nmse, e2.nmse, e3.nmse,
                   ok_e ? "OK" : "FAIL");
            ok = ok && ok_e;
        }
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

// Batch invariance (D1 spec decoding, #27 GGML_CPU_BATCH_INVARIANT_N): a matmul with m > 1 columns must give the same
// result per column as m = 1, bit for bit, or greedy speculative verification diverges from plain decoding. The
// repacked GEMV computes every output element as an independent dot product over the 256-blocks, so this must hold
// for any column count (the 1..4 / > 4 column chunking only changes which call does the work).
static bool check_batch_invariance(test_ctx & tc, int64_t k, int64_t n, int64_t m) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);  // weights (repack buffer)
    ggml_context * ctx   = ggml_init(ip);  // activations, outputs, graph
    ggml_tensor * w   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, k, n);
    ggml_tensor * x1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * xm  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * op1 = ggml_mul_mat(ctx, w, x1);
    ggml_tensor * opm = ggml_mul_mat(ctx, w, xm);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    ggml_backend_buffer_t buf   = ggml_backend_alloc_ctx_tensors(ctx, tc.backend);

    bool ok = w->extra != nullptr;
    if (ok) {
        const std::vector<uint8_t> wq = random_q4_K(k, n);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        const std::vector<float> xmv = random_f32(k * m);
        ggml_backend_tensor_set(xm, xmv.data(),  0, xmv.size() * sizeof(float));

        ggml_cgraph * gm = ggml_new_graph(ctx);
        ggml_build_forward_expand(gm, opm);
        GGML_ASSERT(ggml_backend_graph_compute(tc.backend, gm) == GGML_STATUS_SUCCESS);
        std::vector<float> om(n * m);
        ggml_backend_tensor_get(opm, om.data(), 0, om.size() * sizeof(float));

        if (const char * path = std::getenv("Q4K_DUMP")) {
            FILE * fp = std::fopen(path, "ab");
            GGML_ASSERT(fp && std::fwrite(om.data(), sizeof(float), om.size(), fp) == om.size());
            std::fclose(fp);
        }
        ggml_cgraph * g1 = ggml_new_graph(ctx);
        ggml_build_forward_expand(g1, op1);
        std::vector<float> o1(n);
        int64_t n_diff = 0;
        for (int64_t c = 0; c < m; ++c) {
            ggml_backend_tensor_set(x1, xmv.data() + c * k, 0, k * sizeof(float));
            GGML_ASSERT(ggml_backend_graph_compute(tc.backend, g1) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(op1, o1.data(), 0, n * sizeof(float));
            for (int64_t r = 0; r < n; ++r) {
                if (memcmp(&om[c * n + r], &o1[r], sizeof(float)) != 0) {
                    n_diff++;
                }
            }
        }
        ok = n_diff == 0;
        printf("  %-72s m=1 vs m=%lld: %lld of %lld differ  %s\n",
               ("batch invariant k=" + std::to_string(k) + " n=" + std::to_string(n)).c_str(), (long long) m,
               (long long) n_diff, (long long) (m * n), ok ? "OK" : "FAIL");
    } else {
        printf("  %-72s FAIL (not repacked)\n", "batch invariant");
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    ggml_free(ctx_w);
    return ok;
}


static bool check_unsupported(test_ctx & tc, int64_t k, int64_t n) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, k, n);
    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * op = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, tc.repack_buft);
    const bool sup = ggml_backend_dev_supports_op(tc.dev, op);
    printf("  %-72s %s\n", ("unsupported shape k=" + std::to_string(k) + " n=" + std::to_string(n) + " refused").c_str(),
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

    printf("test-q4k-repack: %d thread(s)\n", n_threads);

    int n_fail = 0;
    int n_run  = 0;
    auto tally = [&](bool ok) { n_run++; n_fail += ok ? 0 : 1; };

    // MUL_MAT: k = 1 super-block, odd block counts, glm-5.3 hidden 6144 (24 blocks); m = 1..4 (GEMV), 5/8/17 (chunked)
    const int64_t ks[] = { 256, 768, 1280, 6144 };
    const int64_t ns[] = { 4, 12, 36 };
    const int64_t ms[] = { 1, 2, 3, 4, 5, 8, 17 };
    for (int64_t k : ks) {
        for (int64_t n : ns) {
            for (int64_t m : ms) {
                tally(run_case(tc, false, k, n, m, 1, 0, 0, 0, false));
            }
        }
    }
    // PP tiles of eight, every even tail size, odd tails, and two full row tiles.
    for (int64_t m : { 17, 18, 19, 21, 23, 32, 33, 64, 512 }) {
        tally(run_case(tc, false, 768, 36, m, 1, 0, 0, 0, true));
    }
    tally(run_case(tc, false, 1024, 1028, 33, 1, 0, 0, 0, false));
    tally(run_case(tc, false, 256, 64, 17, 2, 0, 0, 0, false));

    // larger row count (row tiles and thread split), batched src1
    tally(run_case(tc, false, 1024, 1028, 1, 1, 0, 0, 0, false));
    tally(run_case(tc, false, 1024, 1028, 9, 1, 0, 0, 0, false));
    tally(run_case(tc, false, 256, 64, 3, 2, 0, 0, 0, false));

    // the shapes of a real Q4_K model (SmolLM2-135M ffn_down: k = n_ff = 1536, n = n_embd = 576)
    for (int64_t m : { 1, 2, 3, 4, 5, 8 }) {
        tally(run_case(tc, false, 1536, 576, m, 1, 0, 0, 0, true));
    }

    // exact-q8_K activations vs the double-precision scalar reference
    for (int64_t k : { 256, 768, 6144 }) {
        for (int64_t m : { 1, 2, 3, 5 }) {
            tally(run_case(tc, false, k, 12, m, 1, 0, 0, 0, true));
        }
    }
    tally(run_case(tc, false, 1024, 36, 2, 2, 0, 0, 0, true));

    // MUL_MAT_ID: broadcast src1 (up/gate, n11 = 1) and per-slot src1 (down, n11 = n_used)
    const int64_t toks[] = { 1, 2, 3, 9 };
    for (int64_t t : toks) {
        tally(run_case(tc, true, 256, 64, t, 1, 8, 2, 1, false));
        tally(run_case(tc, true, 512, 36, t, 1, 8, 2, 2, false));
        tally(run_case(tc, true, 768, 20, t, 1, 6, 3, 3, false));
    }
    tally(run_case(tc, true, 1024, 128, 33, 1, 16, 4, 1, false));
    // repeated expert ids within a token's row: the per-expert row map must hold n_used * n_tok entries
    tally(run_case(tc, true, 256, 64, 9, 1, 8, 2, 1, false, true));
    tally(run_case(tc, true, 512, 36, 9, 1, 8, 2, 2, false, true));
    tally(run_case(tc, true, 1024, 128, 7, 1, 16, 4, 1, false, true));

    // Force one expert to receive >16 columns (ordinary broadcast/per-slot and full-capacity
    // duplicate-id row maps). All three experts are selected in the per-slot case; duplicate slots force deterministic tails.
    for (int64_t t : { 17, 19, 21, 23, 33 }) {
        tally(run_case(tc, true, 768, 36, t, 1, 3, 3, 1, false));
        tally(run_case(tc, true, 768, 36, t, 1, 3, 3, 3, false));
        tally(run_case(tc, true, 512, 36, t, 1, 3, 3, 1, false, true));
        tally(run_case(tc, true, 512, 36, t, 1, 3, 3, 3, false, true));
    }

    // Cover every speculative batch width, including four-column chunks with distinct inputs and all tails.
    for (int64_t m = 1; m <= 16; ++m) {
        tally(check_batch_invariance(tc, 768, 36, m));
    }
    tally(check_batch_invariance(tc, 1536, 576, 2));
    tally(check_batch_invariance(tc, 1536, 576, 9));
    tally(check_batch_invariance(tc, 1024, 128, 16));
    tally(check_batch_invariance(tc, 768, 36, 17));
    tally(check_batch_invariance(tc, 768, 36, 23));
    tally(check_batch_invariance(tc, 768, 36, 64));

    tally(check_unsupported(tc, 256, 6));
    tally(check_unsupported(tc, 512, 2));

    ggml_backend_free(backend);

    printf("%d/%d tests passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
