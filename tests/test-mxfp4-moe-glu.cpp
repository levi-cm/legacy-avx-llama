// Task 022: fused MoE gate+up+GLU on SNB MXFP4 R4 repacked experts (ggml-cpu fusion of
//   gate = MUL_MAT_ID(w_gate, x, ids), up = MUL_MAT_ID(w_up, x, ids), GLU(gate, up) [SWIGLU or SWIGLU_CLAMP]).
//
// test-backend-ops never allocates weights in CPU_REPACK, so it cannot see this path. This test builds the MoE
// FFN pattern of build_moe_ffn and compares four paths:
//   fused   : CPU_REPACK weights, default fusion. Checked to be really fused: the gate/up tensors are pre-filled
//             with a NaN sentinel and must still hold it after the run (the fused op never writes them).
//   unfused : the same repacked weights and kernel, fusion blocked by marking gate as a graph output
//             (ggml_can_fuse_subgraph refuses); gate/up must be written. Must be bit-identical to fused.
//   ref     : CPU_REPACK with use_ref (scalar kernel on the repacked layout, fusion off)
//   plain   : plain-buffer weights (vec_dot_mxfp4_q8_0 + GLU op)
// Plus negative cases that must NOT fuse (GEGLU, gate with a second consumer) and still give correct results.
//
// usage: test-mxfp4-moe-glu [n_threads (default 1)]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(22);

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
    std::uniform_real_distribution<float> scale(-4.0f, 2.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 32; ++b) {
            // per-block magnitudes 2^-4..2^2: gate/up outputs then spread around the clamp limit used below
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

static double nmse(const std::vector<float> & ref, const std::vector<float> & out) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(out[i])) {
            return INFINITY;
        }
        const double d = (double) ref[i] - (double) out[i];
        num += d * d;
        den += (double) ref[i] * ref[i];
    }
    return den > 0 ? num / den : num;
}

// largest distance in units in the last place (0 = bit-identical)
static int64_t max_ulp(const std::vector<float> & a, const std::vector<float> & b) {
    int64_t mx = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int32_t ia, ib;
        memcpy(&ia, &a[i], 4);
        memcpy(&ib, &b[i], 4);
        // map to a monotonic integer line (sign-magnitude -> two's complement)
        const int64_t la = ia < 0 ? (int64_t) INT32_MIN - ia : ia;
        const int64_t lb = ib < 0 ? (int64_t) INT32_MIN - ib : ib;
        mx = std::max(mx, la > lb ? la - lb : lb - la);
    }
    return mx;
}

static bool all_sentinel(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size());
    return std::all_of(v.begin(), v.end(), [](uint8_t x) { return x == 0xFF; });
}

static void fill_sentinel(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t), 0xFF);  // 0xFFFFFFFF = NaN
    ggml_backend_tensor_set(t, v.data(), 0, v.size());
}

struct test_ctx {
    ggml_backend_t             backend;
    ggml_backend_dev_t         dev;
    ggml_backend_buffer_type_t repack_buft;
    void (*set_use_ref)(ggml_backend_t, bool);
};

enum glu_kind { GLU_SWIGLU, GLU_SWIGLU_CLAMP, GLU_GEGLU };

static ggml_tensor * make_glu(ggml_context * ctx, glu_kind kind, ggml_tensor * gate, ggml_tensor * up, float limit) {
    switch (kind) {
        case GLU_SWIGLU:       return ggml_swiglu_split(ctx, gate, up);
        case GLU_SWIGLU_CLAMP: return ggml_swiglu_clamp(ctx, gate, up, limit);
        case GLU_GEGLU:        return ggml_geglu_split(ctx, gate, up);
    }
    return nullptr;
}

// w_gate, w_up: [k, n_ff, n_exp]; x: [k, n11, n_tok]; ids: [n_used, n_tok]
// up_first: graph order up, gate, glu (default DFS order from the glu is gate, up, glu)
// extra_use: give gate a second consumer (must block the fusion)
// with_neg: one id per token in the first token set to -1
static bool run_case(test_ctx & tc, glu_kind kind, int64_t k, int64_t n_ff, int64_t n_exp, int n_used, int64_t n_tok,
                     int64_t n11, bool up_first, bool extra_use, bool with_neg) {
    const float limit = 10.0f;
    const bool  expect_fused = kind != GLU_GEGLU && !extra_use;

    char name[256];
    snprintf(name, sizeof(name), "%s k=%lld n_ff=%lld n_exp=%lld n_used=%d n_tok=%lld n11=%lld%s%s%s",
             kind == GLU_SWIGLU ? "swiglu      " : kind == GLU_SWIGLU_CLAMP ? "swiglu_clamp" : "geglu       ", (long long) k,
             (long long) n_ff, (long long) n_exp, n_used, (long long) n_tok, (long long) n11, up_first ? " up-first" : "",
             extra_use ? " gate-2-uses" : "", with_neg ? " id=-1" : "");

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + 8 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_wp = ggml_init(ip);  // plain weights
    ggml_context * ctx_wr = ggml_init(ip);  // repacked weights
    ggml_context * ctx    = ggml_init(ip);  // activations, ids, results

    ggml_tensor * wgp = ggml_new_tensor_3d(ctx_wp, GGML_TYPE_MXFP4, k, n_ff, n_exp);
    ggml_tensor * wup = ggml_new_tensor_3d(ctx_wp, GGML_TYPE_MXFP4, k, n_ff, n_exp);
    ggml_tensor * wgr = ggml_new_tensor_3d(ctx_wr, GGML_TYPE_MXFP4, k, n_ff, n_exp);
    ggml_tensor * wur = ggml_new_tensor_3d(ctx_wr, GGML_TYPE_MXFP4, k, n_ff, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n11, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

    struct pattern {
        ggml_tensor * gate;
        ggml_tensor * up;
        ggml_tensor * out;  // glu, or glu + gate for extra_use
    };
    auto build = [&](ggml_tensor * wg, ggml_tensor * wu, bool block) {
        pattern p;
        p.gate = ggml_mul_mat_id(ctx, wg, x, ids);
        p.up   = ggml_mul_mat_id(ctx, wu, x, ids);
        p.out = make_glu(ctx, kind, p.gate, p.up, limit);
        if (extra_use) {
            p.out = ggml_add(ctx, p.out, p.gate);
        }
        if (block) {
            ggml_set_output(p.gate);  // a requested output cannot be fused away
        }
        return p;
    };
    pattern pf = build(wgr, wur, false);  // fused
    pattern pu = build(wgr, wur, true);   // unfused, same kernel
    pattern pp = build(wgp, wup, false);  // plain buffer

    ggml_backend_buffer_t buf_wp = ggml_backend_alloc_ctx_tensors(ctx_wp, tc.backend);
    ggml_backend_buffer_t buf_wr = ggml_backend_alloc_ctx_tensors_from_buft(ctx_wr, tc.repack_buft);
    ggml_backend_buffer_t buf    = ggml_backend_alloc_ctx_tensors(ctx, tc.backend);

    bool ok = true;
    std::string why;
    if (wgr->extra == nullptr || wur->extra == nullptr || !ggml_backend_dev_supports_op(tc.dev, pf.gate)) {
        why = "weights not repacked";
        ok  = false;
    }

    if (ok) {
        const std::vector<uint8_t> qg = random_mxfp4(k, n_ff * n_exp);
        const std::vector<uint8_t> qu = random_mxfp4(k, n_ff * n_exp);
        ggml_backend_tensor_set(wgp, qg.data(), 0, qg.size());
        ggml_backend_tensor_set(wup, qu.data(), 0, qu.size());
        ggml_backend_tensor_set(wgr, qg.data(), 0, qg.size());  // repack happens here
        ggml_backend_tensor_set(wur, qu.data(), 0, qu.size());

        const std::vector<float> xv = random_f32(ggml_nelements(x));
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));

        std::vector<int32_t> iv(n_used * n_tok);
        std::vector<int32_t> perm(n_exp);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t e = 0; e < n_exp; ++e) {
                perm[e] = (int32_t) e;
            }
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int j = 0; j < n_used; ++j) {
                iv[t * n_used + j] = perm[j];
            }
        }
        if (with_neg) {
            iv[n_used / 2] = -1;
        }
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));

        auto compute = [&](const pattern & p, bool use_ref) {
            fill_sentinel(p.gate);
            fill_sentinel(p.up);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            if (up_first) {
                ggml_build_forward_expand(gf, p.up);  // graph order up, gate, glu (DFS from glu gives gate, up, glu)
            }
            ggml_build_forward_expand(gf, p.out);
            tc.set_use_ref(tc.backend, use_ref);
            const ggml_status st = ggml_backend_graph_compute(tc.backend, gf);
            tc.set_use_ref(tc.backend, false);
            GGML_ASSERT(st == GGML_STATUS_SUCCESS);
            std::vector<float> out(ggml_nelements(p.out));
            ggml_backend_tensor_get(p.out, out.data(), 0, out.size() * sizeof(float));
            return out;
        };

        const std::vector<float> o_fused = compute(pf, false);
        const bool               fused   = all_sentinel(pf.gate) && all_sentinel(pf.up);
        const std::vector<float> o_unf   = compute(pu, false);
        const bool               unf_ran = !all_sentinel(pu.gate) && !all_sentinel(pu.up);

        // share of outputs where the clamp is active (gate > limit or |up| > limit), from the unfused gate/up
        double clamped = 0.0;
        {
            std::vector<float> g(ggml_nelements(pu.gate)), u(ggml_nelements(pu.up));
            ggml_backend_tensor_get(pu.gate, g.data(), 0, g.size() * sizeof(float));
            ggml_backend_tensor_get(pu.up, u.data(), 0, u.size() * sizeof(float));
            for (size_t i = 0; i < g.size(); ++i) {
                clamped += (g[i] > limit || std::fabs(u[i]) > limit) ? 1.0 : 0.0;
            }
            clamped = 100.0 * clamped / (double) g.size();
        }

        const std::vector<float> o_ref   = compute(pf, true);
        const std::vector<float> o_plain = compute(pp, false);

        // gate/up come from the same kernel on the same packed activation, and the GLU functions are element-wise,
        // so fused == unfused bit for bit; vs the scalar reference and the plain path only the fp32 order differs
        const int64_t ulp       = max_ulp(o_unf, o_fused);
        const double  e_ref     = nmse(o_ref, o_fused);
        const double  e_plain   = nmse(o_plain, o_fused);
        const double  max_nmse  = 1e-10;

        if (fused != expect_fused) {
            why += expect_fused ? " not fused" : " fused but must not be";
            ok = false;
        }
        if (!unf_ran) {
            why += " blocked graph did not run unfused";
            ok = false;
        }
        if (ulp != 0) {
            why += " fused != unfused";
            ok = false;
        }
        if (!(e_ref <= max_nmse && e_plain <= max_nmse)) {
            why += " nmse";
            ok = false;
        }
        printf("  %-92s %s ulp=%lld nmse ref=%.2e plain=%.2e clamp-active=%4.1f%%  %s%s\n", name, fused ? "fused  " : "unfused",
               (long long) ulp, e_ref, e_plain, clamped, ok ? "OK" : "FAIL", why.c_str());
    } else {
        printf("  %-92s FAIL (%s)\n", name, why.c_str());
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_wr);
    ggml_backend_buffer_free(buf_wp);
    ggml_free(ctx);
    ggml_free(ctx_wr);
    ggml_free(ctx_wp);
    return ok;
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
    if (getenv("GGML_CPU_DISABLE_FUSION") || getenv("GGML_CPU_DISABLE_MOE_FUSION")) {
        printf("note: a fusion-disabling env var is set; the fused-path checks will fail\n");
    }

    printf("test-mxfp4-moe-glu: %d thread(s)\n", n_threads);

    int n_fail = 0;
    int n_run  = 0;
    auto tally = [&](bool ok) { n_run++; n_fail += ok ? 0 : 1; };

    // TG (1..4 tokens) and PP-sized batches, n_expert_used 6 (DSV4.1) and 8 (GLM / qwen3moe), both GLU variants.
    // n_ff = 36 / 260: 9 / 65 groups of 4 rows, so thread splits are uneven and 260 needs two scratch tiles.
    const int64_t toks[] = { 1, 2, 3, 4, 9, 33 };
    for (glu_kind kind : { GLU_SWIGLU_CLAMP, GLU_SWIGLU }) {
        for (int64_t t : toks) {
            tally(run_case(tc, kind, 256, 36, 16, 6, t, 1, false, false, false));
            tally(run_case(tc, kind, 96, 260, 32, 8, t, 1, false, false, false));
        }
        // larger k (gpt-oss 2880 = 90 blocks, odd pair count), up-first graph order, per-slot src1, id -1
        tally(run_case(tc, kind, 2880, 64, 8, 6, 2, 1, false, false, false));
        tally(run_case(tc, kind, 512, 128, 16, 8, 3, 1, true, false, false));
        tally(run_case(tc, kind, 128, 36, 8, 6, 4, 6, false, false, false));
        tally(run_case(tc, kind, 128, 36, 8, 6, 2, 1, false, false, true));
        tally(run_case(tc, kind, 256, 64, 16, 8, 64, 1, false, false, false));  // PP: >4 columns per expert
    }
    // must not fuse: other GLU op, gate with a second consumer
    tally(run_case(tc, GLU_GEGLU, 256, 36, 16, 6, 2, 1, false, false, false));
    tally(run_case(tc, GLU_SWIGLU_CLAMP, 256, 36, 16, 6, 2, 1, false, true, false));

    ggml_backend_free(backend);

    printf("%d/%d tests passed\n", n_run - n_fail, n_run);
    return n_fail == 0 ? 0 : 1;
}
