// Routed experts row-sharded by NUMA node (task 032): CPU_NUMA_SHARD buffer type + node-aware MUL_MAT_ID split.
//
// Checks, with N fake nodes (GGML_NUMA_FAKE_NODES, default 2) and T threads (argv[1] or GGML_NUMA_SHARD_TEST_THREADS,
// default N; PCAlina rule D29: <= 2):
//   1. layout: node k's part holds exactly rows R_k of every expert (plain types: byte-compare with the source),
//      get_tensor gives the source back (standard layout), parts start on a page offset from t->data;
//   2. work split (white box, every nth in 1..3N+1): each thread's segments lie in its node's rows (node = ith % N
//      once nth >= N), every row of an expert is computed by exactly one thread;
//   3. MUL_MAT_ID on the sharded weight is bit-identical to the same op on the unsharded weight (plain CPU buffer for
//      plain types: vec_dot and tiled K-quant paths; CPU_REPACK for MXFP4: the SNB R4 kernel), TG and PP batches,
//      an uneven row split (rows not a multiple of 64 N) and n_expert_used 1..6;
//   4. poison: zeroing node 1's part changes only output rows in R_1 (and some of them), restoring it gives the
//      bit-identical result again - rows R_1 are read from node 1's part and nowhere else;
//   5. MoE FFN (MXFP4, SNB R4): fused gate+up+SWIGLU(_CLAMP) (#17) and down, sharded vs CPU_REPACK, byte-identical,
//      fusion really taken (gate/up keep a NaN sentinel), poison of gate's node-1 part changes only GLU rows in R_1;
//   6. Linux real mode (GGML_NUMA_SHARD_TEST_REAL=1): /proc/self/numa_maps lists bind: ranges of the node parts.
//   7. Edge matrix (GGML_NUMA_SHARD_TEST_EDGES=1): 256 experts, skewed/duplicate/skipped routing,
//      empty and unequal shards, per-slot inputs, n=16/17/512 and exact batch-1 comparisons.
//      Explicit death test: argv[1] --reject-id <type> <low|high>, expecting the id assertion.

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

static int env_int(const char * name, int def) {
    const char * v = getenv(name);
    return (v && *v) ? atoi(v) : def;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static std::mt19937 rng(32);

static std::vector<uint8_t> make_weight(ggml_type type, int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc(-4.0f, 2.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 32; ++b) {
            const float s = std::exp2(sc(rng)); // per-block magnitudes: exercises the scales / clamp
            for (int j = 0; j < 32; ++j) {
                f[r * k + b * 32 + j] = s * u(rng);
            }
        }
    }
    std::vector<uint8_t> out(ggml_row_size(type, k) * nrows);
    if (type == GGML_TYPE_F32) {
        memcpy(out.data(), f.data(), out.size());
    } else {
        ggml_quantize_chunk(type, f.data(), out.data(), 0, nrows, k, nullptr);
    }
    return out;
}

static std::vector<float> random_f32(size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = d(rng);
    }
    return v;
}

static std::vector<int32_t> random_ids(int64_t n_exp, int n_used, int64_t n_tok) {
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
    return iv;
}

static std::vector<uint8_t> read_bytes(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size());
    return v;
}

static void compute(ggml_backend_t be, ggml_context * ctx, ggml_tensor * out, ggml_tensor * first = nullptr) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (first) {
        ggml_build_forward_expand(gf, first);
    }
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed");
}

// float elements (rows of length m along dim 0) that differ bitwise: total, and how many of them lie outside [r0, r1)
static void diff_rows(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, int64_t m, int64_t r0, int64_t r1,
                      size_t * n_diff, size_t * n_outside) {
    *n_diff = *n_outside = 0;
    for (size_t i = 0; i + 4 <= a.size(); i += 4) {
        if (memcmp(&a[i], &b[i], 4) != 0) {
            (*n_diff)++;
            const int64_t row = (int64_t) (i / 4) % m;
            if (row < r0 || row >= r1) {
                (*n_outside)++;
            }
        }
    }
}

static ggml_backend_buffer_type_t find_extra_buft(ggml_backend_dev_t dev, const char * name) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!get_extra) {
        return nullptr;
    }
    for (ggml_backend_buffer_type_t * b = get_extra(dev); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), name) == 0) {
            return *b;
        }
    }
    return nullptr;
}

struct env {
    ggml_backend_t             be;
    ggml_backend_dev_t         dev;
    ggml_backend_buffer_type_t shard;
    ggml_backend_buffer_type_t repack; // CPU_REPACK (nullptr if this build has none)
    bool                       r4;     // MXFP4 experts get a sharding-aware repacked layout (SNB R4; needs AVX)
    int                        n;      // nodes
    int                        nth;
};

// 2. the work split, white box
static void check_work_split(const env & E, ggml_tensor * w, int unit) {
    int64_t total_bad = 0;
    for (int nth = 1; nth <= 3 * E.n + 1; ++nth) {
        std::vector<int> owner(w->ne[1], -1);
        for (int ith = 0; ith < nth; ++ith) {
            int n_seg = 0, node[8];
            int64_t r0[8], r1[8];
            ggml_backend_cpu_numa_shard_work(w, ith, nth, unit, &n_seg, node, r0, r1);
            for (int s = 0; s < n_seg; ++s) {
                size_t sz;
                int64_t nr0, nr1;
                CHECK(ggml_backend_cpu_numa_shard_part(w, node[s], &sz, &nr0, &nr1) != nullptr, "segment without a node part");
                if (nth >= E.n) {
                    total_bad += node[s] != ith % E.n;
                }
                total_bad += r0[s] < nr0 || r1[s] > nr1;
                for (int64_t r = r0[s]; r < r1[s]; ++r) {
                    total_bad += owner[r] != -1;
                    owner[r] = ith;
                }
            }
        }
        for (int64_t r = 0; r < w->ne[1]; ++r) {
            total_bad += owner[r] == -1;
        }
    }
    CHECK(total_bad == 0, "work split: %lld violations (row outside the node, wrong node or row not computed exactly once)",
          (long long) total_bad);
}

// 1. layout of a plain-type sharded weight
static void check_layout(const env & E, ggml_tensor * w, const std::vector<uint8_t> & src, bool repacked) {
    const int64_t n_exp = w->ne[2];
    const size_t  nb1   = w->nb[1];
    for (int k = 0; k < E.n; ++k) {
        size_t  sz;
        int64_t r0, r1;
        const uint8_t * p = (const uint8_t *) ggml_backend_cpu_numa_shard_part(w, k, &sz, &r0, &r1);
        CHECK(p != nullptr && sz == (size_t) (n_exp * (r1 - r0)) * nb1, "node %d part missing or wrong size", k);
        if (!p) {
            continue;
        }
        CHECK(((size_t) (p - (const uint8_t *) w->data)) % 4096 == 0, "node %d part not page-offset", k);
        if (!repacked) {
            for (int64_t a = 0; a < n_exp; ++a) {
                const size_t len = (size_t) (r1 - r0) * nb1;
                CHECK(memcmp(p + a * len, src.data() + (size_t) a * w->nb[2] + r0 * nb1, len) == 0,
                      "node %d part, expert %lld: bytes differ from rows [%lld, %lld) of the source", k, (long long) a,
                      (long long) r0, (long long) r1);
            }
        }
    }
    if (!repacked) {
        CHECK(read_bytes(w) == src, "get_tensor of the sharded weight != source");
    }
}

// 3. + 4. MUL_MAT_ID: sharded vs unsharded, poison node 1
enum class routing { random, duplicate, each_once, skip, skip_all, invalid_low, invalid_high };

static std::vector<int32_t> edge_ids(int64_t n_exp, int n_used, int64_t n_tok, routing route) {
    auto iv = random_ids(n_exp, n_used, n_tok);
    for (size_t i = 0; i < iv.size(); ++i) {
        switch (route) {
            case routing::duplicate: iv[i] = (int32_t) (n_exp - 1); break;
            case routing::each_once: iv[i] = (int32_t) (i % n_exp); break;
            case routing::skip:      iv[i] = i % 3 == 0 ? -1 : (int32_t) (i % n_exp); break;
            case routing::skip_all:  iv[i] = -1; break;
            case routing::invalid_low:  iv[i] = -2; break;
            case routing::invalid_high: iv[i] = (int32_t) n_exp; break;
            default: break;
        }
    }
    return iv;
}

static bool run_mmid(const env & E, ggml_type type, int64_t K, int64_t M, int64_t n_exp, int n_used, int64_t n_tok,
                     bool duplicate_ids = false, bool per_slot = false, routing route = routing::random, bool batch_check = false) {
    const bool repacked_type = E.r4 && M % 4 == 0 && (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K ||
        type == GGML_TYPE_Q4_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS);
    ggml_backend_buffer_type_t ref_buft = repacked_type ? E.repack : ggml_backend_cpu_buffer_type();

    ggml_init_params ip = { 32 * ggml_tensor_overhead() + 8 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_s = ggml_init(ip);
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * ws  = ggml_new_tensor_3d(ctx_s, type, K, M, n_exp);
    ggml_tensor * wr  = ggml_new_tensor_3d(ctx_r, type, K, M, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, per_slot ? n_used : 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * ys  = ggml_mul_mat_id(ctx, ws, x, ids);
    ggml_tensor * yr  = ggml_mul_mat_id(ctx, wr, x, ids);
    ggml_tensor * x1 = nullptr, * ids1 = nullptr, * y1 = nullptr;
    if (batch_check) {
        x1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, x->ne[1], 1);
        ids1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
        y1 = ggml_mul_mat_id(ctx, ws, x1, ids1);
    }

    ggml_backend_buffer_t bs = ggml_backend_alloc_ctx_tensors_from_buft(ctx_s, E.shard);
    ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, ref_buft);
    ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ctx, E.be);

    char label[160];
    snprintf(label, sizeof(label), "MUL_MAT_ID %-7s K=%-4lld M=%-4lld E=%-2lld used=%d tok=%-3lld %s slot=%d route=%d batch=%d", ggml_type_name(type),
             (long long) K, (long long) M, (long long) n_exp, n_used, (long long) n_tok, repacked_type ? "(R4 repack)" : "(plain)", per_slot, (int) route, batch_check);

    bool ok = bs && br && ba && ggml_backend_dev_supports_op(E.dev, ys);
    CHECK(ok, "%s: alloc failed or op not supported", label);
    if (ok) {
        const std::vector<uint8_t> wq = make_weight(type, K, M * n_exp);
        ggml_backend_tensor_set(ws, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(wr, wq.data(), 0, wq.size());
        const std::vector<float> xv = random_f32(ggml_nelements(x));
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        // Exercise the duplicate-id row map's worst case (all pairs owned by one expert), and PP > 16.
        const std::vector<int32_t> iv = edge_ids(n_exp, n_used, n_tok, duplicate_ids ? routing::duplicate : route);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));

        CHECK((ws->extra != nullptr) == repacked_type, "%s: unexpected shard layout", label);
        check_layout(E, ws, wq, repacked_type);
        if (repacked_type) {
            for (int k = 0; k < E.n; ++k) {
                size_t sz;
                int64_t r0, r1;
                const uint8_t * part = (const uint8_t *) ggml_backend_cpu_numa_shard_part(ws, k, &sz, &r0, &r1);
                const size_t len = (size_t) (r1 - r0) * ws->nb[1];
                for (int64_t a = 0; part && a < n_exp; ++a) {
                    CHECK(memcmp(part + a * len, (const char *) wr->data + a * wr->nb[2] + r0 * wr->nb[1], len) == 0,
                          "%s: node %d expert %lld differs from x1 repacked bytes", label, k, (long long) a);
                }
            }
        }
        check_work_split(E, ws, repacked_type ? 4 : 16);

        const std::vector<uint8_t> sentinel(ggml_nbytes(ys), 0xFF);
        ggml_backend_tensor_set(ys, sentinel.data(), 0, sentinel.size());
        ggml_backend_tensor_set(yr, sentinel.data(), 0, sentinel.size());
        if (route == routing::invalid_low || route == routing::invalid_high) {
            // Run only on explicit request as a death test: the checked id contract must abort.
            compute(E.be, ctx, ys);
            CHECK(false, "%s: invalid id was not rejected", label);
            std::exit(2);
        }
        compute(E.be, ctx, yr);
        compute(E.be, ctx, ys);
        const std::vector<uint8_t> o_ref = read_bytes(yr);
        const std::vector<uint8_t> o_sh  = read_bytes(ys);
        size_t d0, out0;
        diff_rows(o_sh, o_ref, M, 0, M, &d0, &out0);
        CHECK(d0 == 0, "%s: %zu of %zu values differ from the unsharded result", label, d0, o_ref.size() / 4);
        ok = ok && d0 == 0;
        // Independently check skipped slots, not just equality between two paths.
        size_t nonfinite = 0;
        for (size_t i = 0; i < iv.size(); ++i) {
            if (iv[i] == -1) {
                const auto first = o_sh.begin() + i * M * sizeof(float);
                CHECK(std::all_of(first, first + M * sizeof(float), [](uint8_t b) { return b == 0; }),
                      "%s: skipped slot %zu is not +0", label, i);
            } else {
                for (int64_t r = 0; r < M; ++r) {
                    float value;
                    memcpy(&value, o_sh.data() + (i * M + r) * sizeof(float), sizeof(value));
                    nonfinite += !std::isfinite(value);
                }
            }
        }
        CHECK(nonfinite == 0, "%s: %zu nonfinite values (possible unwritten output rows)", label, nonfinite);
        ok = ok && nonfinite == 0;
        if (batch_check) {
            ggml_cgraph * one = ggml_new_graph(ctx);
            ggml_build_forward_expand(one, y1);
            for (int64_t token = 0; token < n_tok; ++token) {
                ggml_backend_tensor_set(x1, xv.data() + token * K * x->ne[1], 0, ggml_nbytes(x1));
                ggml_backend_tensor_set(ids1, iv.data() + token * n_used, 0, ggml_nbytes(ids1));
                CHECK(ggml_backend_graph_compute(E.be, one) == GGML_STATUS_SUCCESS, "%s: batch-1 compute failed", label);
                const auto single = read_bytes(y1);
                const bool same = memcmp(single.data(), o_sh.data() + token * single.size(), single.size()) == 0;
                CHECK(same, "%s: token %lld differs from batch-1", label, (long long) token);
                ok = ok && same;
            }
        }

        // poison node 1's part: only rows R_1 may change
        size_t d1 = 0, out1 = 0, d2 = 0, out2 = 0;
        int64_t r0 = 0, r1 = 0;
        size_t  sz = 0;
        uint8_t * p1 = E.n >= 2 ? (uint8_t *) ggml_backend_cpu_numa_shard_part(ws, 1, &sz, &r0, &r1) : nullptr;
        if (p1 && sz > 0) {
            std::vector<uint8_t> keep(p1, p1 + sz);
            memset(p1, 0, sz);
            compute(E.be, ctx, ys);
            diff_rows(read_bytes(ys), o_ref, M, r0, r1, &d1, &out1);
            memcpy(p1, keep.data(), sz);
            compute(E.be, ctx, ys);
            diff_rows(read_bytes(ys), o_ref, M, 0, M, &d2, &out2);
            const bool pok = (route == routing::skip_all ? d1 == 0 : d1 > 0) && out1 == 0 && d2 == 0;
            CHECK(pok, "%s: poison node 1 rows [%lld,%lld): %zu changed, %zu outside; after restore %zu differ", label,
                  (long long) r0, (long long) r1, d1, out1, d2);
            ok = ok && pok;
        }
        printf("  %-78s bit-identical=%s  poison(node1 rows [%lld,%lld) zeroed -> %zu changed, %zu outside R_1)%s\n",
               label, d0 == 0 ? "yes" : "NO", (long long) r0, (long long) r1, d1, out1, ok ? "" : "  FAIL");
    }

    ggml_backend_buffer_free(bs);
    ggml_backend_buffer_free(br);
    ggml_backend_buffer_free(ba);
    ggml_free(ctx_s);
    ggml_free(ctx_r);
    ggml_free(ctx);
    return ok;
}

static bool all_sentinel(ggml_tensor * t) {
    const std::vector<uint8_t> v = read_bytes(t);
    return std::all_of(v.begin(), v.end(), [](uint8_t b) { return b == 0xFF; });
}

static void fill_sentinel(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t), 0xFF);
    ggml_backend_tensor_set(t, v.data(), 0, v.size());
}

// 5. MoE FFN on MXFP4 R4: GLU(MUL_MAT_ID(gate), MUL_MAT_ID(up)) fused, then MUL_MAT_ID(down); sharded vs CPU_REPACK
static bool run_moe_ffn(const env & E, bool clamp, int64_t n_embd, int64_t n_ff, int64_t n_exp, int n_used, int64_t n_tok,
                        bool skip_alias = false, routing route = routing::random) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + 16 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_s = ggml_init(ip);
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * gs = ggml_new_tensor_3d(ctx_s, GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
    ggml_tensor * us = ggml_new_tensor_3d(ctx_s, GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
    ggml_tensor * ds = ggml_new_tensor_3d(ctx_s, GGML_TYPE_MXFP4, n_ff, n_embd, n_exp);
    ggml_tensor * gr = ggml_new_tensor_3d(ctx_r, GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
    ggml_tensor * ur = ggml_new_tensor_3d(ctx_r, GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
    ggml_tensor * dr = ggml_new_tensor_3d(ctx_r, GGML_TYPE_MXFP4, n_ff, n_embd, n_exp);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

    struct ffn { ggml_tensor * gate, * up, * glu, * out; };
    auto build = [&](ggml_tensor * g, ggml_tensor * u, ggml_tensor * d) {
        ffn f;
        f.gate = ggml_mul_mat_id(ctx, g, x, ids);
        f.up   = ggml_mul_mat_id(ctx, u, x, ids);
        f.glu  = clamp ? ggml_swiglu_clamp(ctx, f.gate, f.up, 10.0f) : ggml_swiglu_split(ctx, f.gate, f.up);
        ggml_set_output(f.glu);
        f.out  = ggml_mul_mat_id(ctx, d, f.glu, ids);
        return f;
    };
    ffn fs = build(gs, us, ds);
    ffn fr = build(gr, ur, dr);

    ggml_backend_buffer_t bs = ggml_backend_alloc_ctx_tensors_from_buft(ctx_s, E.shard);
    ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, E.repack);
    ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ctx, E.be);

    char label[160];
    snprintf(label, sizeof(label), "MoE FFN %-12s n_embd=%-4lld n_ff=%-4lld E=%-2lld used=%d tok=%-3lld", clamp ? "swiglu_clamp" : "swiglu",
             (long long) n_embd, (long long) n_ff, (long long) n_exp, n_used, (long long) n_tok);

    bool ok = bs && br && ba && gs->extra && us->extra && ds->extra;
    CHECK(ok, "%s: alloc failed or sharded weights not repacked", label);
    if (ok) {
        for (auto pr : { std::make_pair(gs, gr), std::make_pair(us, ur), std::make_pair(ds, dr) }) {
            const std::vector<uint8_t> q = make_weight(GGML_TYPE_MXFP4, pr.first->ne[0], pr.first->ne[1] * n_exp);
            ggml_backend_tensor_set(pr.first, q.data(), 0, q.size());
            ggml_backend_tensor_set(pr.second, q.data(), 0, q.size());
        }
        check_work_split(E, gs, 4);
        check_work_split(E, ds, 4);
        const std::vector<float> xv = random_f32(ggml_nelements(x));
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        const std::vector<int32_t> iv = edge_ids(n_exp, n_used, n_tok, skip_alias ? routing::skip : route);
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));

        auto run = [&](const ffn & f) {
            fill_sentinel(f.gate);
            fill_sentinel(f.up);
            compute(E.be, ctx, f.out);
            return std::make_pair(read_bytes(f.glu), read_bytes(f.out));
        };
        const auto r_ref = run(fr);
        const bool fused_ref = all_sentinel(fr.gate) && all_sentinel(fr.up);
        const auto r_sh  = run(fs);
        const bool fused_sh = all_sentinel(fs.gate) && all_sentinel(fs.up);

        size_t dg, og, dd, od;
        diff_rows(r_sh.first, r_ref.first, n_ff, 0, n_ff, &dg, &og);
        diff_rows(r_sh.second, r_ref.second, n_embd, 0, n_embd, &dd, &od);
        ok = fused_ref && fused_sh && dg == 0 && dd == 0;
        CHECK(ok, "%s: fused ref=%d sharded=%d, glu diffs %zu, down diffs %zu", label, fused_ref, fused_sh, dg, dd);
        for (size_t i = 0; i < iv.size(); ++i) {
            if (iv[i] == -1) {
                const auto first = r_sh.first.begin() + i * n_ff * sizeof(float);
                CHECK(std::all_of(first, first + n_ff * sizeof(float), [](uint8_t b) { return b == 0; }),
                      "%s: skipped GLU slot %zu is not +0", label, i);
            }
        }
        if (skip_alias || route != routing::random) {
            ggml_set_output(fr.gate); // graph must retain the gate; blocks fusion without changing kernels
            const auto unfused = run(fr);
            CHECK(!all_sentinel(fr.gate) && unfused == r_ref, "%s: fused vs unfused mismatch", label);
            ok = ok && unfused == r_ref;
        }
        if (skip_alias) {
            // The graph allocator may reuse a dead activation for GLU after the two (unfused)
            // matmuls. Reproduce that lifetime overlap without relying on allocator heuristics.
            CHECK(ggml_nbytes(fs.glu) == ggml_nbytes(x), "%s: alias size mismatch", label);
            void * saved = fs.glu->data;
            fs.glu->data = x->data;
            const auto aliased = run(fs);
            fs.glu->data = saved;
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
            CHECK(aliased == r_ref, "%s: fused GLU with a recycled activation differs", label);
            ok = ok && aliased == r_ref;
        }

        // poison gate's node-1 part: only GLU rows in R_1 change
        size_t  sz = 0, d1 = 0, o1 = 0;
        int64_t r0 = 0, r1 = 0;
        uint8_t * p1 = E.n >= 2 ? (uint8_t *) ggml_backend_cpu_numa_shard_part(gs, 1, &sz, &r0, &r1) : nullptr;
        if (p1 && sz > 0) {
            std::vector<uint8_t> keep(p1, p1 + sz);
            memset(p1, 0, sz);
            const auto r_p = run(fs);
            diff_rows(r_p.first, r_ref.first, n_ff, r0, r1, &d1, &o1);
            memcpy(p1, keep.data(), sz);
            const auto r_back = run(fs);
            const bool pok = (route == routing::skip_all ? d1 == 0 : d1 > 0) && o1 == 0 && r_back == r_ref;
            CHECK(pok, "%s: poison gate node 1 rows [%lld,%lld): %zu glu values changed, %zu outside; restore ok=%d", label,
                  (long long) r0, (long long) r1, d1, o1, r_back == r_ref);
            ok = ok && pok;
        }
        printf("  %-78s fused=%s glu+down bit-identical=%s  poison(gate node1 [%lld,%lld) -> %zu glu changed, %zu outside)%s\n",
               label, fused_sh ? "yes" : "NO", (dg == 0 && dd == 0) ? "yes" : "NO", (long long) r0, (long long) r1, d1, o1,
               ok ? "" : "  FAIL");
    }

    ggml_backend_buffer_free(bs);
    ggml_backend_buffer_free(br);
    ggml_backend_buffer_free(ba);
    ggml_free(ctx_s);
    ggml_free(ctx_r);
    ggml_free(ctx);
    return ok;
}

static void dump_numa_maps() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/numa_maps", "r");
    if (!f) {
        printf("  /proc/self/numa_maps: not available\n");
        return;
    }
    char line[1024];
    int n_bind = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strstr(line, " bind:")) {
            if (n_bind < 12) {
                printf("  numa_maps: %s", line);
            }
            n_bind++;
        }
    }
    fclose(f);
    printf("  numa_maps: %d mapping(s) with a bind policy\n", n_bind);
    CHECK(n_bind > 0, "no mbind-ed range in /proc/self/numa_maps");
#endif
}

int main(int argc, char ** argv) {
    const bool real = env_int("GGML_NUMA_SHARD_TEST_REAL", 0) != 0;
    if (!real && getenv("GGML_NUMA_FAKE_NODES") == nullptr) {
        set_env("GGML_NUMA_FAKE_NODES", "2");
    }
    ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE);

    env E;
    E.n     = ggml_backend_cpu_numa_shard_n_nodes();
    E.shard = ggml_backend_cpu_numa_shard_buffer_type();
    if (E.n < 1 || E.shard == nullptr) {
        fprintf(stderr, "FAIL: expert sharding not active after ggml_numa_init(REPLICATE)\n");
        return 1;
    }
    E.nth = argc > 1 ? atoi(argv[1]) : env_int("GGML_NUMA_SHARD_TEST_THREADS", E.n);
    E.be  = ggml_backend_cpu_init();
    E.dev = ggml_backend_get_device(E.be);
    E.repack = find_extra_buft(E.dev, "CPU_REPACK");
    ggml_backend_cpu_set_n_threads(E.be, E.nth);
    {
        // does this build repack MXFP4 experts in a sharding-aware layout? (no-AVX builds: plain layout)
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, 256, 256, 2);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, E.shard);
        E.r4 = E.repack != nullptr && b != nullptr && w->extra != nullptr;
        ggml_backend_buffer_free(b);
        ggml_free(c);
    }
    printf("test-numa-shard: %d node(s), %d thread(s), %s, mode %s, CPU_REPACK %s, MXFP4 R4 sharded %s\n", E.n, E.nth,
           ggml_backend_buft_name(E.shard), real ? "real" : "fake", E.repack ? "yes" : "no", E.r4 ? "yes" : "no");

    // the extra buffer list must offer CPU_NUMA_SHARD before CPU_REPACK (else repack would take MXFP4 experts)
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(E.dev);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        int i_shard = -1, i_repack = -1, i = 0;
        for (ggml_backend_buffer_type_t * b = get_extra(E.dev); b && *b; ++b, ++i) {
            if (*b == E.shard) i_shard = i;
            if (*b == E.repack) i_repack = i;
        }
        CHECK(i_shard >= 0 && (i_repack < 0 || i_shard < i_repack), "CPU_NUMA_SHARD at %d, CPU_REPACK at %d", i_shard, i_repack);
    }

    int n_bad = 0, n_run = 0;
    auto tally = [&](bool ok) { n_run++; n_bad += ok ? 0 : 1; };

    // plain types (vec_dot path; Q4_K with >= 8 tokens per expert takes the tiled path) and MXFP4 (SNB R4 repack)
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4 };
    if (argc == 5 && strcmp(argv[2], "--reject-id") == 0) {
        for (ggml_type t : types) {
            if (strcmp(argv[3], ggml_type_name(t)) == 0 && (strcmp(argv[4], "low") == 0 || strcmp(argv[4], "high") == 0)) {
                run_mmid(E, t, 256, 64, 2, 1, 1, false, false,
                         strcmp(argv[4], "low") == 0 ? routing::invalid_low : routing::invalid_high);
                // Reaching this point means no assertion fired (or setup failed).
                ggml_backend_free(E.be);
                return 2;
            }
        }
        fprintf(stderr, "unknown reject-id type or bound\n");
        ggml_backend_free(E.be);
        return 2;
    }
    for (ggml_type t : types) {
        tally(run_mmid(E, t, 256, 256, 8, 2, 1));    // TG
        tally(run_mmid(E, t, 256, 320, 8, 6, 4));    // uneven split (320 rows), DSV4.1 n_used
        tally(run_mmid(E, t, 256, 256, 4, 2, 32));   // PP-ish: ~16 tokens per expert (tiled for K-quants)
    }
    tally(run_mmid(E, GGML_TYPE_MXFP4, 512, 1024, 16, 1, 3));
    if (E.r4) {
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
            tally(run_mmid(E, t, 512, 320, 4, 2, 19, true));  // 38 pairs in one expert, PP GEMM + duplicate ids
        }
    }

    if (E.r4) {
        for (bool clamp : { true, false }) {
            tally(run_moe_ffn(E, clamp, 256, 256, 8, 6, 1));
            tally(run_moe_ffn(E, clamp, 256, 320, 8, 6, 4));
            tally(run_moe_ffn(E, clamp, 512, 256, 16, 8, 33));
            tally(run_moe_ffn(E, clamp, 256, 64, 4, 4, 17, true));
        }
    } else {
        printf("  MoE FFN cases skipped: no sharding-aware MXFP4 repack in this build (needs AVX)\n");
    }

    // Cheap regression for speculative batches in the regular gate, with deliberate repeated
    // ids (32 routed columns in a 16-token batch) and independently packed slot activations.
    for (ggml_type t : types) {
        const int64_t block = ggml_blck_size(t);
        const int64_t K = block == 1 ? 256 : block == 32 ? 9 * block : 3 * block;
        tally(run_mmid(E, t, K, 68, 2, 2, 16, true, true, routing::duplicate, true));
    }

    if (env_int("GGML_NUMA_SHARD_TEST_EDGES", 0)) {
        for (ggml_type t : types) {
            // Each expert exactly once, including the last expert in a large table. M=4 also
            // creates empty leading shards on multi-node runs.
            tally(run_mmid(E, t, 256, 4, 256, 1, 256, false, false, routing::each_once));
            tally(run_mmid(E, t, 256, 4, 256, 8, 1, false, true, routing::skip));
            tally(run_mmid(E, t, 256, 64, 2, 2, 17, true, false));
            tally(run_mmid(E, t, 256, 64, 2, 1, 512, true, false));
            tally(run_mmid(E, t, 256, 68, 4, 4, 16, false, false, routing::each_once, true));
            tally(run_mmid(E, t, 256, 69, 4, 2, 17, false, true, routing::skip)); // plain tail fallback
            tally(run_mmid(E, t, 256, 69, 4, 2, 16, false, true, routing::skip, true));
            tally(run_mmid(E, t, 256, 64, 4, 2, 1, false, true, routing::skip_all));
        }
        if (E.r4) {
            for (bool clamp : { true, false }) {
                tally(run_moe_ffn(E, clamp, 64, 64, 4, 4, 16, false, routing::duplicate));
                tally(run_moe_ffn(E, clamp, 64, 64, 4, 1, 512, false, routing::duplicate));
                tally(run_moe_ffn(E, clamp, 64, 64, 4, 4, 1, false, routing::skip_all));
            }
        }
    }

    if (real) {
        // keep one sharded tensor alive while reading numa_maps
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 256, 1024, 64);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, E.shard);
        ggml_backend_buffer_clear(b, 1);
        dump_numa_maps();
        ggml_backend_buffer_free(b);
        ggml_free(c);
    }

    ggml_backend_free(E.be);
    printf("test-numa-shard: %d/%d cases OK, %s (%d failure(s))\n", n_run - n_bad, n_run, g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
