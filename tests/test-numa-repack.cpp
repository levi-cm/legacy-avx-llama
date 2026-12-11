// NUMA-aware repacked layouts (task 040): SNB repack kernels (MXFP4 R4, Q8_0 R4) + NUMA placement together.
//
// With N fake nodes (GGML_NUMA_FAKE_NODES, default 2) and T threads (argv[1] or GGML_NUMA_REPACK_TEST_THREADS, default
// N; PCAlina rule D29: <= 2):
//   1. registration order: CPU_NUMA_SHARD, CPU_NUMA_REPL_PACKED before every layout buffer type (CPU_REPACK,
//      CPU_SNB_Q8_0), plain CPU_NUMA_REPL after them;
//   2. placement probe, done like llama's weight_buft_supported (first buffer type in the list whose supports_op
//      accepts the op with the weight in a context-less dummy buffer): which buffer type each kind of weight gets;
//   3. dense replicas in the repacked layout (Q8_0 MUL_MAT GEMV/PP, rows not a multiple of 4, GET_ROWS, MUL_MAT on an
//      offset-0 view = tied output, batched 3-D wo_a with a permuted src1 (task 081); MXFP4 MUL_MAT GEMV/GEMM;
//      replicated MXFP4 experts MUL_MAT_ID and fused MoE FFN):
//      every replica = the bytes the layout's own buffer type holds (and != the GGUF bytes), result bit-identical to
//      the layout buffer type's (x1) result, layout reported by ggml_backend_cpu_numa_tensor_layout;
//   4. poison: zeroing replica 1 changes only (and some of) the outputs computed by node-1 threads, restoring gives
//      the bit-identical result again -> the SNB kernel reads each node's own repacked copy.
// GGML_NUMA_REPACK=0: the probe must give the NUMA buffer types the weights in the standard layout (escape hatch).
// Linux real mode (GGML_NUMA_REPACK_TEST_REAL=1, no fake nodes; any build, the SNB layouts are optional there): a
// CPU_NUMA_REPL_PACKED buffer is written through set_tensor and /proc/self/numa_maps must list bind: mappings.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

static std::mt19937 rng(40);

static std::vector<uint8_t> make_weight(ggml_type type, int64_t k, int64_t nrows) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc(-4.0f, 2.0f);
    std::vector<float> f(k * nrows);
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < k / 32; ++b) {
            const float s = std::exp2(sc(rng));
            for (int j = 0; j < 32; ++j) {
                f[r * k + b * 32 + j] = s * u(rng);
            }
        }
    }
    std::vector<uint8_t> out(ggml_row_size(type, k) * nrows);
    ggml_quantize_chunk(type, f.data(), out.data(), 0, nrows, k, nullptr);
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

static std::vector<uint8_t> read_bytes(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size());
    return v;
}

static void compute(ggml_backend_t be, ggml_context * ctx, ggml_tensor * out) {
    GGML_UNUSED(ctx);
    ggml_init_params ip = { ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed");
    ggml_free(gctx);
}

static size_t n_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t n = 0;
    for (size_t i = 0; i + 4 <= a.size() && i + 4 <= b.size(); i += 4) {
        n += memcmp(&a[i], &b[i], 4) != 0;
    }
    return n;
}

struct env {
    ggml_backend_t                          be;
    ggml_backend_dev_t                      dev;
    std::vector<ggml_backend_buffer_type_t> extra; // the extra buffer list llama sees
    ggml_backend_buffer_type_t              packed, repl, shard, repack, snb_q8;
    int                                     n, nth;
    bool                                    numa_repack; // GGML_NUMA_REPACK != 0
};

static int index_of(const env & E, ggml_backend_buffer_type_t b) {
    for (size_t i = 0; i < E.extra.size(); ++i) {
        if (E.extra[i] == b) {
            return (int) i;
        }
    }
    return -1;
}

static ggml_backend_buffer_type_t by_name(const env & E, const char * name) {
    for (auto * b : E.extra) {
        if (strcmp(ggml_backend_buft_name(b), name) == 0) {
            return b;
        }
    }
    return nullptr;
}

// ---- 2. the placement probe, as llama-model-loader.cpp's select_weight_buft / weight_buft_supported -------------------

enum probe_op { P_MUL_MAT, P_GET_ROWS, P_MUL_MAT_ID };

static std::string probe(const env & E, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, probe_op op,
                         const std::vector<ggml_backend_buffer_type_t> * only = nullptr) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ne2 > 1 ? ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2) : ggml_new_tensor_2d(ctx, type, ne0, ne1);
    ggml_tensor * o = nullptr;
    switch (op) {
        case P_MUL_MAT:
            o = ggml_mul_mat(ctx, w, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, 512, w->ne[2], w->ne[3]));
            break;
        case P_GET_ROWS:
            o = ggml_get_rows(ctx, w, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512));
            break;
        case P_MUL_MAT_ID:
            o = ggml_mul_mat_id(ctx, w, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, 6, 512),
                                ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 6, 512));
            break;
    }
    std::vector<ggml_backend_buffer_type_t> list = only ? *only : E.extra;
    if (!only) {
        list.push_back(ggml_backend_cpu_buffer_type());
    }
    std::string got = "none";
    for (auto * b : list) {
        w->buffer = ggml_backend_buft_alloc_buffer(b, 0);
        const bool ok = ggml_backend_dev_supports_op(E.dev, o);
        ggml_backend_buffer_free(w->buffer);
        w->buffer = nullptr;
        if (ok) {
            got = ggml_backend_buft_name(b);
            break;
        }
    }
    ggml_free(ctx);
    return got;
}

static void check_probe(const env & E, const char * what, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, probe_op op,
                        const char * expect) {
    const std::string got = probe(E, type, ne0, ne1, ne2, op);
    const bool ok = got == expect;
    CHECK(ok, "probe %s: got %s, expected %s", what, got.c_str(), expect);
    printf("  probe %-44s -> %-22s %s\n", what, got.c_str(), ok ? "ok" : "FAIL");
}

// ---- 3. + 4. replicated repacked weights ----------------------------------------------------------------------------

// rows of an M-row weight that thread ith of nth computes in the SNB kernels' static split of 4-row groups
static void group_split(int64_t M, int ith, int nth, int64_t * r0, int64_t * r1) {
    const int64_t ng = (M + 3) / 4;
    *r0 = std::min<int64_t>(M, 4 * (ng * ith / nth));
    *r1 = std::min<int64_t>(M, 4 * (ng * (ith + 1) / nth));
}

// owner node of output element i: by row (MUL_MAT / MUL_MAT_ID, ne0 = M) or by output row index (GET_ROWS)
using owner_fn = std::function<int(size_t i)>;

struct dense_case {
    const char * label;
    ggml_type    type;
    int64_t      K, M;
    int64_t      n_exp;     // > 1: MUL_MAT_ID with replicated experts
    int64_t      n_cols;    // MUL_MAT columns / GET_ROWS rows / MUL_MAT_ID tokens
    probe_op     op;
    bool         view;      // MUL_MAT on an offset-0 view of the weight (tied output)
    int64_t      groups = 1; // > 1: batched MUL_MAT like DSV4.1's wo_a (task 081): weight [K, M, groups], src1 the
                             // permuted [K, n_cols, groups] view of a [K, groups, n_cols] activation
};

static bool run_dense(const env & E, const dense_case & c) {
    ggml_backend_buffer_type_t layout_buft = c.type == GGML_TYPE_Q8_0 ? E.snb_q8 : E.repack;
    const std::string layout_name = std::string(c.type == GGML_TYPE_Q4_K ? "q4_K" : c.type == GGML_TYPE_Q6_K ? "q6_K" : ggml_type_name(c.type)) + "_r4_snb";

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_p = ggml_init(ip); // replicated, repacked
    ggml_context * ctx_l = ggml_init(ip); // layout buffer type, x1
    ggml_context * ctx_s = ggml_init(ip); // plain CPU buffer (standard layout + plain kernels), for information
    ggml_context * ctx   = ggml_init(ip);

    const int n_used = 2;
    ggml_tensor * wp = c.n_exp > 1  ? ggml_new_tensor_3d(ctx_p, c.type, c.K, c.M, c.n_exp)
                     : c.groups > 1 ? ggml_new_tensor_3d(ctx_p, c.type, c.K, c.M, c.groups)
                                    : ggml_new_tensor_2d(ctx_p, c.type, c.K, c.M);
    ggml_tensor * wl = ggml_dup_tensor(ctx_l, wp);
    ggml_tensor * ws = ggml_dup_tensor(ctx_s, wp);
    ggml_tensor * x = nullptr, * ids = nullptr;
    ggml_tensor * yp = nullptr, * yl = nullptr, * ys = nullptr;
    switch (c.op) {
        case P_MUL_MAT: {
            x = c.groups > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, c.groups, c.n_cols)
                             : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.n_cols);
            ggml_tensor * xm = c.groups > 1 ? ggml_permute(ctx, x, 0, 2, 1, 3) : x;
            ggml_tensor * a = c.view ? ggml_view_2d(ctx, wp, c.K, c.M, wp->nb[1], 0) : wp;
            yp = ggml_mul_mat(ctx, a, xm);
            yl = ggml_mul_mat(ctx, wl, xm);
            ys = ggml_mul_mat(ctx, ws, xm);
        } break;
        case P_GET_ROWS:
            ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_cols);
            yp  = ggml_get_rows(ctx, wp, ids);
            yl  = ggml_get_rows(ctx, wl, ids);
            ys  = ggml_get_rows(ctx, ws, ids);
            break;
        case P_MUL_MAT_ID:
            x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.K, 1, c.n_cols);
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, c.n_cols);
            yp  = ggml_mul_mat_id(ctx, wp, x, ids);
            yl  = ggml_mul_mat_id(ctx, wl, x, ids);
            ys  = ggml_mul_mat_id(ctx, ws, x, ids);
            break;
    }

    ggml_backend_buffer_t bp = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, E.packed);
    ggml_backend_buffer_t bl = ggml_backend_alloc_ctx_tensors_from_buft(ctx_l, layout_buft);
    ggml_backend_buffer_t bs = ggml_backend_alloc_ctx_tensors_from_buft(ctx_s, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ctx, E.be);

    bool ok = bp && bl && bs && ba;
    CHECK(ok, "%s: alloc failed", c.label);
    size_t d_l = 0, d_s = 0, d_p = 0, d_out = 0, d_back = 0, n_out = 0, n_node1 = 0;
    if (ok) {
        const std::vector<uint8_t> wq = make_weight(c.type, c.K, c.M * c.n_exp * c.groups);
        ggml_backend_tensor_set(wp, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(wl, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(ws, wq.data(), 0, wq.size());
        if (x) {
            const std::vector<float> xv = random_f32(ggml_nelements(x));
            ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        }
        if (ids) {
            std::vector<int32_t> iv(ggml_nelements(ids));
            for (size_t i = 0; i < iv.size(); ++i) {
                iv[i] = c.op == P_GET_ROWS ? (int32_t) ((i * 37 + 5) % c.M) : (int32_t) ((i * 3 + i / n_used) % c.n_exp);
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        }

        // layout + replicas == the layout buffer type's repacked bytes (and not the GGUF bytes)
        const char * lay = ggml_backend_cpu_numa_tensor_layout(wp);
        const bool expect_packed = E.numa_repack;
        const char * want = expect_packed ? layout_name.c_str() : "standard";
        CHECK(lay && strcmp(lay, want) == 0, "%s: layout %s, expected %s", c.label, lay ? lay : "(null)", want);
        const size_t sz = ggml_backend_buft_get_alloc_size(E.packed, wp);
        for (int k = 0; k < E.n; ++k) {
            const uint8_t * p = (const uint8_t *) ggml_backend_cpu_numa_repl_replica_data(wp, k);
            CHECK(p != nullptr, "%s: replica %d missing", c.label, k);
            if (!p) {
                continue;
            }
            if (expect_packed) {
                CHECK(sz == ggml_backend_buft_get_alloc_size(layout_buft, wl) && memcmp(p, wl->data, sz) == 0,
                      "%s: replica %d != the %s bytes", c.label, k, ggml_backend_buft_name(layout_buft));
                CHECK(memcmp(p, wq.data(), wq.size()) != 0, "%s: replica %d still in the GGUF layout", c.label, k);
            } else {
                CHECK(memcmp(p, wq.data(), wq.size()) == 0, "%s: replica %d != GGUF bytes (GGML_NUMA_REPACK=0)", c.label, k);
            }
        }

        compute(E.be, ctx, yl);
        compute(E.be, ctx, ys);
        compute(E.be, ctx, yp);
        const std::vector<uint8_t> r_l = read_bytes(yl);
        const std::vector<uint8_t> r_s = read_bytes(ys);
        const std::vector<uint8_t> r_p = read_bytes(yp);
        n_out = r_p.size() / 4;
        d_l = n_diff(r_p, expect_packed ? r_l : r_s); // vs the same kernel on x1 data
        d_s = n_diff(r_l, r_s);                       // repacked kernel vs plain kernel (info: != 0 shows the paths differ)
        CHECK(d_l == 0, "%s: %zu of %zu values differ from the %s result", c.label, d_l, n_out,
              expect_packed ? "x1 repacked" : "plain");
        ok = ok && d_l == 0;

        // poison replica 1: only outputs computed by node-1 threads may change
        owner_fn node_of;
        if (c.op == P_GET_ROWS) {
            // Q8_0 R4 GET_ROWS: output row j is written by thread j % nth (plain get_rows: contiguous ranges, any)
            node_of = [&](size_t i) { return expect_packed ? (int) ((int64_t) (i / (size_t) c.K) % E.nth) % E.n : -1; };
        } else if (c.groups > 1) {
            // batched Q8_0 R4 (task 081): output [M, n_cols, groups]. n <= 16: the threads split the (slice, 4-row
            // group) pairs of all slices; PP: each slice's row groups (the 2-D split)
            node_of = [&](size_t i) {
                if (!expect_packed) {
                    return -1;
                }
                const int64_t row = (int64_t) (i % (size_t) c.M);
                const int64_t sl  = (int64_t) (i / (size_t) (c.M * c.n_cols));
                const int64_t ng  = (c.M + 3) / 4;
                const int64_t ns  = c.n_cols <= 16 ? c.groups : 1;
                const int64_t gi  = (c.n_cols <= 16 ? sl * ng : 0) + row / 4;
                for (int t = 0; t < E.nth; ++t) {
                    if (gi >= ns * ng * t / E.nth && gi < ns * ng * (t + 1) / E.nth) {
                        return t % E.n;
                    }
                }
                return -1;
            };
        } else {
            node_of = [&](size_t i) {
                const int64_t row = (int64_t) (i % (size_t) c.M);
                for (int t = 0; t < E.nth; ++t) {
                    int64_t r0, r1;
                    group_split(c.M, t, E.nth, &r0, &r1);
                    if (!expect_packed) {
                        return -1; // plain kernels: any split
                    }
                    if (row >= r0 && row < r1) {
                        return t % E.n;
                    }
                }
                return -1;
            };
        }
        if (E.n >= 2 && E.nth >= 2) {
            uint8_t * p1 = (uint8_t *) ggml_backend_cpu_numa_repl_replica_data(wp, 1);
            std::vector<uint8_t> keep(p1, p1 + sz);
            memset(p1, 0, sz);
            compute(E.be, ctx, yp);
            const std::vector<uint8_t> r_x = read_bytes(yp);
            for (size_t i = 0; i < n_out; ++i) {
                n_node1 += node_of(i) == 1;
                if (memcmp(&r_x[4 * i], &r_p[4 * i], 4) != 0) {
                    d_p++;
                    const int nd = node_of(i);
                    d_out += (nd != 1 && nd != -1);
                }
            }
            memcpy(p1, keep.data(), sz);
            compute(E.be, ctx, yp);
            d_back = n_diff(read_bytes(yp), r_p);
            const bool pok = d_p > 0 && d_p < n_out && d_out == 0 && d_back == 0;
            CHECK(pok, "%s: poison replica 1 -> %zu of %zu changed (%zu outside node 1's outputs), after restore %zu differ",
                  c.label, d_p, n_out, d_out, d_back);
            ok = ok && pok;
        }
        printf("  %-44s layout=%-13s bit-identical(vs x1)=%s  repacked-vs-plain-kernel diffs=%zu  poison(replica1 -> %zu/%zu changed, node-1 outputs %zu, outside %zu)%s\n",
               c.label, lay ? lay : "-", d_l == 0 ? "yes" : "NO", d_s, d_p, n_out, n_node1, d_out, ok ? "" : "  FAIL");
    }

    ggml_backend_buffer_free(bp);
    ggml_backend_buffer_free(bl);
    ggml_backend_buffer_free(bs);
    ggml_backend_buffer_free(ba);
    ggml_free(ctx_p);
    ggml_free(ctx_l);
    ggml_free(ctx_s);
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

// MoE FFN with replicated MXFP4 R4 experts (GGML_NUMA_REPL_EXPERTS=1 path): fused gate+up+SWIGLU (#17) + down, replicated
// vs CPU_REPACK x1, byte-identical, fusion taken
static bool run_moe_ffn(const env & E, int64_t n_embd, int64_t n_ff, int64_t n_exp, int n_used, int64_t n_tok) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + 16 * ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_p = ggml_init(ip);
    ggml_context * ctx_r = ggml_init(ip);
    ggml_context * ctx   = ggml_init(ip);

    ggml_tensor * w[2][3];
    ggml_context * cs[2] = { ctx_p, ctx_r };
    for (int s = 0; s < 2; ++s) {
        w[s][0] = ggml_new_tensor_3d(cs[s], GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
        w[s][1] = ggml_new_tensor_3d(cs[s], GGML_TYPE_MXFP4, n_embd, n_ff, n_exp);
        w[s][2] = ggml_new_tensor_3d(cs[s], GGML_TYPE_MXFP4, n_ff, n_embd, n_exp);
    }
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * gate[2], * up[2], * glu[2], * out[2];
    for (int s = 0; s < 2; ++s) {
        gate[s] = ggml_mul_mat_id(ctx, w[s][0], x, ids);
        up[s]   = ggml_mul_mat_id(ctx, w[s][1], x, ids);
        glu[s]  = ggml_swiglu_split(ctx, gate[s], up[s]);
        ggml_set_output(glu[s]);
        out[s]  = ggml_mul_mat_id(ctx, w[s][2], glu[s], ids);
    }
    ggml_backend_buffer_t bp = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, E.packed);
    ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(ctx_r, E.repack);
    ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ctx, E.be);
    bool ok = bp && br && ba;
    CHECK(ok, "MoE FFN: alloc failed");
    if (ok) {
        for (int j = 0; j < 3; ++j) {
            const std::vector<uint8_t> q = make_weight(GGML_TYPE_MXFP4, w[0][j]->ne[0], w[0][j]->ne[1] * n_exp);
            ggml_backend_tensor_set(w[0][j], q.data(), 0, q.size());
            ggml_backend_tensor_set(w[1][j], q.data(), 0, q.size());
        }
        const std::vector<float> xv = random_f32(ggml_nelements(x));
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        std::vector<int32_t> iv(n_used * n_tok);
        for (size_t i = 0; i < iv.size(); ++i) {
            iv[i] = (int32_t) ((i * 5 + i / n_used) % n_exp);
        }
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        std::vector<uint8_t> rg[2], ro[2];
        bool fused[2];
        for (int s = 1; s >= 0; --s) {
            fill_sentinel(gate[s]);
            fill_sentinel(up[s]);
            compute(E.be, ctx, out[s]);
            fused[s] = all_sentinel(gate[s]) && all_sentinel(up[s]);
            rg[s] = read_bytes(glu[s]);
            ro[s] = read_bytes(out[s]);
        }
        const size_t dg = n_diff(rg[0], rg[1]), dd = n_diff(ro[0], ro[1]);
        const char * lay = ggml_backend_cpu_numa_tensor_layout(w[0][0]);
        ok = fused[0] == fused[1] && (fused[0] || !E.numa_repack) && dg == 0 && dd == 0;
        CHECK(ok, "MoE FFN replicated: fused %d/%d, glu diffs %zu, down diffs %zu", fused[0], fused[1], dg, dd);
        printf("  %-44s layout=%-13s fused=%s glu+down bit-identical(vs CPU_REPACK x1)=%s%s\n", "MoE FFN MXFP4 experts replicated",
               lay ? lay : "-", fused[0] ? "yes" : "no", (dg == 0 && dd == 0) ? "yes" : "NO", ok ? "" : "  FAIL");
    }
    ggml_backend_buffer_free(bp);
    ggml_backend_buffer_free(br);
    ggml_backend_buffer_free(ba);
    ggml_free(ctx_p);
    ggml_free(ctx_r);
    ggml_free(ctx);
    return ok;
}

static int real_mode_check() {
    ggml_backend_buffer_type_t packed = ggml_backend_cpu_numa_repl_packed_buffer_type();
    if (packed == nullptr) {
        fprintf(stderr, "FAIL: CPU_NUMA_REPL_PACKED not registered\n");
        return 1;
    }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 1024, 1024);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, packed);
    const std::vector<uint8_t> q = make_weight(GGML_TYPE_Q8_0, 1024, 1024);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    const char * lay = ggml_backend_cpu_numa_tensor_layout(w);
    printf("test-numa-repack (real mode): %d node(s), Q8_0 1024x1024 in %s, layout %s\n", ggml_backend_cpu_numa_repl_n_replicas(),
           ggml_backend_buft_name(packed), lay ? lay : "(null)");
    int n_bind = 0;
#if defined(__linux__)
    FILE * f = fopen("/proc/self/numa_maps", "r");
    char line[1024];
    while (f && fgets(line, sizeof(line), f)) {
        if (strstr(line, " bind:")) {
            if (n_bind < 8) {
                printf("  numa_maps: %s", line);
            }
            n_bind++;
        }
    }
    if (f) {
        fclose(f);
    }
    printf("  numa_maps: %d mapping(s) with a bind policy\n", n_bind);
#endif
    CHECK(n_bind > 0, "no mbind-ed mapping in /proc/self/numa_maps");
    ggml_backend_buffer_free(b);
    ggml_free(c);
    printf("test-numa-repack: %s (%d failure(s))\n", g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}

static std::vector<std::atomic<int>> head_row_thread;
static void record_head_row(int ith, int64_t row) {
    int unset = -1;
    if (!head_row_thread[row].compare_exchange_strong(unset, ith)) {
        head_row_thread[row] = -2;
    }
}

static void test_output_head(const env & E, ggml_type type) {
    const auto packed = ggml_backend_cpu_numa_rows_packed_buffer_type();
    const auto ordinary = type == GGML_TYPE_Q8_0 ? E.snb_q8 : E.repack;
    const int64_t k = 1024;
    const int64_t rows = type == GGML_TYPE_Q8_0 ? 2051 : 2052;
    const std::string name = ggml_type_name(type);
    const std::vector<ggml_backend_buffer_type_t> only = {packed};
    CHECK(probe(E, type, k, rows, 1, P_MUL_MAT, &only) == "CPU_NUMA_ROWS_PACKED",
          "%s output head probe", name.c_str());
    CHECK(probe(E, type, k, rows, 1, P_GET_ROWS, &only) == "none",
          "%s packed head must not take over embedding lookup", name.c_str());

    auto * ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    auto * wr = ggml_new_tensor_2d(ctx, type, k, rows);
    auto * wi = ggml_dup_tensor(ctx, wr);
    ggml_set_name(wr, "output.weight");
    ggml_set_name(wi, "output.weight");
    auto * br = ggml_backend_buft_alloc_buffer(packed, ggml_backend_buft_get_alloc_size(packed, wr));
    auto * bi = ggml_backend_buft_alloc_buffer(ordinary, ggml_backend_buft_get_alloc_size(ordinary, wi));
    CHECK(br && bi, "%s output head buffers", name.c_str());
    if (br && bi) {
        ggml_backend_tensor_alloc(br, wr, ggml_backend_buffer_get_base(br));
        ggml_backend_tensor_alloc(bi, wi, ggml_backend_buffer_get_base(bi));
        const auto weights = make_weight(type, k, rows);
        ggml_backend_tensor_set(wr, weights.data(), 0, weights.size());
        ggml_backend_tensor_set(wi, weights.data(), 0, weights.size());
        size_t bytes = 0;
        for (int node = 0; node < E.n; ++node) {
            bytes += ggml_backend_cpu_numa_rows_alloc_size(wr, node);
        }
        const size_t ordinary_bytes = ggml_backend_buft_get_alloc_size(ordinary, wi);
        CHECK(memcmp(wr->data, wi->data, ordinary_bytes) == 0, "%s packed head bytes", name.c_str());
        CHECK(bytes >= ordinary_bytes && bytes - ordinary_bytes < 4096,
              "%s head bytes include only tail-page alignment", name.c_str());

        for (const int cols : {1, 16, 19}) {
            auto * actx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
            auto * x = ggml_new_tensor_2d(actx, GGML_TYPE_F32, k, cols);
            auto * yr = ggml_mul_mat(actx, wr, x);
            auto * yi = ggml_mul_mat(actx, wi, x);
            auto * ab = ggml_backend_alloc_ctx_tensors(actx, E.be);
            const auto activation = random_f32(k * cols);
            ggml_backend_tensor_set(x, activation.data(), 0, activation.size() * sizeof(float));

            head_row_thread = std::vector<std::atomic<int>>(rows);
            for (auto & thread : head_row_thread) {
                thread = -1;
            }
            ggml_backend_cpu_numa_rows_set_trace(record_head_row);
            compute(E.be, actx, yr);
            ggml_backend_cpu_numa_rows_set_trace(nullptr);
            compute(E.be, actx, yi);
            const bool identical = read_bytes(yr) == read_bytes(yi);
            CHECK(identical, "%s head n=%d logits", name.c_str(), cols);
            bool owned = true;
            for (int node = 0; node < E.n; ++node) {
                int64_t r0, r1;
                ggml_backend_cpu_numa_rows_part(wr, node, &r0, &r1);
                for (int64_t r = r0; r < r1; ++r) {
                    const int ith = head_row_thread[r];
                    owned &= ith >= 0 && ith % std::min(E.n, E.nth) == node % std::min(E.n, E.nth);
                }
            }
            CHECK(owned, "%s head n=%d ownership", name.c_str(), cols);
            printf("output.weight %s n=%d: %s (%d nodes, %d threads)\n", name.c_str(), cols,
                   owned && identical ? "byte-identical and owner rows" : "FAIL", E.n, E.nth);
            ggml_backend_buffer_free(ab);
            ggml_free(actx);
        }
    }
    ggml_backend_buffer_free(br);
    ggml_backend_buffer_free(bi);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (env_int("GGML_NUMA_REPACK_TEST_REAL", 0) != 0) {
        ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE);
        return real_mode_check();
    }
    if (getenv("GGML_NUMA_FAKE_NODES") == nullptr) {
        set_env("GGML_NUMA_FAKE_NODES", "2");
    }
    // a small replication cap, so the probe test has one dense weight that stays x1 (like the DSV4.1 Engram table)
    set_env("GGML_NUMA_REPL_MAX_MIB", "4");
    ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE);

    env E;
    E.be  = ggml_backend_cpu_init();
    E.dev = ggml_backend_get_device(E.be);
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(E.dev);
        auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        for (ggml_backend_buffer_type_t * b = get_extra ? get_extra(E.dev) : nullptr; b && *b; ++b) {
            E.extra.push_back(*b);
        }
    }
    E.n           = ggml_backend_cpu_numa_repl_n_replicas();
    E.nth         = argc > 1 ? atoi(argv[1]) : env_int("GGML_NUMA_REPACK_TEST_THREADS", E.n);
    E.packed      = ggml_backend_cpu_numa_repl_packed_buffer_type();
    E.repl        = ggml_backend_cpu_numa_repl_buffer_type();
    E.shard       = ggml_backend_cpu_numa_shard_buffer_type();
    E.repack      = by_name(E, "CPU_REPACK");
    E.snb_q8      = by_name(E, "CPU_SNB_Q8_0");
    E.numa_repack = env_int("GGML_NUMA_REPACK", 1) != 0;
    ggml_backend_cpu_set_n_threads(E.be, E.nth);

    std::string order;
    for (auto * b : E.extra) {
        order += std::string(order.empty() ? "" : ", ") + ggml_backend_buft_name(b);
    }
    printf("test-numa-repack: %d node(s), %d thread(s), GGML_NUMA_REPACK=%d, extra buffer types: %s\n", E.n, E.nth,
           E.numa_repack ? 1 : 0, order.c_str());
    if (!ggml_cpu_has_avx() || ggml_cpu_has_avx2()) {
        // the SNB layouts (MXFP4 R4, Q8_0 R4) exist only in AVX1 builds; the real-mode check above runs anywhere
        printf("test-numa-repack: SKIP (not an AVX1/Sandy Bridge build: no SNB repack layouts)\n");
        ggml_backend_free(E.be);
        return 0;
    }
    if (E.n < 2 || !E.packed || !E.repl || !E.shard || !E.repack || !E.snb_q8) {
        fprintf(stderr, "FAIL: needs >= 2 (fake) nodes, the NUMA buffer types, CPU_REPACK and CPU_SNB_Q8_0 (SNB build)\n");
        return 1;
    }

    if (E.numa_repack && ggml_backend_cpu_numa_rows_packed_buffer_type()) {
        test_output_head(E, GGML_TYPE_Q8_0);
        test_output_head(E, GGML_TYPE_Q6_K);
    }

    // 1. order
    const int i_shard = index_of(E, E.shard), i_packed = index_of(E, E.packed), i_repl = index_of(E, E.repl);
    const int i_repack = index_of(E, E.repack), i_snb = index_of(E, E.snb_q8);
    CHECK(i_shard < i_repack && i_packed < i_repack && i_packed < i_snb && i_repl > i_repack && i_repl > i_snb,
          "order: shard %d packed %d repack %d snb_q8 %d repl %d", i_shard, i_packed, i_repack, i_snb, i_repl);

    // 2. placement probe
    const bool R = E.numa_repack;
    check_probe(E, "Q8_0 dense MUL_MAT 1024x512", GGML_TYPE_Q8_0, 1024, 512, 1, P_MUL_MAT, "CPU_NUMA_REPL_PACKED");
    check_probe(E, "Q8_0 token_embd GET_ROWS 256x1000", GGML_TYPE_Q8_0, 256, 1000, 1, P_GET_ROWS, "CPU_NUMA_REPL_PACKED");
    check_probe(E, "Q8_0 MUL_MAT 4096x1024 (> 4 MiB cap)", GGML_TYPE_Q8_0, 4096, 1024, 1, P_MUL_MAT, "CPU_SNB_Q8_0");
    check_probe(E, "MXFP4 dense MUL_MAT 1024x512", GGML_TYPE_MXFP4, 1024, 512, 1, P_MUL_MAT, "CPU_NUMA_REPL_PACKED");
    check_probe(E, "MXFP4 GET_ROWS 256x1000", GGML_TYPE_MXFP4, 256, 1000, 1, P_GET_ROWS,
                R ? "CPU_NUMA_REPL" : "CPU_NUMA_REPL_PACKED");
    check_probe(E, "MXFP4 MUL_MAT 1024x510 (rows % 4 != 0)", GGML_TYPE_MXFP4, 1024, 510, 1, P_MUL_MAT,
                R ? "CPU_NUMA_REPL" : "CPU_NUMA_REPL_PACKED");
    check_probe(E, "MXFP4 experts MUL_MAT_ID 256x512x8", GGML_TYPE_MXFP4, 256, 512, 8, P_MUL_MAT_ID, "CPU_NUMA_SHARD");
    check_probe(E, "Q8_0 experts MUL_MAT_ID 256x512x8", GGML_TYPE_Q8_0, 256, 512, 8, P_MUL_MAT_ID, "CPU_NUMA_SHARD");
    // task 081: DSV4.1's batched wo_a [k, o_lora_rank, o_groups] takes the Q8_0 R4 layout (replicated); with rows % 4 != 0
    // a batched weight would need per-slice padding, so it keeps the standard layout
    check_probe(E, "Q8_0 wo_a 3-D MUL_MAT 512x256x8", GGML_TYPE_Q8_0, 512, 256, 8, P_MUL_MAT, "CPU_NUMA_REPL_PACKED");
    check_probe(E, "Q8_0 3-D MUL_MAT 512x254x2 (rows % 4 != 0)", GGML_TYPE_Q8_0, 512, 254, 2, P_MUL_MAT,
                R ? "CPU_NUMA_REPL" : "CPU_NUMA_REPL_PACKED");
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS }) {
        const std::string name = ggml_type_name(t);
        check_probe(E, (name + " dense MUL_MAT").c_str(), t, 1024, 512, 1, P_MUL_MAT, "CPU_NUMA_REPL_PACKED");
        check_probe(E, (name + " experts MUL_MAT_ID").c_str(), t, 256, 512, 8, P_MUL_MAT_ID, "CPU_NUMA_SHARD");
        check_probe(E, (name + " GET_ROWS").c_str(), t, 256, 512, 1, P_GET_ROWS,
                    R ? "CPU_NUMA_REPL" : "CPU_NUMA_REPL_PACKED");
        check_probe(E, (name + " MUL_MAT (rows % 4 != 0)").c_str(), t, 256, 510, 1, P_MUL_MAT,
                    R ? "CPU_NUMA_REPL" : "CPU_NUMA_REPL_PACKED");
    }

    // 3. + 4.
    const dense_case cases[] = {
        { "Q8_0  MUL_MAT 256x256 n=1 (GEMV)",        GGML_TYPE_Q8_0,  256, 256, 1, 1,    P_MUL_MAT,    false },
        { "Q8_0  MUL_MAT 512x320 n=4 (GEMV)",        GGML_TYPE_Q8_0,  512, 320, 1, 4,    P_MUL_MAT,    false },
        { "Q8_0  MUL_MAT 256x250 n=3 (rows % 4 = 2)", GGML_TYPE_Q8_0, 256, 250, 1, 3,    P_MUL_MAT,    false },
        { "Q8_0  MUL_MAT 256x256 n=16 (PP)",         GGML_TYPE_Q8_0,  256, 256, 1, 16,   P_MUL_MAT,    false },
        { "Q8_0  MUL_MAT 512x318 n=19 (GEMM)",       GGML_TYPE_Q8_0,  512, 318, 1, 19,   P_MUL_MAT,    false },
        { "Q8_0  MUL_MAT view (tied output) n=1",    GGML_TYPE_Q8_0,  256, 256, 1, 1,    P_MUL_MAT,    true  },
        { "Q8_0  GET_ROWS 256x256 1024 rows",        GGML_TYPE_Q8_0,  256, 256, 1, 1024, P_GET_ROWS,   false },
        { "Q8_0  wo_a 3-D 256x64x4 n=1 (GEMV)",      GGML_TYPE_Q8_0,  256, 64,  1, 1,    P_MUL_MAT,    false, 4 },
        { "Q8_0  wo_a 3-D 256x64x4 n=9 (per-col)",   GGML_TYPE_Q8_0,  256, 64,  1, 9,    P_MUL_MAT,    false, 4 },
        { "Q8_0  wo_a 3-D 256x64x4 n=19 (GEMM)",     GGML_TYPE_Q8_0,  256, 64,  1, 19,   P_MUL_MAT,    false, 4 },
        { "MXFP4 MUL_MAT 256x256 n=1 (GEMV)",        GGML_TYPE_MXFP4, 256, 256, 1, 1,    P_MUL_MAT,    false },
        { "MXFP4 MUL_MAT 512x320 n=13 (GEMM)",       GGML_TYPE_MXFP4, 512, 320, 1, 13,   P_MUL_MAT,    false },
        { "MXFP4 MUL_MAT_ID 256x256x8 replicated",   GGML_TYPE_MXFP4, 256, 256, 8, 4,    P_MUL_MAT_ID, false },
        { "Q4_K MUL_MAT 256x256 n=1", GGML_TYPE_Q4_K, 256, 256, 1, 1, P_MUL_MAT, false },
        { "Q4_K MUL_MAT 512x320 n=16", GGML_TYPE_Q4_K, 512, 320, 1, 16, P_MUL_MAT, false },
        { "Q4_K MUL_MAT 512x320 n=19 (PP)", GGML_TYPE_Q4_K, 512, 320, 1, 19, P_MUL_MAT, false },
        { "Q4_K MUL_MAT view offset 0", GGML_TYPE_Q4_K, 256, 256, 1, 1, P_MUL_MAT, true },
        { "Q4_K MUL_MAT_ID replicated", GGML_TYPE_Q4_K, 256, 256, 8, 4, P_MUL_MAT_ID, false },
        { "Q6_K MUL_MAT 256x256 n=1", GGML_TYPE_Q6_K, 256, 256, 1, 1, P_MUL_MAT, false },
        { "Q6_K MUL_MAT 512x320 n=16", GGML_TYPE_Q6_K, 512, 320, 1, 16, P_MUL_MAT, false },
        { "Q6_K MUL_MAT 512x320 n=19 (PP)", GGML_TYPE_Q6_K, 512, 320, 1, 19, P_MUL_MAT, false },
        { "Q6_K MUL_MAT view offset 0", GGML_TYPE_Q6_K, 256, 256, 1, 1, P_MUL_MAT, true },
        { "Q6_K MUL_MAT_ID replicated", GGML_TYPE_Q6_K, 256, 256, 8, 4, P_MUL_MAT_ID, false },
        { "Q4_0 MUL_MAT 256x256 n=1", GGML_TYPE_Q4_0, 256, 256, 1, 1, P_MUL_MAT, false },
        { "Q4_0 MUL_MAT 512x320 n=16", GGML_TYPE_Q4_0, 512, 320, 1, 16, P_MUL_MAT, false },
        { "Q4_0 MUL_MAT 512x320 n=19 (PP)", GGML_TYPE_Q4_0, 512, 320, 1, 19, P_MUL_MAT, false },
        { "Q4_0 MUL_MAT view offset 0", GGML_TYPE_Q4_0, 256, 256, 1, 1, P_MUL_MAT, true },
        { "Q4_0 MUL_MAT_ID replicated", GGML_TYPE_Q4_0, 256, 256, 8, 4, P_MUL_MAT_ID, false },
        { "IQ4_NL MUL_MAT 256x256 n=1", GGML_TYPE_IQ4_NL, 256, 256, 1, 1, P_MUL_MAT, false },
        { "IQ4_NL MUL_MAT 512x320 n=16", GGML_TYPE_IQ4_NL, 512, 320, 1, 16, P_MUL_MAT, false },
        { "IQ4_NL MUL_MAT 512x320 n=19 (PP)", GGML_TYPE_IQ4_NL, 512, 320, 1, 19, P_MUL_MAT, false },
        { "IQ4_NL MUL_MAT view offset 0", GGML_TYPE_IQ4_NL, 256, 256, 1, 1, P_MUL_MAT, true },
        { "IQ4_NL MUL_MAT_ID replicated", GGML_TYPE_IQ4_NL, 256, 256, 8, 4, P_MUL_MAT_ID, false },
        { "IQ4_XS MUL_MAT 256x256 n=1", GGML_TYPE_IQ4_XS, 256, 256, 1, 1, P_MUL_MAT, false },
        { "IQ4_XS MUL_MAT 512x320 n=16", GGML_TYPE_IQ4_XS, 512, 320, 1, 16, P_MUL_MAT, false },
        { "IQ4_XS MUL_MAT 512x320 n=19 (PP)", GGML_TYPE_IQ4_XS, 512, 320, 1, 19, P_MUL_MAT, false },
        { "IQ4_XS MUL_MAT view offset 0", GGML_TYPE_IQ4_XS, 256, 256, 1, 1, P_MUL_MAT, true },
        { "IQ4_XS MUL_MAT_ID replicated", GGML_TYPE_IQ4_XS, 256, 256, 8, 4, P_MUL_MAT_ID, false },
    };
    int n_bad = 0, n_run = 0;
    for (const auto & c : cases) {
        n_run++;
        n_bad += run_dense(E, c) ? 0 : 1;
    }
    if (E.numa_repack) {
        n_run++;
        n_bad += run_moe_ffn(E, 256, 256, 8, 6, 3) ? 0 : 1;
    }

    ggml_backend_free(E.be);
    printf("test-numa-repack: %d/%d cases OK, %s (%d failure(s))\n", n_run - n_bad, n_run, g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
