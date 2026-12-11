// NUMA placement of the KV cache and single-copy tables (task 055, docs/research/kv-placement.md).
//
// CPU_NUMA_KV (KV cache replicas, written by the graph):
//   1. SET_ROWS into a replicated cache (f32 / f16 / bf16 / q8_0) writes every replica: all replicas are
//      byte-identical to the same graph run on a plain-buffer cache;
//   2. other ops writing into a cache view (CPY, SCALE in place) are mirrored to every replica; host writes
//      (set / memset / clear / tensor copy between caches) reach every replica;
//   3. FLASH_ATTN_EXT (q8_0 heads-as-columns decode, f16 split-KV decode, f16 per-head, f32 tiled prefill,
//      SNB prefill with V a view of K, kv_rows sparse decode) and LIGHTNING_INDEXER read the cache: results are
//      bit-identical to the plain cache; poison proof: zeroing replica k (k = 0, 1) changes the result (the
//      threads of node k read their own copy), restoring it gives bit-identical results again; for the paths
//      that split output rows (not the KV range) the outputs changed by replica 0 and by replica 1 are disjoint,
//      i.e. each output was computed from exactly one node's copy.
// CPU_NUMA_ROWS (large GET_ROWS tables row-sharded by node, the Engram table):
//   4. GET_ROWS (f32 / f16 / bf16 / q8_0 / mxfp8) bit-identical to the plain table; every fetched row was read
//      by a thread of the node that holds it (trace hook) and every index was fetched exactly once; node ranges
//      are page-aligned and cover the table.
// Linux real mode (GGML_NUMA_KV_TEST_REAL=1, no fake nodes): lists the /proc/self/numa_maps lines with a bind
// policy for a KV replica buffer and a row-sharded table.
//
// Env: GGML_NUMA_FAKE_NODES (default 2 unless real), GGML_NUMA_KV_TEST_THREADS (default = nodes, D29: <= 2 on
// PCAlina).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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

static int g_nodes   = 0;
static int g_threads = 0;

static void compute(ggml_backend_t be, ggml_tensor * out) {
    ggml_init_params ip = { ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    CHECK(st == GGML_STATUS_SUCCESS, "graph compute failed");
    ggml_free(ctx);
}

static std::vector<uint8_t> read(ggml_tensor * t) {
    std::vector<uint8_t> v(ggml_nbytes(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size());
    return v;
}

// float elements that differ bitwise -> mask
static std::vector<bool> diff_mask(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    std::vector<bool> m(a.size() / 4);
    for (size_t i = 0; i < m.size(); ++i) {
        m[i] = memcmp(&a[4 * i], &b[4 * i], 4) != 0;
    }
    return m;
}

static size_t count(const std::vector<bool> & m) {
    size_t n = 0;
    for (bool b : m) {
        n += b;
    }
    return n;
}

static std::vector<float> randn(size_t n, std::mt19937 & rng, float sd = 1.0f) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = nd(rng);
    }
    return v;
}

static void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_nelements(t) == (int64_t) v.size());
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

// every replica of t (a tensor or view in a replica buffer) byte-equal to `want`
static bool replicas_equal(const ggml_tensor * t, const std::vector<uint8_t> & want) {
    bool ok = true;
    for (int k = 0; k < g_nodes; ++k) {
        const void * p = ggml_backend_cpu_numa_repl_replica_data(t, k);
        if (p == nullptr || memcmp(p, want.data(), want.size()) != 0) {
            ok = false;
        }
    }
    return ok;
}

// --- 1 + 2: writes into a replicated cache ---------------------------------------------------------

static void test_writes(ggml_backend_t be, ggml_backend_buffer_type_t kv_buft, ggml_type type, std::mt19937 & rng) {
    const int64_t D = 128, N_KV = 64, N_TOK = 5;

    ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_kv  = ggml_init(ip);
    ggml_context * ctx_ref = ggml_init(ip);
    ggml_context * ctx_a   = ggml_init(ip);

    ggml_tensor * kv     = ggml_new_tensor_2d(ctx_kv,  type, D, N_KV);
    ggml_tensor * kv2    = ggml_new_tensor_2d(ctx_kv,  type, D, N_KV);
    ggml_tensor * kv_ref = ggml_new_tensor_2d(ctx_ref, type, D, N_KV);

    ggml_tensor * cur  = ggml_new_tensor_2d(ctx_a, GGML_TYPE_F32, D, N_TOK);
    ggml_tensor * idx  = ggml_new_tensor_1d(ctx_a, GGML_TYPE_I64, N_TOK);
    ggml_tensor * w    = ggml_set_rows(ctx_a, kv,     cur, idx);
    ggml_tensor * wref = ggml_set_rows(ctx_a, kv_ref, cur, idx);

    ggml_backend_buffer_t b_kv  = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv,  kv_buft);
    ggml_backend_buffer_t b_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ref, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t b_a   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_a,   ggml_backend_cpu_buffer_type());
    CHECK(b_kv && b_ref && b_a, "alloc failed");

    char label[96];
    snprintf(label, sizeof(label), "KV %-5s", ggml_type_name(type));

    ggml_backend_buffer_clear(b_kv, 0);
    ggml_backend_buffer_clear(b_ref, 0);

    // a few decode steps: rows written at scattered cells
    bool ok_set_rows = true;
    for (int step = 0; step < 4; ++step) {
        set_f32(cur, randn(D * N_TOK, rng));
        std::vector<int64_t> iv(N_TOK);
        for (int64_t i = 0; i < N_TOK; ++i) {
            iv[i] = (step * 13 + i * 7) % N_KV;
        }
        ggml_backend_tensor_set(idx, iv.data(), 0, ggml_nbytes(idx));
        compute(be, wref);
        compute(be, w);
        ok_set_rows = ok_set_rows && replicas_equal(kv, read(kv_ref));
    }
    CHECK(ok_set_rows, "%s: SET_ROWS replicas differ from the plain-buffer cache", label);

    // CPY of a computed row block into a cache view (K-shift style write): mirrored
    bool ok_cpy = true;
    {
        ggml_context * ctx_c = ggml_init(ip);
        ggml_tensor * src   = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, D, 3);
        ggml_tensor * dview = ggml_view_2d(ctx_c, kv,     D, 3, kv->nb[1],     10 * kv->nb[1]);
        ggml_tensor * rview = ggml_view_2d(ctx_c, kv_ref, D, 3, kv_ref->nb[1], 10 * kv_ref->nb[1]);
        ggml_tensor * c1 = ggml_cpy(ctx_c, src, dview);
        ggml_tensor * c2 = ggml_cpy(ctx_c, src, rview);
        ggml_backend_buffer_t b_c = ggml_backend_alloc_ctx_tensors_from_buft(ctx_c, ggml_backend_cpu_buffer_type());
        set_f32(src, randn(D * 3, rng));
        compute(be, c2);
        compute(be, c1);
        ok_cpy = replicas_equal(kv, read(kv_ref));
        ggml_backend_buffer_free(b_c);
        ggml_free(ctx_c);
    }
    CHECK(ok_cpy, "%s: CPY into a cache view not mirrored to every replica", label);

    // SCALE in place on an f32 cache view: mirrored
    bool ok_inplace = true;
    if (type == GGML_TYPE_F32) {
        ggml_context * ctx_c = ggml_init(ip);
        ggml_tensor * dview = ggml_view_2d(ctx_c, kv,     D, 7, kv->nb[1],     20 * kv->nb[1]);
        ggml_tensor * rview = ggml_view_2d(ctx_c, kv_ref, D, 7, kv_ref->nb[1], 20 * kv_ref->nb[1]);
        ggml_tensor * s1 = ggml_scale_inplace(ctx_c, dview, 0.5f);
        ggml_tensor * s2 = ggml_scale_inplace(ctx_c, rview, 0.5f);
        compute(be, s2);
        compute(be, s1);
        ok_inplace = replicas_equal(kv, read(kv_ref));
        ggml_free(ctx_c);
    }
    CHECK(ok_inplace, "%s: in-place SCALE on a cache view not mirrored", label);

    // host writes: set (partial), memset, tensor copy between caches, clear
    bool ok_host = true;
    {
        std::vector<uint8_t> bytes(ggml_row_size(type, D) * 2, 0x11);
        ggml_backend_tensor_set(kv,     bytes.data(), 3 * kv->nb[1], bytes.size());
        ggml_backend_tensor_set(kv_ref, bytes.data(), 3 * kv->nb[1], bytes.size());
        ggml_backend_tensor_memset(kv,     0x22, 40 * kv->nb[1], kv->nb[1]);
        ggml_backend_tensor_memset(kv_ref, 0x22, 40 * kv->nb[1], kv->nb[1]);
        ok_host = replicas_equal(kv, read(kv_ref));
        ggml_backend_tensor_copy(kv, kv2); // replica buffer -> replica buffer (seq_cp / stream copy)
        ok_host = ok_host && replicas_equal(kv2, read(kv_ref));
        ggml_backend_buffer_clear(b_kv, 0);
        std::vector<uint8_t> zeros(ggml_nbytes(kv), 0);
        ok_host = ok_host && replicas_equal(kv, zeros) && replicas_equal(kv2, zeros);
    }
    CHECK(ok_host, "%s: host set/memset/copy/clear did not reach every replica", label);

    printf("  %s  SET_ROWS=%s  CPY-mirror=%s  inplace-mirror=%s  host-writes=%s\n", label,
        ok_set_rows ? "ok" : "FAIL", ok_cpy ? "ok" : "FAIL", type == GGML_TYPE_F32 ? (ok_inplace ? "ok" : "FAIL") : "n/a",
        ok_host ? "ok" : "FAIL");

    ggml_backend_buffer_free(b_kv);
    ggml_backend_buffer_free(b_ref);
    ggml_backend_buffer_free(b_a);
    ggml_free(ctx_kv);
    ggml_free(ctx_ref);
    ggml_free(ctx_a);
}

// --- 3: attention / indexer reads ------------------------------------------------------------------

enum read_op { R_FA, R_FA_VK, R_FA_ROWS, R_INDEXER };

struct read_case {
    const char * name;
    read_op op;
    ggml_type kv_type;
    int64_t DK, DV, n_q, n_head, n_head_kv, n_kv;
    bool row_split; // outputs split statically over threads (not the KV range, no chunk stealing): disjoint
                    // poison sets expected (paths with dynamic chunks may give a row to another thread per run)
};

static void test_read(ggml_backend_t be, ggml_backend_buffer_type_t kv_buft, const read_case & c, std::mt19937 & rng) {
    ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_kv  = ggml_init(ip);
    ggml_context * ctx_ref = ggml_init(ip);
    ggml_context * ctx_a   = ggml_init(ip);

    const bool idx = c.op == R_INDEXER;
    // cache tensors (K and, unless V is a view of K, V)
    ggml_tensor * k  = idx ? ggml_new_tensor_4d(ctx_kv, c.kv_type, c.DK, 1, c.n_kv, 1)
                           : ggml_new_tensor_3d(ctx_kv, c.kv_type, c.DK, c.n_kv, c.n_head_kv);
    ggml_tensor * kr = idx ? ggml_new_tensor_4d(ctx_ref, c.kv_type, c.DK, 1, c.n_kv, 1)
                           : ggml_new_tensor_3d(ctx_ref, c.kv_type, c.DK, c.n_kv, c.n_head_kv);
    ggml_tensor * v = nullptr, * vr = nullptr;
    if (c.op == R_FA || c.op == R_FA_ROWS) {
        v  = ggml_new_tensor_3d(ctx_kv,  c.kv_type, c.DV, c.n_kv, c.n_head_kv);
        vr = ggml_new_tensor_3d(ctx_ref, c.kv_type, c.DV, c.n_kv, c.n_head_kv);
    }

    ggml_tensor * q, * mask, * out, * out_ref, * rows = nullptr, * wts = nullptr;
    const float scale = 1.0f / sqrtf((float) c.DK);
    if (idx) {
        q    = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F32, c.DK, c.n_head, c.n_q, 1);
        wts  = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F32, c.n_head, c.n_q, 1, 1);
        mask = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F16, c.n_kv, c.n_q, 1, 1);
        out     = ggml_lightning_indexer(ctx_a, q, k,  wts, mask);
        out_ref = ggml_lightning_indexer(ctx_a, q, kr, wts, mask);
    } else {
        q    = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F32, c.DK, c.n_q, c.n_head, 1);
        if (c.op == R_FA_VK) {
            v  = ggml_view_3d(ctx_a, k,  c.DV, c.n_kv, c.n_head_kv, k->nb[1],  k->nb[2],  0);
            vr = ggml_view_3d(ctx_a, kr, c.DV, c.n_kv, c.n_head_kv, kr->nb[1], kr->nb[2], 0);
        }
        if (c.op == R_FA_ROWS) {
            const int64_t n_sel = c.n_kv / 2;
            mask = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F16, n_sel, c.n_q, 1, 1);
            rows = ggml_new_tensor_2d(ctx_a, GGML_TYPE_I32, n_sel, 1);
            out     = ggml_flash_attn_ext_rows(ctx_a, q, k,  v,  mask, rows, scale, 0.0f, 0.0f);
            out_ref = ggml_flash_attn_ext_rows(ctx_a, q, kr, vr, mask, rows, scale, 0.0f, 0.0f);
        } else {
            mask = ggml_new_tensor_4d(ctx_a, GGML_TYPE_F16, c.n_kv, c.n_q, 1, 1);
            out     = ggml_flash_attn_ext(ctx_a, q, k,  v,  mask, scale, 0.0f, 0.0f);
            out_ref = ggml_flash_attn_ext(ctx_a, q, kr, vr, mask, scale, 0.0f, 0.0f);
        }
    }

    ggml_backend_buffer_t b_kv  = ggml_backend_alloc_ctx_tensors_from_buft(ctx_kv,  kv_buft);
    ggml_backend_buffer_t b_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ref, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t b_a   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_a,   ggml_backend_cpu_buffer_type());
    CHECK(b_kv && b_ref && b_a, "%s: alloc failed", c.name);

    // fill the caches through the graph (SET_ROWS from f32), like llama does
    auto fill = [&](ggml_tensor * dst, ggml_tensor * dst_ref) {
        const int64_t d = dst->ne[0], n = ggml_nrows(dst);
        ggml_context * cx = ggml_init(ip);
        ggml_tensor * src  = ggml_new_tensor_2d(cx, GGML_TYPE_F32, d, n);
        ggml_tensor * ii   = ggml_new_tensor_1d(cx, GGML_TYPE_I64, n);
        ggml_tensor * d2   = ggml_reshape_2d(cx, dst,     d, n);
        ggml_tensor * d2r  = ggml_reshape_2d(cx, dst_ref, d, n);
        ggml_tensor * w1 = ggml_set_rows(cx, d2,  src, ii);
        ggml_tensor * w2 = ggml_set_rows(cx, d2r, src, ii);
        ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors_from_buft(cx, ggml_backend_cpu_buffer_type());
        set_f32(src, randn(d * n, rng, 0.5f));
        std::vector<int64_t> iv(n);
        for (int64_t i = 0; i < n; ++i) {
            iv[i] = i;
        }
        ggml_backend_tensor_set(ii, iv.data(), 0, ggml_nbytes(ii));
        compute(be, w1);
        compute(be, w2);
        ggml_backend_buffer_free(bx);
        ggml_free(cx);
    };
    fill(k, kr);
    if (c.op == R_FA || c.op == R_FA_ROWS) {
        fill(v, vr);
    }

    set_f32(q, randn(ggml_nelements(q), rng));
    if (wts) {
        set_f32(wts, randn(ggml_nelements(wts), rng, 0.1f));
    }
    {
        // causal-ish mask: query i sees all but the last n_q - 1 - i columns
        std::vector<ggml_fp16_t> m(ggml_nelements(mask));
        const int64_t nk = mask->ne[0];
        for (int64_t i = 0; i < mask->ne[1]; ++i) {
            for (int64_t j = 0; j < nk; ++j) {
                const bool vis = j < nk - (c.n_q - 1 - i);
                m[i * nk + j] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    if (rows) {
        std::vector<int32_t> rv(rows->ne[0]);
        for (int64_t i = 0; i < rows->ne[0]; ++i) {
            rv[i] = (int32_t) ((i * 37 + 3) % c.n_kv);
        }
        ggml_backend_tensor_set(rows, rv.data(), 0, ggml_nbytes(rows));
    }

    compute(be, out_ref);
    compute(be, out);
    const std::vector<uint8_t> r_ref = read(out_ref);
    const std::vector<uint8_t> r0    = read(out);
    const size_t n_out = r0.size() / 4;
    const size_t d0 = count(diff_mask(r0, r_ref));
    CHECK(d0 == 0, "%s: %zu of %zu values differ from the plain-cache result", c.name, d0, n_out);

    // poison proof
    std::vector<std::vector<bool>> changed(g_nodes);
    bool restored = true;
    const size_t kbytes = ggml_nbytes(k);
    std::vector<uint8_t> save(kbytes);
    if (g_nodes >= 2 && g_threads >= 2) {
        for (int p = 0; p < g_nodes; ++p) {
            void * pk = ggml_backend_cpu_numa_repl_replica_data(k, p);
            void * pv = (v && v->view_src == nullptr) ? ggml_backend_cpu_numa_repl_replica_data(v, p) : nullptr;
            memcpy(save.data(), pk, kbytes);
            std::vector<uint8_t> vsave;
            memset(pk, 0, kbytes);
            if (pv) {
                vsave.assign((uint8_t *) pv, (uint8_t *) pv + ggml_nbytes(v));
                memset(pv, 0, ggml_nbytes(v));
            }
            compute(be, out);
            changed[p] = diff_mask(read(out), r_ref);
            memcpy(pk, save.data(), kbytes);
            if (pv) {
                memcpy(pv, vsave.data(), vsave.size());
            }
            compute(be, out);
            restored = restored && count(diff_mask(read(out), r_ref)) == 0;
        }
    }

    std::string poison = "n/a";
    if (g_nodes >= 2 && g_threads >= 2) {
        const size_t c0 = count(changed[0]), c1 = count(changed[1]);
        size_t both = 0, none = 0;
        for (size_t i = 0; i < n_out; ++i) {
            both += changed[0][i] && changed[1][i];
            none += !changed[0][i] && !changed[1][i];
        }
        char buf[160];
        snprintf(buf, sizeof(buf), "replica0 zeroed -> %zu, replica1 zeroed -> %zu of %zu changed, both %zu, neither %zu",
            c0, c1, n_out, both, none);
        poison = buf;
        CHECK(c0 > 0 && c1 > 0, "%s: zeroing a replica changed nothing (%zu / %zu): a node does not read its own copy", c.name, c0, c1);
#if defined(__AVX__)
        const bool static_split = c.row_split;
#else
        const bool static_split = false; // no AVX: q8_0 FA has no heads-as-columns path, the per-head path steals chunks
#endif
        if (static_split) {
            // every output depends on at most one node's copy (outputs a zeroed copy cannot change, e.g. masked or
            // ReLU-clipped indexer scores, count as "neither")
            CHECK(both == 0, "%s: %zu outputs depend on more than one node's copy", c.name, both);
        }
        CHECK(restored, "%s: results differ after restoring the replicas", c.name);
    }

    printf("  %-34s bit-identical=%s  poison(%s)%s\n", c.name, d0 == 0 ? "yes" : "NO", poison.c_str(),
        restored ? "" : " RESTORE-FAIL");

    ggml_backend_buffer_free(b_kv);
    ggml_backend_buffer_free(b_ref);
    ggml_backend_buffer_free(b_a);
    ggml_free(ctx_kv);
    ggml_free(ctx_ref);
    ggml_free(ctx_a);
}

// Q=K=0: attention is the mean of the visible V rows. Only one visible
// row is nonzero (exactly representable in q8_0), so losing it, skipping a
// partial chunk or counting a masked column changes the answer.
static void test_long_attention(ggml_backend_t be, ggml_backend_buffer_type_t kv_buft,
                                int n_kv, int visible, int hint, int marker_col, int n_heads = 2) {
    constexpr int width = 32;
    ggml_init_params ip = { 12 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cache = ggml_init(ip);
    ggml_context * graph = ggml_init(ip);
    ggml_tensor * k = ggml_new_tensor_2d(cache, GGML_TYPE_Q8_0, width, n_kv);
    ggml_tensor * v = ggml_dup_tensor(cache, k);
    ggml_tensor * q = ggml_new_tensor_3d(graph, GGML_TYPE_F32, width, 1, n_heads);
    ggml_tensor * mask = ggml_new_tensor_1d(graph, GGML_TYPE_F16, n_kv);
    ggml_tensor * out = ggml_flash_attn_ext(graph, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(out, hint);

    ggml_backend_buffer_t cb = ggml_backend_alloc_ctx_tensors_from_buft(cache, kv_buft);
    ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors_from_buft(graph, ggml_backend_cpu_buffer_type());
    GGML_ASSERT(cb && gb);
    ggml_backend_buffer_clear(cb, 0);
    ggml_backend_buffer_clear(gb, 0);
    const std::vector<float> marker(width, 127.0f);
    std::vector<uint8_t> row(v->nb[1]);
    ggml_quantize_chunk(v->type, marker.data(), row.data(), 0, 1, width, nullptr);
    ggml_backend_tensor_set(v, row.data(), marker_col * v->nb[1], row.size());
    std::vector<ggml_fp16_t> m(n_kv, ggml_fp32_to_fp16(-INFINITY));
    std::fill_n(m.begin(), visible - 1, ggml_fp32_to_fp16(0.0f));
    m.at(marker_col) = ggml_fp32_to_fp16(0.0f);
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));

    compute(be, out);
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    const float want = 127.0f / visible;
    for (float val : result) {
        CHECK(std::fabs(val - want) <= want * 2e-7f,
              "n_kv=%d visible=%d hint=%d marker_col=%d: got %.9g, expected %.9g",
              n_kv, visible, hint, marker_col, val, want);
    }
    ggml_backend_buffer_free(gb);
    ggml_backend_buffer_free(cb);
    ggml_free(graph);
    ggml_free(cache);
}

// --- 4: row-sharded table --------------------------------------------------------------------------

static std::mutex g_trace_mu;
static std::vector<std::pair<int, int64_t>> g_trace;

static void trace_fn(int ith, int64_t row) {
    std::lock_guard<std::mutex> lk(g_trace_mu);
    g_trace.emplace_back(ith, row);
}

static void test_rows(ggml_backend_t be, ggml_backend_buffer_type_t rows_buft, ggml_type type, int64_t D, int64_t R,
                      int64_t n_idx, std::mt19937 & rng) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_t   = ggml_init(ip);
    ggml_context * ctx_ref = ggml_init(ip);
    ggml_context * ctx_a   = ggml_init(ip);

    ggml_tensor * tab  = ggml_new_tensor_2d(ctx_t,   type, D, R);
    ggml_tensor * tabr = ggml_new_tensor_2d(ctx_ref, type, D, R);
    ggml_tensor * ids  = ggml_new_tensor_2d(ctx_a, GGML_TYPE_I32, n_idx, 1);
    ggml_tensor * y    = ggml_get_rows(ctx_a, tab,  ids);
    ggml_tensor * yr   = ggml_get_rows(ctx_a, tabr, ids);

    ggml_backend_buffer_t b_t   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_t,   rows_buft);
    ggml_backend_buffer_t b_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ref, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t b_a   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_a,   ggml_backend_cpu_buffer_type());
    CHECK(b_t && b_ref && b_a, "rows alloc failed");

    const std::vector<float> f = randn(D * R, rng);
    std::vector<uint8_t> bytes(ggml_nbytes(tab));
    if (type == GGML_TYPE_F32) {
        memcpy(bytes.data(), f.data(), bytes.size());
    } else {
        ggml_quantize_chunk(type, f.data(), bytes.data(), 0, R, D, nullptr);
    }
    ggml_backend_tensor_set(tab,  bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(tabr, bytes.data(), 0, bytes.size());

    std::vector<int32_t> iv(n_idx);
    for (int64_t i = 0; i < n_idx; ++i) {
        iv[i] = (int32_t) ((i * 2654435761u + 17) % (uint64_t) R);
    }
    ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));

    char label[96];
    snprintf(label, sizeof(label), "ROWS %-6s D=%-4d R=%-6d idx=%-5d", ggml_type_name(type), (int) D, (int) R, (int) n_idx);

    // node ranges: contiguous, page-aligned byte starts, cover the table
    bool ranges_ok = true;
    int64_t node_of[64] = {0};
    std::vector<int64_t> r0s(g_nodes), r1s(g_nodes);
    int64_t prev = 0;
    for (int k = 0; k < g_nodes; ++k) {
        void * p = ggml_backend_cpu_numa_rows_part(tab, k, &r0s[k], &r1s[k]);
        ranges_ok = ranges_ok && p != nullptr && r0s[k] == prev && r1s[k] >= r0s[k] && ((uintptr_t) p % 4096) == 0;
        prev = r1s[k];
    }
    ranges_ok = ranges_ok && prev == R;
    GGML_UNUSED(node_of);
    CHECK(ranges_ok, "%s: node row ranges are not contiguous / page aligned / covering", label);

    compute(be, yr);
    g_trace.clear();
    ggml_backend_cpu_numa_rows_set_trace(trace_fn);
    compute(be, y);
    ggml_backend_cpu_numa_rows_set_trace(nullptr);
    const size_t d0 = count(diff_mask(read(y), read(yr)));
    CHECK(d0 == 0, "%s: %zu values differ from the plain table", label, d0);

    // every index fetched once, by a thread of the node that holds the row
    size_t wrong_node = 0;
    std::vector<int> fetched(R, 0);
    for (const auto & [ith, row] : g_trace) {
        int k = 0;
        while (k < g_nodes - 1 && row >= r1s[k]) {
            k++;
        }
        const bool mine = g_threads >= g_nodes ? (ith % g_nodes == k) : (k % g_threads == ith);
        wrong_node += !mine;
        fetched[row]++;
    }
    std::vector<int> want(R, 0);
    for (int32_t r : iv) {
        want[r]++;
    }
    const bool once = g_trace.size() == (size_t) n_idx && fetched == want;
    CHECK(wrong_node == 0, "%s: %zu rows fetched by a thread of another node", label, wrong_node);
    CHECK(once, "%s: %zu fetches for %d indices (each index must be fetched exactly once)", label, g_trace.size(), (int) n_idx);

    printf("  %s  bit-identical=%s  node-local fetches=%zu/%zu  once=%s  ranges=%s\n", label, d0 == 0 ? "yes" : "NO",
        g_trace.size() - wrong_node, g_trace.size(), once ? "ok" : "FAIL", ranges_ok ? "ok" : "FAIL");

    ggml_backend_buffer_free(b_t);
    ggml_backend_buffer_free(b_ref);
    ggml_backend_buffer_free(b_a);
    ggml_free(ctx_t);
    ggml_free(ctx_ref);
    ggml_free(ctx_a);
}

static void dump_numa_maps(const char * what) {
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
            if (n_bind < 8) {
                printf("  numa_maps (%s): %s", what, line);
            }
            n_bind++;
        }
    }
    fclose(f);
    printf("  numa_maps (%s): %d mapping(s) with a bind policy\n", what, n_bind);
    CHECK(n_bind > 0, "no mbind-ed mapping in /proc/self/numa_maps (%s)", what);
#else
    GGML_UNUSED(what);
#endif
}

int main() {
    const bool real = env_int("GGML_NUMA_KV_TEST_REAL", 0) != 0;
    if (!real && getenv("GGML_NUMA_FAKE_NODES") == nullptr) {
        set_env("GGML_NUMA_FAKE_NODES", "2");
    }

    ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE);

    g_nodes = ggml_backend_cpu_numa_repl_n_replicas();
    ggml_backend_buffer_type_t kv_buft   = ggml_backend_cpu_numa_kv_buffer_type();
    ggml_backend_buffer_type_t rows_buft = ggml_backend_cpu_numa_rows_buffer_type();
    if (g_nodes < 1 || kv_buft == nullptr || rows_buft == nullptr) {
        fprintf(stderr, "FAIL: KV replicas / row-sharded tables not active after ggml_numa_init(REPLICATE)\n");
        return 1;
    }
    g_threads = env_int("GGML_NUMA_KV_TEST_THREADS", g_nodes);
    printf("test-numa-kv: %d node(s), %d thread(s), buffer types %s + %s, mode %s\n", g_nodes, g_threads,
        ggml_backend_buft_name(kv_buft), ggml_backend_buft_name(rows_buft), real ? "real" : "fake");

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, g_threads);

    std::mt19937 rng(55);

    printf("writes:\n");
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
        test_writes(be, kv_buft, t, rng);
    }

    printf("reads:\n");
    const read_case cases[] = {
        // name                                  op         kv type        DK   DV  n_q heads kv_h n_kv row_split
        { "FA q8_0 MQA decode (heads as cols)",  R_FA,      GGML_TYPE_Q8_0, 128, 128, 1, 16, 1,  300, true  },
        { "FA q8_0 GQA decode n_q=3",            R_FA,      GGML_TYPE_Q8_0, 64,  64,  3, 8,  2,  200, true  },
        { "FA f16 decode split-KV (n_kv>=512)",  R_FA,      GGML_TYPE_F16,  64,  64,  1, 4,  4,  640, false },
        { "FA f16 per-head n_q=2",               R_FA,      GGML_TYPE_F16,  64,  64,  2, 4,  2,  100, false },
        { "FA f32 tiled prefill n_q=40",         R_FA,      GGML_TYPE_F32,  64,  64,  40, 2, 1,  96,  false },
        { "FA f16 MLA prefill V=view(K) n_q=8",  R_FA_VK,   GGML_TYPE_F16,  192, 128, 8, 8,  1,  128, false },
        { "FA q8_0 sparse rows decode",          R_FA_ROWS, GGML_TYPE_Q8_0, 128, 128, 1, 16, 1,  256, true  },
        { "LIGHTNING_INDEXER f16 K",             R_INDEXER, GGML_TYPE_F16,  128, 0,   2, 8,  1,  256, true  },
        { "LIGHTNING_INDEXER f16 K prefill n_q=40", R_INDEXER, GGML_TYPE_F16, 128, 0, 40, 8, 1,  256, false },
    };
    for (const auto & c : cases) {
        test_read(be, kv_buft, c, rng);
    }

    printf("long attention (512-row grid, 65536-column sparse list):\n");
    // Two query heads sharing one KV head give one unit. With two workers
    // the production grid splits after each 512 rows (no forced chunk count).
    for (int n : { 511, 512, 513, 16383, 16384, 16385 }) {
        test_long_attention(be, kv_buft, n, n - 1, n - 1, n - 1);
    }
    // A fully masked trailing chunk must contribute neither weight nor NaNs.
    test_long_attention(be, kv_buft, 1025, 512, 512, 511);
    // Both workers consume the same disjoint sparse spans with two head blocks.
    // GGML_FA_HC_CHUNKS=3 also exercises shared packs and a chunk with no visible keys.
    test_long_attention(be, kv_buft, 1536, 9, 9, 1024, 16);
    // A single worker scans the entire mask into one list. Test the hint
    // below/at/above the list cap and a caller that undercounts by one.
    ggml_backend_cpu_set_n_threads(be, 1);
    for (int hint : { 65535, 65536, 65537 }) {
        test_long_attention(be, kv_buft, 65538, hint, hint, 65537);
    }
    test_long_attention(be, kv_buft, 65538, 65537, 65536, 65537);
    ggml_backend_cpu_set_n_threads(be, g_threads);

    printf("row-sharded tables:\n");
    test_rows(be, rows_buft, GGML_TYPE_F32,   64,  1000, 96,  rng);
    test_rows(be, rows_buft, GGML_TYPE_F16,   256, 3001, 48,  rng);
    test_rows(be, rows_buft, GGML_TYPE_BF16,  128, 777,  200, rng);
    test_rows(be, rows_buft, GGML_TYPE_Q8_0,  256, 2048, 48,  rng);
    test_rows(be, rows_buft, GGML_TYPE_MXFP8, 256, 4099, 48,  rng); // Engram table type (256 B rows)

    if (real) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(kv_buft, 4u << 20);
        ggml_backend_buffer_clear(b, 1);
        dump_numa_maps("KV replicas");
        ggml_backend_buffer_free(b);

        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ggml_context * cx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(cx, GGML_TYPE_F32, 1024, 4096); // 16 MiB
        ggml_backend_buffer_t bt = ggml_backend_alloc_ctx_tensors_from_buft(cx, rows_buft);
        ggml_backend_tensor_memset(t, 1, 0, ggml_nbytes(t));
        dump_numa_maps("row-sharded table");
        ggml_backend_buffer_free(bt);
        ggml_free(cx);
    }

    ggml_backend_free(be);

    printf("test-numa-kv: %s (%d failure(s))\n", g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
