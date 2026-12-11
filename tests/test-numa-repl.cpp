// NUMA weight replicas (task 015): CPU_NUMA_REPL buffer type + per-thread replica routing.
//
// Checks, per weight type and op (MUL_MAT batch 1 and 8, GET_ROWS, MUL_MAT_ID):
//   1. every replica holds the same bytes as a plain-CPU-buffer copy, at a distinct address;
//   2. the op on the replicated weight is bit-identical to the op on the plain copy;
//   3. routing proof (>= 2 replicas and >= 2 threads): zeroing replica 1 changes exactly the rows
//      computed by the threads of node 1 (so threads really read their own replica), restoring it
//      gives bit-identical results again.
// Linux real mode (GGML_NUMA_REPL_TEST_REAL=1, no fake nodes): also lists /proc/self/numa_maps
// lines with a bind policy (replicas are mbind-ed to their node).
//
// Env: GGML_NUMA_FAKE_NODES (default 2 unless GGML_NUMA_REPL_TEST_REAL=1),
//      GGML_NUMA_REPL_TEST_THREADS (default = number of replicas, PCAlina rule D29: <= 2).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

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

// random weight bytes of type `type` for a tensor of shape ne (quantized from N(0,1) floats)
static std::vector<uint8_t> make_weight(ggml_type type, const int64_t * ne, std::mt19937 & rng) {
    const int64_t n_per_row = ne[0];
    const int64_t nrows     = ne[1] * ne[2] * ne[3];
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(n_per_row * nrows);
    for (auto & x : f) {
        x = nd(rng);
    }
    std::vector<uint8_t> out(ggml_row_size(type, n_per_row) * nrows);
    if (type == GGML_TYPE_F32) {
        memcpy(out.data(), f.data(), out.size());
    } else {
        ggml_quantize_chunk(type, f.data(), out.data(), 0, nrows, n_per_row, nullptr);
    }
    return out;
}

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

// count float elements that differ bitwise
static size_t n_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t n = 0;
    for (size_t i = 0; i + 4 <= a.size(); i += 4) {
        n += memcmp(&a[i], &b[i], 4) != 0;
    }
    return n;
}

enum test_op { OP_MUL_MAT, OP_GET_ROWS, OP_MUL_MAT_ID };

static const char * op_name(test_op op) {
    switch (op) {
        case OP_MUL_MAT:    return "MUL_MAT";
        case OP_GET_ROWS:   return "GET_ROWS";
        case OP_MUL_MAT_ID: return "MUL_MAT_ID";
    }
    return "?";
}

static void run_case(ggml_backend_t be, ggml_backend_buffer_type_t repl_buft, int n_repl, int n_threads,
                     ggml_type type, test_op op, int64_t n_cols, std::mt19937 & rng) {
    const int64_t K = 256, M = 256, E = 4, n_used = 2;
    const int64_t ne_w[4] = { K, M, op == OP_MUL_MAT_ID ? E : 1, 1 };

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w   = ggml_init(ip); // replicated weight
    ggml_context * ctx_ref = ggml_init(ip); // plain copy
    ggml_context * ctx_a   = ggml_init(ip); // activations + outputs

    ggml_tensor * w     = ggml_new_tensor(ctx_w,   type, op == OP_MUL_MAT_ID ? 3 : 2, ne_w);
    ggml_tensor * w_ref = ggml_new_tensor(ctx_ref, type, op == OP_MUL_MAT_ID ? 3 : 2, ne_w);

    ggml_tensor * x   = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * y = nullptr, * y_ref = nullptr;
    switch (op) {
        case OP_MUL_MAT:
            x     = ggml_new_tensor_2d(ctx_a, GGML_TYPE_F32, K, n_cols);
            y     = ggml_mul_mat(ctx_a, w, x);
            y_ref = ggml_mul_mat(ctx_a, w_ref, x);
            break;
        case OP_GET_ROWS:
            ids   = ggml_new_tensor_1d(ctx_a, GGML_TYPE_I32, n_cols);
            y     = ggml_get_rows(ctx_a, w, ids);
            y_ref = ggml_get_rows(ctx_a, w_ref, ids);
            break;
        case OP_MUL_MAT_ID:
            x     = ggml_new_tensor_3d(ctx_a, GGML_TYPE_F32, K, 1, n_cols);
            ids   = ggml_new_tensor_2d(ctx_a, GGML_TYPE_I32, n_used, n_cols);
            y     = ggml_mul_mat_id(ctx_a, w, x, ids);
            y_ref = ggml_mul_mat_id(ctx_a, w_ref, x, ids);
            break;
    }

    ggml_backend_buffer_t buf_w   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, repl_buft);
    ggml_backend_buffer_t buf_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ref, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t buf_a   = ggml_backend_alloc_ctx_tensors_from_buft(ctx_a, ggml_backend_cpu_buffer_type());
    CHECK(buf_w && buf_ref && buf_a, "alloc failed");

    const std::vector<uint8_t> wdata = make_weight(type, ne_w, rng);
    ggml_backend_tensor_set(w,     wdata.data(), 0, wdata.size());
    ggml_backend_tensor_set(w_ref, wdata.data(), 0, wdata.size());
    if (x) {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> xv(ggml_nelements(x));
        for (auto & v : xv) {
            v = nd(rng);
        }
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    }
    if (ids) {
        std::vector<int32_t> iv(ggml_nelements(ids));
        for (size_t i = 0; i < iv.size(); ++i) {
            iv[i] = op == OP_GET_ROWS ? (int32_t) ((i * 37 + 5) % M) : (int32_t) ((i + i / n_used) % E);
        }
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
    }

    char label[128];
    snprintf(label, sizeof(label), "%-8s %-10s cols=%-4d", ggml_type_name(type), op_name(op), (int) n_cols);

    // 1. replicas: same bytes, distinct addresses
    for (int k = 0; k < n_repl; ++k) {
        const void * p = ggml_backend_cpu_numa_repl_replica_data(w, k);
        CHECK(p != nullptr, "%s: replica %d missing", label, k);
        if (!p) {
            continue;
        }
        CHECK(memcmp(p, wdata.data(), wdata.size()) == 0, "%s: replica %d differs from source", label, k);
        if (k > 0) {
            CHECK(p != ggml_backend_cpu_numa_repl_replica_data(w, 0), "%s: replica %d aliases replica 0", label, k);
        }
    }
    CHECK(ggml_backend_cpu_numa_repl_replica_data(w, 0) == w->data, "%s: replica 0 != tensor->data", label);
    CHECK(ggml_backend_cpu_numa_repl_replica_data(w_ref, 0) == nullptr, "%s: plain tensor reported as replica", label);

    // 2. bit-identical to the plain buffer
    compute(be, y_ref);
    compute(be, y);
    const std::vector<uint8_t> r_ref = read(y_ref);
    const std::vector<uint8_t> r0    = read(y);
    const size_t d0 = n_diff(r0, r_ref);
    CHECK(d0 == 0, "%s: %zu of %zu values differ from the plain-buffer result", label, d0, r0.size() / 4);

    // 3. routing proof: zero replica 1 -> the rows of node-1 threads change, restore -> identical
    size_t d_poison = 0;
    bool   routed   = false;
    if (n_repl >= 2 && n_threads >= 2) {
        void * p1 = ggml_backend_cpu_numa_repl_replica_data(w, 1);
        memset(p1, 0, wdata.size());
        compute(be, y);
        d_poison = n_diff(read(y), r_ref);
        routed   = d_poison > 0 && d_poison < r0.size() / 4;
        CHECK(routed, "%s: zeroing replica 1 changed %zu of %zu values (expected some, not all)", label, d_poison, r0.size() / 4);
        memcpy(p1, wdata.data(), wdata.size());
        compute(be, y);
        const size_t d1 = n_diff(read(y), r_ref);
        CHECK(d1 == 0, "%s: %zu values differ after restoring replica 1", label, d1);
    }

    printf("  %s  bit-identical=%s  routing(replica1 zeroed -> %zu/%zu values changed)=%s\n", label,
        d0 == 0 ? "yes" : "NO", d_poison, r0.size() / 4,
        (n_repl >= 2 && n_threads >= 2) ? (routed ? "ok" : "FAIL") : "n/a");

    ggml_backend_buffer_free(buf_w);
    ggml_backend_buffer_free(buf_ref);
    ggml_backend_buffer_free(buf_a);
    ggml_free(ctx_w);
    ggml_free(ctx_ref);
    ggml_free(ctx_a);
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
            if (n_bind < 8) {
                printf("  numa_maps: %s", line);
            }
            n_bind++;
        }
    }
    fclose(f);
    printf("  numa_maps: %d mapping(s) with a bind policy\n", n_bind);
    CHECK(n_bind > 0, "no mbind-ed mapping in /proc/self/numa_maps");
#endif
}

static void test_float_head(ggml_backend_t be, ggml_type type, std::mt19937 & rng) {
    auto * rows = ggml_backend_cpu_numa_rows_buffer_type();
    if (!rows) {
        return;
    }
    auto * wc = ggml_init({ggml_tensor_overhead(), nullptr, true});
    auto * weight = ggml_new_tensor_2d(wc, type, 256, 517);
    ggml_set_name(weight, "output.weight");
    auto * wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, rows);
    auto * ctx = ggml_init({6 * ggml_tensor_overhead(), nullptr, true});
    auto * embedding = ggml_dup_tensor(ctx, weight);
    ggml_set_name(embedding, "token_embd.weight");
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    auto * indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    auto * lookup = ggml_get_rows(ctx, embedding, indices);
    auto * actual = ggml_mul_mat(ctx, weight, x);
    auto * expected = ggml_mul_mat(ctx, embedding, x);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(wb && buf, "%s float head allocation", ggml_type_name(type));
    if (wb && buf) {
        const auto w = make_weight(type, weight->ne, rng);
        ggml_backend_tensor_set(weight, w.data(), 0, w.size());
        ggml_backend_tensor_set(embedding, w.data(), 0, w.size());
        std::vector<float> act(ggml_nelements(x), 0.125f);
        ggml_backend_tensor_set(x, act.data(), 0, act.size() * sizeof(float));
        const int32_t ids[] = {516, 1, 129};
        ggml_backend_tensor_set(indices, ids, 0, sizeof(ids));

        compute(be, actual);
        compute(be, expected);
        compute(be, lookup);
        const auto logits = read(actual);
        CHECK(logits == read(expected), "%s row-split and tied head logits", ggml_type_name(type));
        std::vector<float> emb(3 * 256), reference(3 * 256);
        ggml_backend_tensor_get(lookup, emb.data(), 0, emb.size() * sizeof(float));
        for (int i = 0; i < 3; ++i) {
            const auto * row = w.data() + ids[i] * weight->nb[1];
            if (type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(row), reference.data() + i * 256, 256);
            } else {
                memcpy(reference.data() + i * 256, row, 256 * sizeof(float));
            }
        }
        CHECK(emb == reference, "%s tied embedding lookup", ggml_type_name(type));
        printf("output.weight %s: %s row-split vs tied head and GET_ROWS\n", ggml_type_name(type),
                logits == read(expected) && emb == reference ? "byte-identical" : "FAIL");
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(wc);
}

int main() {
    const bool real = env_int("GGML_NUMA_REPL_TEST_REAL", 0) != 0;
    if (!real && getenv("GGML_NUMA_FAKE_NODES") == nullptr) {
        set_env("GGML_NUMA_FAKE_NODES", "2");
    }

    ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE);

    const int n_repl = ggml_backend_cpu_numa_repl_n_replicas();
    ggml_backend_buffer_type_t repl_buft = ggml_backend_cpu_numa_repl_buffer_type();
    if (n_repl < 1 || repl_buft == nullptr) {
        fprintf(stderr, "FAIL: replication not active after ggml_numa_init(REPLICATE)\n");
        return 1;
    }
    const int n_threads = env_int("GGML_NUMA_REPL_TEST_THREADS", n_repl);
    printf("test-numa-repl: %d replica(s), %d thread(s), buffer type %s, mode %s\n",
        n_repl, n_threads, ggml_backend_buft_name(repl_buft), real ? "real" : "fake");

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, n_threads);

    std::mt19937 rng(42);
    test_float_head(be, GGML_TYPE_F16, rng);
    test_float_head(be, GGML_TYPE_F32, rng);
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4 };
    for (ggml_type type : types) {
        run_case(be, repl_buft, n_repl, n_threads, type, OP_MUL_MAT,    1, rng);
        run_case(be, repl_buft, n_repl, n_threads, type, OP_MUL_MAT,    8, rng);
        run_case(be, repl_buft, n_repl, n_threads, type, OP_GET_ROWS,   1024, rng); // >= 262144 values: multi-threaded (ggml_get_n_tasks)
        run_case(be, repl_buft, n_repl, n_threads, type, OP_MUL_MAT_ID, 4, rng);
    }

    if (real) {
        // keep one replicated buffer alive while reading numa_maps
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(repl_buft, 4u << 20);
        ggml_backend_buffer_clear(b, 1);
        dump_numa_maps();
        ggml_backend_buffer_free(b);
    }

    ggml_backend_free(be);

    printf("test-numa-repl: %s (%d failure(s))\n", g_fail == 0 ? "OK" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
