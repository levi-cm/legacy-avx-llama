// Tests for task 018: the CPU backend keeps the packed src1 of a matmul in a dedicated work-buffer
// region and lets a later matmul of the same graph reuse it, skipping both the re-quantization and the
// barrier that publishes it.
//
// The check is bit-exactness: every matmul of a "combined" graph is compared byte for byte against the
// very same op computed in a graph of its own, which can never reuse anything. The combined graph
// contains, in order:
//   1,2  two matmuls reading the same activation            -> 2 reuses 1's pack
//   3    a matmul reading a different activation            -> packs it, overwrites the pack region
//   4    a matmul reading that second activation again      -> reuses 3's pack
//   5    a matmul whose weights need the other vec_dot type -> different key, must not reuse
//   6    a matmul reading the first activation again        -> region was overwritten, must repack
//   7    an in-place SCALE of the first activation, then a matmul reading it -> must not reuse stale
//        bytes and must see the scaled activation
// plus a graph where an intervening node only *reads* the activation (reuse must still happen), a graph
// where a MUL_MAT_ID follows a MUL_MAT on the same activation, and a batched (n_tokens = 8) variant.
//
// The reference side always runs with GGML_SRC1_PACK_REUSE=0, i.e. main's code path (no packed-src1
// region at all), and the combined graphs run with it on, so a reader that looks at the wrong buffer
// cannot hide behind "both sides are wrong the same way". Run with GGML_SRC1_PACK_STATS=1 to see the
// per-graph counters on stderr, e.g.
//   ggml_src1_pack: mul_mat sites=7 packs=5 reuse=2 pack_barriers=5 | mul_mat_id sites=1 packs=0 reuse=1 ...

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int      g_failures = 0;
static uint64_t g_digest   = 1469598103934665603ULL; // FNV-1a over every compared result

static struct ggml_context * new_ctx(void) {
    struct ggml_init_params ip = {
        /* .mem_size   = */ 64u*1024*1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(ip);
    GGML_ASSERT(ctx != nullptr);
    return ctx;
}

static uint64_t digest(const void * data, size_t size) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < size; i++) {
        g_digest ^= p[i];
        g_digest *= 1099511628211ULL;
    }
    return g_digest;
}

static void compare(const char * name, const struct ggml_tensor * got, const struct ggml_tensor * want) {
    const size_t ng = ggml_nbytes(got);
    const size_t nw = ggml_nbytes(want);

    digest(got->data, ng);

    if (ng == nw && memcmp(got->data, want->data, ng) == 0) {
        printf("  %-40s ok (bit-identical)\n", name);
        return;
    }

    g_failures++;
    printf("  %-40s MISMATCH (nbytes %zu vs %zu)\n", name, ng, nw);
    if (ng == nw && got->type == GGML_TYPE_F32 && want->type == GGML_TYPE_F32) {
        const float * a = (const float *) got->data;
        const float * b = (const float *) want->data;
        for (size_t i = 0; i < ng/sizeof(float); i++) {
            if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                printf("    first difference at %zu: got %.9g want %.9g\n", i, (double) a[i], (double) b[i]);
                break;
            }
        }
    }
}

static void fill_random(float * dst, size_t n, std::mt19937 & rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < n; i++) {
        dst[i] = dist(rng);
    }
}

// a quantized weight tensor [n_per_row, nrows] with random values
static struct ggml_tensor * new_quant(struct ggml_context * ctx, enum ggml_type type, int64_t n_per_row, int64_t nrows, std::mt19937 & rng) {
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, type, n_per_row, nrows);

    std::vector<float> tmp((size_t) n_per_row * nrows);
    fill_random(tmp.data(), tmp.size(), rng, 1.0f);

    const size_t written = ggml_quantize_chunk(type, tmp.data(), w->data, 0, nrows, n_per_row, nullptr);
    GGML_ASSERT(written == (size_t) ggml_nbytes(w));

    return w;
}

static struct ggml_tensor * copy_tensor(struct ggml_context * ctx, const struct ggml_tensor * src) {
    struct ggml_tensor * t = ggml_new_tensor(ctx, src->type, GGML_MAX_DIMS, src->ne);
    memcpy(t->data, src->data, ggml_nbytes(src));
    return t;
}

// GGML_SRC1_PACK_REUSE is read per graph plan, so one process can run both modes
static void set_reuse(bool on) {
#ifdef _WIN32
    _putenv_s("GGML_SRC1_PACK_REUSE", on ? "1" : "0");
#else
    setenv("GGML_SRC1_PACK_REUSE", on ? "1" : "0", 1);
#endif
}

// run one graph through the same entry point the CPU backend uses.
// `reuse` = false is main's behaviour (no packed-src1 region at all) and is the ground truth here;
// the work buffer is poisoned so that any read of bytes nobody packed shows up as a mismatch.
static void compute(struct ggml_cgraph * gf, int n_threads, bool reuse) {
    set_reuse(reuse);
    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    struct ggml_threadpool * threadpool = ggml_threadpool_new(&tpp);
    if (!threadpool) {
        printf("threadpool create failed for n_threads = %d\n", n_threads);
        exit(2);
    }

    struct ggml_cplan cplan = ggml_graph_plan(gf, n_threads, threadpool);

    std::vector<uint8_t> work_data(cplan.work_size);
    memset(work_data.data(), 0x5A, cplan.work_size);
    cplan.work_data = work_data.data();

    const enum ggml_status status = ggml_graph_compute(gf, &cplan);
    if (status != GGML_STATUS_SUCCESS) {
        printf("graph compute failed: %d\n", (int) status);
        exit(2);
    }

    ggml_threadpool_free(threadpool);
}

// one op in a graph of its own = the reference that can never reuse a pack
static struct ggml_tensor * ref_mul_mat(struct ggml_context * rctx, const struct ggml_tensor * w, const struct ggml_tensor * x, int n_threads) {
    struct ggml_tensor * rw = copy_tensor(rctx, w);
    struct ggml_tensor * rx = copy_tensor(rctx, x);

    struct ggml_tensor * out = ggml_mul_mat(rctx, rw, rx);
    struct ggml_cgraph * rg  = ggml_new_graph_custom(rctx, 128, false);
    ggml_build_forward_expand(rg, out);
    compute(rg, n_threads, false);
    return out;
}

// ---------------------------------------------------------------------------------------------

static void test_shared_src1(int n_threads, bool batched) {
    const int64_t K  = 256; // one Q8_K block, 8 Q8_0 blocks
    const int64_t N  = 512; // enough rows that the chunked matmul deals several chunks per thread
    const int64_t M  = batched ? 8 : 1;
    const int64_t N2 = 128;

    printf("shared src1, n_tokens = %lld, n_threads = %d\n", (long long) M, n_threads);

    std::mt19937 rng(1234);

    struct ggml_context * ctx = new_ctx();

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M); // first activation
    struct ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M); // second activation
    fill_random((float *) a->data, (size_t) ggml_nelements(a), rng, 0.5f);
    fill_random((float *) c->data, (size_t) ggml_nelements(c), rng, 0.5f);

    std::vector<float> a_orig((size_t) ggml_nelements(a));
    memcpy(a_orig.data(), a->data, ggml_nbytes(a));

    struct ggml_tensor * wa  = new_quant(ctx, GGML_TYPE_Q8_0, K, N, rng);
    struct ggml_tensor * wb  = new_quant(ctx, GGML_TYPE_Q8_0, K, N, rng);
    struct ggml_tensor * wc  = new_quant(ctx, GGML_TYPE_Q8_0, K, N2, rng);
    struct ggml_tensor * wd  = new_quant(ctx, GGML_TYPE_Q8_0, K, N, rng);
    struct ggml_tensor * wk4 = new_quant(ctx, GGML_TYPE_Q4_K, K, N, rng); // Q8_K vec_dot type

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);

    struct ggml_tensor * o1      = ggml_mul_mat(ctx, wa,  a);  // packs a
    struct ggml_tensor * o2      = ggml_mul_mat(ctx, wb,  a);  // reuses a's pack
    struct ggml_tensor * o3      = ggml_mul_mat(ctx, wc,  c);  // packs c over it
    struct ggml_tensor * o4      = ggml_mul_mat(ctx, wd,  c);  // reuses c's pack
    struct ggml_tensor * o5      = ggml_mul_mat(ctx, wk4, a);  // other vec_dot type: packs a
    struct ggml_tensor * o6      = ggml_mul_mat(ctx, wa,  a);  // Q8_K key != Q8_0 key: packs a
    struct ggml_tensor * a_half  = ggml_scale_inplace(ctx, a, 0.5f); // writes a in place
    struct ggml_tensor * o7      = ggml_mul_mat(ctx, wb,  a);  // must see the scaled a

    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, o2);
    ggml_build_forward_expand(gf, o3);
    ggml_build_forward_expand(gf, o4);
    ggml_build_forward_expand(gf, o5);
    ggml_build_forward_expand(gf, o6);
    ggml_build_forward_expand(gf, a_half);
    ggml_build_forward_expand(gf, o7);

    compute(gf, n_threads, true);

    // `a` now holds 0.5 * a_orig (in place, as the graph ordered it)
    struct ggml_context * rctx = new_ctx();

    struct ggml_tensor * ra = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    memcpy(ra->data, a_orig.data(), ggml_nbytes(ra));
    struct ggml_tensor * ra_half = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    memcpy(ra_half->data, a->data, ggml_nbytes(ra_half));

    compare("mul_mat wa*a (pack)",                   o1, ref_mul_mat(rctx, wa,  ra,      n_threads));
    compare("mul_mat wb*a (reuse)",                  o2, ref_mul_mat(rctx, wb,  ra,      n_threads));
    compare("mul_mat wc*c (pack, evicts)",           o3, ref_mul_mat(rctx, wc,  c,       n_threads));
    compare("mul_mat wd*c (reuse)",                  o4, ref_mul_mat(rctx, wd,  c,       n_threads));
    compare("mul_mat q4_K*a (other vec_dot type)",   o5, ref_mul_mat(rctx, wk4, ra,      n_threads));
    compare("mul_mat wa*a (repack, evicted)",        o6, ref_mul_mat(rctx, wa,  ra,      n_threads));
    compare("mul_mat wb*a (after in-place scale)",   o7, ref_mul_mat(rctx, wb,  ra_half, n_threads));

    ggml_free(rctx);
    ggml_free(ctx);
}

static void test_read_only_between(int n_threads) {
    const int64_t K = 256;
    const int64_t N = 512;
    const int64_t M = 1;

    printf("read-only node between two matmuls sharing src1, n_threads = %d\n", n_threads);

    std::mt19937 rng(4321);

    struct ggml_context * ctx = new_ctx();

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    fill_random((float *) a->data, (size_t) ggml_nelements(a), rng, 0.5f);

    struct ggml_tensor * wa = new_quant(ctx, GGML_TYPE_Q8_0, K, N, rng);
    struct ggml_tensor * wb = new_quant(ctx, GGML_TYPE_Q8_0, K, N, rng);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);

    struct ggml_tensor * o1 = ggml_mul_mat(ctx, wa, a);   // packs a
    struct ggml_tensor * s  = ggml_sum_rows(ctx, a);      // only reads a, writes elsewhere
    struct ggml_tensor * o2 = ggml_mul_mat(ctx, wb, a);   // still allowed to reuse

    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, s);
    ggml_build_forward_expand(gf, o2);

    compute(gf, n_threads, true);

    struct ggml_context * rctx = new_ctx();
    compare("mul_mat wa*a (pack)",                  o1, ref_mul_mat(rctx, wa, a, n_threads));
    compare("mul_mat wb*a (read-only between)",     o2, ref_mul_mat(rctx, wb, a, n_threads));
    ggml_free(rctx);
    ggml_free(ctx);
}

static void test_mul_mat_id(int n_threads) {
    const int64_t K      = 256;
    const int64_t N_exp  = 32;
    const int64_t n_as   = 4;
    const int64_t M      = 1;
    const int64_t n_used = 2;

    printf("mul_mat_id reading a MUL_MAT's src1, n_threads = %d\n", n_threads);

    std::mt19937 rng(777);

    struct ggml_context * ctx = new_ctx();

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    fill_random((float *) a->data, (size_t) ggml_nelements(a), rng, 0.5f);

    struct ggml_tensor * wd = new_quant(ctx, GGML_TYPE_Q8_0, K, N_exp, rng);
    struct ggml_tensor * we = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, K, N_exp, n_as);
    {
        std::vector<float> tmp((size_t) K*N_exp*n_as);
        fill_random(tmp.data(), tmp.size(), rng, 1.0f);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), we->data, 0, N_exp*n_as, K, nullptr);
    }
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, M);
    for (int64_t i = 0; i < n_used*M; i++) {
        ((int32_t *) ids->data)[i] = (int32_t) (i % n_as);
    }

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);
    struct ggml_tensor * o1 = ggml_mul_mat   (ctx, wd, a);         // packs a (Q8_0)
    struct ggml_tensor * o2 = ggml_mul_mat_id(ctx, we, a, ids);    // must reuse it
    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, o2);
    compute(gf, n_threads, true);

    struct ggml_context * rctx = new_ctx();
    compare("mul_mat wd*a (pack)",              o1, ref_mul_mat(rctx, wd, a, n_threads));

    {
        struct ggml_tensor * rwe  = copy_tensor(rctx, we);
        struct ggml_tensor * ra   = copy_tensor(rctx, a);
        struct ggml_tensor * rids = copy_tensor(rctx, ids);
        struct ggml_tensor * out  = ggml_mul_mat_id(rctx, rwe, ra, rids);
        struct ggml_cgraph * rg   = ggml_new_graph_custom(rctx, 128, false);
        ggml_build_forward_expand(rg, out);
        compute(rg, n_threads, false);
        compare("mul_mat_id we*a (reuse)",      o2, out);
    }

    ggml_free(rctx);
    ggml_free(ctx);
}

// MUL_MAT_ID that reaches the tiled K-quant path (tiled/tiled.cpp), which reads the packed src1 too
static void test_mul_mat_id_tiled(int n_threads) {
    const int64_t K      = 256;
    const int64_t N_exp  = 32;
    const int64_t n_as   = 2;
    const int64_t M      = 8; // >= 8 routed rows per expert is what makes the tiled path take over
    const int64_t n_used = 1;

    printf("mul_mat_id on the tiled K-quant path, n_tokens = %lld, n_threads = %d\n", (long long) M, n_threads);

    std::mt19937 rng(99);

    struct ggml_context * ctx = new_ctx();

    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M); // [n_embd, 1, n_tokens]
    fill_random((float *) a->data, (size_t) ggml_nelements(a), rng, 0.5f);

    struct ggml_tensor * wd = new_quant(ctx, GGML_TYPE_Q4_K, K, N_exp, rng);
    struct ggml_tensor * we = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, N_exp, n_as);
    {
        std::vector<float> tmp((size_t) K*N_exp*n_as);
        fill_random(tmp.data(), tmp.size(), rng, 1.0f);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, tmp.data(), we->data, 0, N_exp*n_as, K, nullptr);
    }
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, M);
    for (int64_t i = 0; i < n_used*M; i++) {
        ((int32_t *) ids->data)[i] = 0; // every token to expert 0: 8 rows for the tiled path
    }

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);
    struct ggml_tensor * o1 = ggml_mul_mat   (ctx, wd, a);      // packs a (Q8_K)
    struct ggml_tensor * o2 = ggml_mul_mat_id(ctx, we, a, ids);  // must reuse it, tiled per expert
    ggml_build_forward_expand(gf, o1);
    ggml_build_forward_expand(gf, o2);
    compute(gf, n_threads, true);

    struct ggml_context * rctx = new_ctx();
    compare("mul_mat q4_K*a (pack)", o1, ref_mul_mat(rctx, wd, a, n_threads));

    {
        struct ggml_tensor * rwe  = copy_tensor(rctx, we);
        struct ggml_tensor * ra   = copy_tensor(rctx, a);
        struct ggml_tensor * rids = copy_tensor(rctx, ids);
        struct ggml_tensor * out  = ggml_mul_mat_id(rctx, rwe, ra, rids);
        struct ggml_cgraph * rg   = ggml_new_graph_custom(rctx, 128, false);
        ggml_build_forward_expand(rg, out);
        compute(rg, n_threads, false);
        compare("mul_mat_id q4_K*a (reuse, tiled)", o2, out);
    }

    ggml_free(rctx);
    ggml_free(ctx);
}

// Two routed matmuls share src1 but not the row map. The second map includes
// duplicates and skipped slots, so stale row counts or mappings cannot pass.
static void test_two_mmid(int n_threads, ggml_type type) {
    const int64_t K = 256, M = 64, E = 4, T = 17, U = 2;
    std::mt19937 rng(750);
    ggml_context * ctx = new_ctx();
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, U, T);
    fill_random((float *) x->data, ggml_nelements(x), rng, 0.5f);
    ggml_tensor * outs[2];
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);
    for (int j = 0; j < 2; ++j) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx, type, K, M, E);
        std::vector<float> tmp(K * M * E);
        fill_random(tmp.data(), tmp.size(), rng, 1.0f);
        ggml_quantize_chunk(type, tmp.data(), w->data, 0, M * E, K, nullptr);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
        for (int64_t i = 0; i < U * T; ++i) {
            ((int32_t *) ids->data)[i] = j == 0 ? (int32_t) (i % E) : (i % 3 == 0 ? -1 : 3);
        }
        outs[j] = ggml_mul_mat_id(ctx, w, x, ids);
        ggml_build_forward_expand(gf, outs[j]);
    }
    compute(gf, n_threads, false);
    ggml_tensor * refs[] = {copy_tensor(ctx, outs[0]), copy_tensor(ctx, outs[1])};
    for (auto * out : outs) {
        memset(out->data, 0xFF, ggml_nbytes(out));
    }
    compute(gf, n_threads, true);
    printf("two MUL_MAT_IDs sharing src1, type=%s, threads=%d\n", ggml_type_name(type), n_threads);
    compare("first MMID (pack)", outs[0], refs[0]);
    compare("second MMID (reuse, different map)", outs[1], refs[1]);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    int n_threads = 2;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--nthreads") == 0 && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else {
            printf("usage: %s [--nthreads N]\n", argv[0]);
            return 2;
        }
    }
    if (n_threads < 1 || n_threads > 8) {
        printf("--nthreads must be 1..8 (D29: this host is shared, use 1-2)\n");
        return 2;
    }

    printf("test-src1-pack-reuse: packed src1 reuse on, references with reuse off (main's path), max n_threads = %d\n",
           n_threads);

    // 1 thread and 2 threads: the single-threaded run must behave identically, and the 2-thread run
    // exercises the pack barrier that is skipped and the threaded chunk assignment
    for (int t = 1; t <= n_threads; t++) {
        test_shared_src1(t, false);
        test_read_only_between(t);
        test_mul_mat_id(t);
        test_mul_mat_id_tiled(t);
        test_two_mmid(t, GGML_TYPE_Q8_0);
        test_two_mmid(t, GGML_TYPE_Q4_K);
    }
    test_shared_src1(n_threads, true);

    printf("result digest: %016llx\n", (unsigned long long) g_digest);

    if (g_failures == 0) {
        printf("all tests passed\n");
        return 0;
    }
    printf("%d failure(s)\n", g_failures);
    return 1;
}
