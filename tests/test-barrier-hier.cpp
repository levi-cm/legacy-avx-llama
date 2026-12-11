// Task 009: correctness test + microbenchmark for the hierarchical, NUMA-aware threadpool barrier.
//
// Part 1 (slots): drives `ggml_barrier_hier_wait()` directly from N threads with a per-thread slot
// protocol: every round each thread writes its own slot, enters the barrier, and afterwards checks
// that *all* slots hold this round's value. A barrier that returns early or does not publish the
// other threads' stores is detected. A negative control runs the same protocol with no barrier and
// must report violations, which proves the protocol actually detects a broken barrier.
//
// Part 2 (graph): creates real threadpools with GGML_BARRIER=flat and GGML_BARRIER=hier (plus a
// fake 4-node mapping through the test-only GGML_BARRIER_FAKE_NODES) and checks that a graph of
// barrier-separated parallel ops produces bit-identical results in every mode, i.e. that the pool
// wiring (ggml_barrier -> ggml_barrier_hier_wait, thread -> group mapping) is correct.
//
// Usage: test-barrier-hier [n_threads] [n_rounds] [n_groups ...]
//        defaults: n_threads = min(2, hw), n_rounds = 20000, n_groups = 1 2 4 8
//
// NOTE: timings printed here are from the dev host and say nothing about the target
// (AGENTS.md: no performance claims from dev hardware). The target cost model is in the PR.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-barrier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_WIN32)
#   define TEST_SETENV(name, value) _putenv_s(name, value)
#else
#   define TEST_SETENV(name, value) setenv(name, value, 1)
#endif

#define TEST_MAX_THREADS 64
#define SLOT_RING        4

static int g_failures = 0;

static int64_t slot_magic(int round, int ith) {
    return ((int64_t) (round + 1) << 32) | (int64_t) (uint32_t) (0x9e3779b9u + (uint32_t) ith);
}

// ---------------------------------------------------------------------------------------------
// part 1: per-thread slot protocol on a standalone barrier object
// ---------------------------------------------------------------------------------------------

// `barrier` == NULL runs the negative control (no barrier at all), which must report violations.
//
// `n_pool` is the number of threads the barrier object was built for, `n_active` the number of
// threads that take part (default: all). `n_active < n_pool` is the "pool is bigger than this
// graph's thread count" case: the remaining threads sleep in the pool's poll loop and never enter
// the barrier. Note that a barrier generation is closed -- every generation is entered by exactly
// its set of threads, which the pool guarantees because a graph is kicked off only after the
// previous graph's last barrier -- so the test never changes the set in the middle of a run.
static void run_slots(const char * label, int n_pool, int n_groups, int n_rounds, bool use_barrier,
                      int n_active = 0) {
    if (n_active <= 0) {
        n_active = n_pool;
    }
    if (n_active < 1 || n_active > n_pool) {
        fprintf(stderr, "slots: %s: bad n_active %d for a pool of %d\n", label, n_active, n_pool);
        g_failures++;
        return;
    }

    struct ggml_barrier_hier * barrier = NULL;
    if (use_barrier) {
        barrier = ggml_barrier_hier_new(n_pool, n_groups);
        if (barrier == NULL) {
            fprintf(stderr, "slots: %s: failed to allocate the barrier\n", label);
            g_failures++;
            return;
        }
        if (ggml_barrier_hier_n_groups(barrier) != n_groups) {
            fprintf(stderr, "slots: %s: n_groups %d, expected %d\n",
                    label, ggml_barrier_hier_n_groups(barrier), n_groups);
            g_failures++;
        }
    }

    std::vector<std::atomic<int64_t>> slots(SLOT_RING * n_active);
    for (auto & s : slots) {
        s.store(-1, std::memory_order_relaxed);
    }

    std::atomic<long long> n_faults{0};
    std::vector<std::thread> threads;
    threads.reserve(n_active);

    const auto t0 = std::chrono::steady_clock::now();

    for (int ith = 0; ith < n_active; ith++) {
        threads.emplace_back([&, ith]() {
            if (!use_barrier && ith == n_active - 1) {
                // make sure the other threads really do run ahead of this one
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            for (int r = 0; r < n_rounds; r++) {
                const int idx = r % SLOT_RING;

                slots[idx * n_active + ith].store(slot_magic(r, ith), std::memory_order_relaxed);

                // spread the arrivals out a bit
                for (volatile int k = (r * 7 + ith * 3) % 5; k > 0; k--) {
                }

                if (barrier != NULL) {
                    ggml_barrier_hier_wait(barrier, ith, n_active);
                }

                for (int j = 0; j < n_active; j++) {
                    if (slots[idx * n_active + j].load(std::memory_order_relaxed) != slot_magic(r, j)) {
                        n_faults.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_round = std::chrono::duration<double, std::nano>(t1 - t0).count() / n_rounds;

    printf("slots: %-12s pool=%2d active=%2d groups=%d rounds=%8d faults=%-8lld %8.1f ns/round\n",
           label, n_pool, n_active, n_groups, n_rounds, n_faults.load(), ns_per_round);
    fflush(stdout);

    if (use_barrier && n_faults.load() != 0) {
        fprintf(stderr, "slots: %s: FAIL: %lld slot violations with a working barrier\n",
                label, n_faults.load());
        g_failures++;
    }
    if (!use_barrier && n_faults.load() == 0) {
        fprintf(stderr, "slots: %s: FAIL: negative control did not detect a missing barrier\n", label);
        g_failures++;
    }

    if (barrier != NULL) {
        ggml_barrier_hier_free(barrier);
    }
}

// ---------------------------------------------------------------------------------------------
// part 2: real threadpool, flat vs hierarchical, bit-exact results
// ---------------------------------------------------------------------------------------------

static void fill_tensor(struct ggml_tensor * t, int seed) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        v[i] = 0.01f * (float) (((i * 7 + seed * 13) % 19) - 9);
    }
    memcpy(t->data, v.data(), (size_t) n * sizeof(float));
}

// One compute of the same graph with the given pool; returns the output bytes.
static std::vector<uint8_t> compute_graph(struct ggml_context * ctx, struct ggml_cgraph * gf, int n_threads,
                                          struct ggml_threadpool ** out_pool) {
    struct ggml_threadpool_params tpp  = ggml_threadpool_params_default(n_threads);
    struct ggml_threadpool *     tp    = ggml_threadpool_new(&tpp);
    if (tp == NULL) {
        fprintf(stderr, "graph: threadpool create failed for %d threads\n", n_threads);
        exit(1);
    }

    struct ggml_cplan cplan = ggml_graph_plan(gf, n_threads, tp);
    std::vector<uint8_t> work(cplan.work_size);
    cplan.work_data = work.empty() ? NULL : work.data();

    ggml_graph_compute(gf, &cplan);

    struct ggml_tensor * out = ggml_graph_node(gf, ggml_graph_n_nodes(gf) - 1);
    std::vector<uint8_t> result(ggml_nbytes(out));
    memcpy(result.data(), out->data, result.size());

    *out_pool = tp;
    return result;
}

static void test_graph_modes(int n_threads) {
    struct ggml_init_params params = {
        /* .mem_size   = */ 256*1024*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "graph: ggml_init failed\n");
        g_failures++;
        return;
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);

    // many small parallel ops, one barrier between every pair of them
    struct ggml_tensor * cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    fill_tensor(cur, 0);
    for (int i = 0; i < 100; i++) {
        struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        fill_tensor(a, i + 1);
        cur = ggml_mul_mat(ctx, a, cur);

        struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        fill_tensor(b, i + 1001);
        cur = ggml_add(ctx, ggml_mul_mat(ctx, b, cur), cur);
    }
    ggml_build_forward_expand(gf, cur);

    struct config {
        const char * barrier;    // GGML_BARRIER ("" = unset)
        const char * fake_nodes; // GGML_BARRIER_FAKE_NODES ("" = unset)
        int          want_mode;
        int          want_groups; // 0 = depends on the host, do not check
    };
    const config configs[] = {
        { "flat", "",  GGML_BARRIER_MODE_FLAT, 0 },
        { "hier", "1", GGML_BARRIER_MODE_HIER, 1 },
        { "hier", "3", GGML_BARRIER_MODE_HIER, 3 },
        { "hier", "4", GGML_BARRIER_MODE_HIER, 4 },
        { "hier", "",  GGML_BARRIER_MODE_HIER, 0 },
        { "",     "3", GGML_BARRIER_MODE_HIER, 3 }, // default: hierarchical when > 1 node is detected
    };

    std::vector<uint8_t> ref;
    for (const auto & cfg : configs) {
        TEST_SETENV("GGML_BARRIER", cfg.barrier);
        TEST_SETENV("GGML_BARRIER_FAKE_NODES", cfg.fake_nodes);

        struct ggml_threadpool * tp = NULL;
        const std::vector<uint8_t> res = compute_graph(ctx, gf, n_threads, &tp);

        const int mode   = ggml_barrier_pool_mode(tp);
        const int groups = ggml_barrier_pool_n_groups(tp);
        printf("graph: GGML_BARRIER=%-4s fake_nodes=%-2s -> mode=%-4s groups=%d n_threads=%d bytes=%zu\n",
               cfg.barrier[0] ? cfg.barrier : "(unset)", cfg.fake_nodes[0] ? cfg.fake_nodes : "-",
               mode == GGML_BARRIER_MODE_HIER ? "hier" : "flat", groups, n_threads, res.size());

        if (mode != cfg.want_mode) {
            fprintf(stderr, "graph: FAIL: GGML_BARRIER=%s fake=%s gave mode %d, expected %d\n",
                    cfg.barrier, cfg.fake_nodes, mode, cfg.want_mode);
            g_failures++;
        }
        if (cfg.want_groups != 0 && groups != cfg.want_groups) {
            fprintf(stderr, "graph: FAIL: GGML_BARRIER=%s fake=%s gave %d groups, expected %d\n",
                    cfg.barrier, cfg.fake_nodes, groups, cfg.want_groups);
            g_failures++;
        }

        if (ref.empty()) {
            ref = res;
        } else if (res != ref) {
            fprintf(stderr, "graph: FAIL: results differ (GGML_BARRIER=%s fake=%s)\n",
                    cfg.barrier, cfg.fake_nodes);
            g_failures++;
        }

        ggml_threadpool_free(tp);
    }

    TEST_SETENV("GGML_BARRIER", "");
    TEST_SETENV("GGML_BARRIER_FAKE_NODES", "");

    ggml_free(ctx);
}

// ---------------------------------------------------------------------------------------------

int main(int argc, char ** argv) {
    int n_threads = std::min(2, (int) std::thread::hardware_concurrency());
    int n_rounds  = 20000;

    if (argc > 1) {
        n_threads = atoi(argv[1]);
    }
    if (argc > 2) {
        n_rounds = atoi(argv[2]);
    }

    std::vector<int> groups;
    for (int i = 3; i < argc; i++) {
        groups.push_back(atoi(argv[i]));
    }
    if (groups.empty()) {
        groups = { 1, 2, 4, 8 };
    }

    if (n_threads < 1 || n_threads > TEST_MAX_THREADS) {
        fprintf(stderr, "test-barrier-hier: n_threads must be 1..%d\n", TEST_MAX_THREADS);
        return 1;
    }
    if (n_rounds < 1) {
        fprintf(stderr, "test-barrier-hier: n_rounds must be >= 1\n");
        return 1;
    }

    printf("test-barrier-hier: threads=%d rounds=%d groups=", n_threads, n_rounds);
    for (int g : groups) {
        printf(" %d", g);
    }
    printf("\n");
    fflush(stdout);

    if (n_threads > 1) {
        for (int n_groups : groups) {
            char label[64];
            snprintf(label, sizeof(label), "hier/%d", n_groups);
            run_slots(label, n_threads, n_groups, n_rounds, true);
        }

        // pool larger than the graph's thread count: the barrier is built for n_threads + 2 threads
        // but only n_threads of them take part
        for (int n_groups : groups) {
            char label[64];
            snprintf(label, sizeof(label), "subset/%d", n_groups);
            run_slots(label, n_threads + 2, n_groups, std::min(n_rounds, 5000), true, n_threads);
        }

        // negative control: no barrier at all -> must be detected
        run_slots("no-barrier", n_threads, 1, std::min(n_rounds, 1000), false);
    } else {
        // single threaded: the barrier is a no-op, only check that it does not hang
        run_slots("hier/1", 1, 1, std::min(n_rounds, 1000), true);
    }

    test_graph_modes(n_threads);

    if (g_failures != 0) {
        fprintf(stderr, "test-barrier-hier: FAILED (%d)\n", g_failures);
        return 1;
    }

    printf("test-barrier-hier: OK\n");
    return 0;
}
