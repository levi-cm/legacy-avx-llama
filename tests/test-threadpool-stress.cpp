// Reuse a single pool as graphs shrink, grow, abort and retry. --short is the ISA-oracle run.
#include "ggml.h"
#include "ggml-barrier.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    GGML_ASSERT(_putenv_s(name, value) == 0);
#else
    GGML_ASSERT(setenv(name, value, 1) == 0);
#endif
}

static ggml_tensor * input(ggml_context * ctx, ggml_type type, int width, int rows, int heads, std::mt19937 & rng) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, width, rows, heads);
    std::vector<float> data(ggml_nelements(t));
    for (float & v : data) {
        v = (int(rng() % 129) - 64) / 64.0f;
    }
    if (type == GGML_TYPE_Q8_0) {
        ggml_quantize_chunk(type, data.data(), t->data, 0, rows * heads, width, nullptr);
    } else {
        memcpy(t->data, data.data(), ggml_nbytes(t));
    }
    return t;
}

static ggml_cgraph * make_graph(ggml_context * ctx, int round) {
    std::mt19937 rng(8500 + round);
    ggml_tensor * x;
    if (round % 3 == 0) {
        // Small batch bypasses tinyBLAS. With two threads there are >= 8 tiles to claim.
        auto * w = input(ctx, GGML_TYPE_F32, 32, 145 + rng() % 32, 1, rng);
        auto * a = input(ctx, GGML_TYPE_F32, 32, 7, 1, rng);
        x = ggml_mul_mat(ctx, w, a);
    } else {
        // F32 claims query rows via chunk_add. Q8_0 writes and merges 3 fixed KV partials,
        // keeping the order of the floating-point reduction identical at every thread count.
        const ggml_type type = round % 3 == 1 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
        const int rows = 35 + rng() % 16;
        auto * q = input(ctx, GGML_TYPE_F32, 32, 1, 12, rng);
        auto * k = input(ctx, type, 32, rows, 1, rng);
        auto * v = input(ctx, type, 32, rows, 1, rng);
        x = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 0.125f, 0.0f, 0.0f);
    }
    auto * w = input(ctx, GGML_TYPE_F32, int(x->ne[0]), 1, 1, rng);
    x = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-5f), w);
    const int depth = 2 + rng() % 6;
    for (int i = 0; i < depth; ++i) {
        switch (rng() % 3) {
            case 0: x = ggml_add(ctx, x, w); break;
            case 1: x = ggml_scale(ctx, x, -0.75f); break;
            case 2: x = ggml_tanh(ctx, x); break;
        }
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    GGML_ASSERT(ggml_graph_node(graph, 1)->op == GGML_OP_RMS_NORM && ggml_graph_node(graph, 2)->op == GGML_OP_MUL);
    return graph;
}

struct progress {
    int calls;
    int stop_after;
};

static bool after_op(void * data) {
    auto * p = static_cast<progress *>(data);
    return ++p->calls == p->stop_after;
}

static void run(ggml_cgraph * graph, ggml_threadpool * pool, int threads, int stop_after = 0) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * t = ggml_graph_node(graph, i);
        memset(t->data, 0xff, ggml_nbytes(t)); // NaN, including previously verified outputs
    }
    auto plan = ggml_graph_plan(graph, threads, pool);
    GGML_ASSERT(plan.n_threads == threads);
    std::vector<uint8_t> work(plan.work_size, 0xff);
    plan.work_data = work.data();
    progress p = {0, stop_after};
    plan.abort_callback = after_op;
    plan.abort_callback_data = &p;
    const auto status = ggml_graph_compute(graph, &plan);
    GGML_ASSERT(status == (stop_after ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS));
    // RMS_NORM + MUL must have consumed two graph nodes with just one callback.
    GGML_ASSERT(p.calls == (stop_after ? stop_after : ggml_graph_n_nodes(graph) - 1));
}

static std::vector<float> snapshot(ggml_tensor * t) {
    auto * data = static_cast<const float *>(t->data);
    std::vector<float> result(data, data + ggml_nelements(t));
    for (float v : result) {
        GGML_ASSERT(std::isfinite(v));
    }
    return result;
}

static void check(ggml_tensor * t, const std::vector<float> & expected, int round, int threads, int groups) {
    const float * data = static_cast<const float *>(t->data);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (memcmp(data + i, &expected[i], sizeof(float)) != 0) {
            fprintf(stderr, "%s round=%d threads=%d groups=%d index=%zu got=%g expected=%g\n",
                    ggml_op_name(t->op), round, threads, groups, i, data[i], expected[i]);
            exit(1);
        }
    }
}

static void exercise(ggml_threadpool * reference, int capacity, int groups, int rounds) {
    set_env("GGML_BARRIER", groups == 0 ? "flat" : "hier");
    set_env("GGML_BARRIER_FAKE_NODES", std::to_string(std::max(groups, 1)).c_str());
    auto params = ggml_threadpool_params_default(capacity);
    params.poll = groups == 1 || groups == 4 ? 0 : 1; // exercise both sleep and poll publication
    params.paused = params.poll == 0;
    auto * pool = ggml_threadpool_new(&params);
    GGML_ASSERT(ggml_barrier_pool_mode(pool) == (groups == 0 ? GGML_BARRIER_MODE_FLAT : GGML_BARRIER_MODE_HIER));
    GGML_ASSERT(ggml_barrier_pool_n_groups(pool) == std::max(groups, 1));

    for (int round = 0; round < rounds; ++round) {
        auto * ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
        auto * graph = make_graph(ctx, round);
        run(graph, reference, 1);
        const int count = ggml_graph_n_nodes(graph);
        std::vector<std::vector<float>> expected(count);
        for (int i = 0; i < count; ++i) {
            if (i != 1) { // the intermediate of RMS_NORM + MUL can be elided
                expected[i] = snapshot(ggml_graph_node(graph, i));
            }
        }

        const int subset = 1 + (round / 2) % (capacity - 1);
        const int threads = round % 2 == 0 ? capacity : subset;
        if (round % 8 == 0) {
            // End a full-size graph, shrink to one worker for two consecutive graphs, then
            // return to the same full size. The last callback must abort even at graph end.
            run(graph, pool, capacity, count - 1);
            check(ggml_graph_node(graph, count - 1), expected.back(), round, capacity, groups);
            run(graph, pool, 1);
            run(graph, pool, 1);
            check(ggml_graph_node(graph, count - 1), expected.back(), round, 1, groups);
        }
        if (round % 4 < 2) {
            run(graph, pool, threads, 2);
            check(ggml_graph_node(graph, 0), expected[0], round, threads, groups);
            check(ggml_graph_node(graph, 2), expected[2], round, threads, groups);
            for (int i = 3; i < count; ++i) {
                auto * t = ggml_graph_node(graph, i);
                const auto * bytes = static_cast<const uint8_t *>(t->data);
                GGML_ASSERT(std::all_of(bytes, bytes + ggml_nbytes(t), [](uint8_t b) { return b == 0xff; }));
            }
        }
        run(graph, pool, threads);
        for (int i = 0; i < count; ++i) {
            if (!expected[i].empty()) {
                check(ggml_graph_node(graph, i), expected[i], round, threads, groups);
            }
        }
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
    printf("%s groups=%d capacity=%d rounds=%d bit-identical\n",
           groups == 0 ? "flat" : "hier", std::max(groups, 1), capacity, rounds);
}

int main(int argc, char ** argv) {
    const bool short_run = argc == 2 && strcmp(argv[1], "--short") == 0;
    if (argc != 1 && !short_run) {
        fprintf(stderr, "usage: test-threadpool-stress [--short]\n");
        return 2;
    }
    int capacity = 2;
    if (const char * env = getenv("GGML_THREADPOOL_STRESS_THREADS")) {
        char * end;
        const long value = strtol(env, &end, 10);
        if (*end || value < 2 || value > 64) {
            fprintf(stderr, "GGML_THREADPOOL_STRESS_THREADS must be 2..64\n");
            return 2;
        }
        capacity = int(value);
    }
    set_env("GGML_CPU_DISABLE_FUSION", "0");
    set_env("GGML_FA_HC_CHUNKS", "3");
    ggml_cpu_init();
    auto params = ggml_threadpool_params_default(1);
    auto * reference = ggml_threadpool_new(&params);
    for (int groups : {0, 1, 2, 4}) {
        exercise(reference, capacity, groups, short_run ? 8 : capacity > 2 ? 12 : 64);
    }
    ggml_threadpool_free(reference);
    return 0;
}
