#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct result {
    std::vector<int32_t> ids;
    std::vector<float> weights;
    int computed = 0;
};

static bool count_node(void * p) {
    ++*(int *) p;
    return false;
}

static result run(int e, int k, int n, int threads, bool softplus, bool clamp,
        bool bias, bool scale, bool ref, bool allocated, bool expose_probs, bool norm = true) {
    ggml_context * ctx = ggml_init({2u*1024*1024, nullptr, allocated});
    GGML_ASSERT(ctx);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e, n);
    ggml_tensor * correction = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, e);
    // Make the logits an ephemeral node so the graph allocator may recycle
    // their backing storage, as it can for the model's gate matmul.
    ggml_tensor * logits = ggml_scale(ctx, input, 1.0f);
    ggml_tensor * probs = softplus ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : ggml_sigmoid(ctx, logits);
    ggml_tensor * selection = bias ? ggml_add(ctx, probs, correction) : probs;
    ggml_tensor * ids = ggml_argsort_top_k(ctx, selection, k);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, e, n), ids);
    if (norm) {
        w = ggml_reshape_2d(ctx, w, k, n);
        ggml_tensor * sum = ggml_sum_rows(ctx, w);
        sum = clamp ? ggml_clamp(ctx, sum, 6.103515625e-5f, INFINITY) : ggml_scale_bias(ctx, sum, 1.0f, 1e-20f);
        w = ggml_reshape_3d(ctx, ggml_div(ctx, w, sum), 1, k, n);
    }
    if (scale) {
        w = ggml_scale(ctx, w, 2.5f);
    }
    ggml_set_output(ids);
    ggml_set_output(w);
    if (expose_probs) {
        ggml_set_output(probs); // must force fallback
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, w);
    ggml_gallocr_t galloc = nullptr;
    if (allocated) {
        galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, graph));
    }

    std::vector<float> x(e*n), b(e);
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < e; ++j) {
            // All ties, partial ties, softplus threshold and tiny probs.
            x[t*e + j] = t % 4 == 0 ? 0.f :
                t % 4 == 1 ? float((j % 15) - 7)/2.f :
                t % 4 == 2 ? float((j % 11) - 5) - 90.f :
                float((j*17 + t*3) % 97) - 48.f;
        }
    }
    for (int j = 0; j < e; ++j) {
        b[j] = float(j % 5) * 0.125f;
    }
    memcpy(input->data, x.data(), x.size()*sizeof(float));
    if (bias) {
        memcpy(correction->data, b.data(), b.size()*sizeof(float));
    }

    result out;
    ggml_cplan plan = ggml_graph_plan(graph, threads, nullptr);
    plan.use_ref = ref;
    plan.abort_callback = count_node;
    plan.abort_callback_data = &out.computed;
    std::vector<uint8_t> work(plan.work_size, 0xa5);
    plan.work_data = work.data();
    GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
    out.ids.resize(k*n);
    for (int t = 0; t < n; ++t) {
        memcpy(out.ids.data() + t*k, (const char *) ids->data + t*ids->nb[1], k*sizeof(int32_t));
    }
    out.weights.resize(k*n);
    memcpy(out.weights.data(), w->data, out.weights.size()*sizeof(float));
    if (galloc) {
        ggml_gallocr_free(galloc);
    }
    ggml_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    const bool disabled = argc == 2 && strcmp(argv[1], "--expect-disabled") == 0;
    ggml_cpu_init();
    int cases = 0;
    for (int threads : {1, 2}) {
        for (int n : {1, 2, 7, 64}) {
            for (bool softplus : {false, true}) {
                if (softplus) {
                    const auto ref = run(8, 1, n, threads, true, false, true, true, true, true, false, false);
                    const auto got = run(8, 1, n, threads, true, false, true, true, false, true, false, false);
                    GGML_ASSERT(got.computed == ref.computed - (disabled ? 0 : 5) && got.ids == ref.ids);
                    GGML_ASSERT(memcmp(got.weights.data(), ref.weights.data(), got.weights.size()*sizeof(float)) == 0);
                    ++cases;
                }
                for (bool bias : {false, true}) {
                    for (bool scale : {false, true}) {
                        for (bool allocated : {false, true}) {
                            const int e = softplus ? 384 : 256;
                            const int k = softplus ? 6 : 8;
                            const bool clamp = !softplus;
                            const auto ref = run(e, k, n, threads, softplus, clamp, bias, scale, true, allocated, false);
                            const auto got = run(e, k, n, threads, softplus, clamp, bias, scale, false, allocated, false);
                            const int saved = disabled ? 0 : 5 + (int) softplus + (int) bias + (int) scale;
                            if (got.computed != ref.computed - saved ||
                                got.ids != ref.ids ||
                                memcmp(got.weights.data(), ref.weights.data(), got.weights.size()*sizeof(float)) != 0) {
                                fprintf(stderr, "FAIL threads=%d tokens=%d softplus=%d bias=%d scale=%d alloc=%d computed=%d/%d expected saved=%d\n",
                                        threads, n, softplus, bias, scale, allocated, got.computed, ref.computed, saved);
                                return 1;
                            }
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    // An exposed intermediate must veto the fusion.
    const auto ref = run(256, 8, 7, 2, false, true, true, true, true, true, true);
    const auto got = run(256, 8, 7, 2, false, true, true, true, false, true, true);
    GGML_ASSERT(got.computed == ref.computed && got.ids == ref.ids);
    GGML_ASSERT(memcmp(got.weights.data(), ref.weights.data(), got.weights.size()*sizeof(float)) == 0);
    printf("PASS: %d %s vs unfused bit-exact router cases, plus exposed-intermediate fallback\n",
            cases, disabled ? "disabled" : "fused");
    return 0;
}
