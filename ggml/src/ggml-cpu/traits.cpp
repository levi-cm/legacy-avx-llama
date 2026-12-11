#include "traits.h"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"

namespace ggml::cpu {
tensor_traits::~tensor_traits() {}

extra_buffer_type::~extra_buffer_type() {}
}  // namespace ggml::cpu

bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->compute_forward(params, op)) {
                if (ggml_cpu_kernel_trace_on && params->ith == 0) {
                    ggml_cpu_kernel_trace(extra, tensor_traits, op);
                }
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->work_size(n_threads, op, *size)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_compute_forward_mmid_glu(const struct ggml_compute_params * params, const struct ggml_tensor * gate,
                                             const struct ggml_tensor * up, struct ggml_tensor * glu) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra = (ggml::cpu::extra_buffer_type *) extra->context;
            auto traits_g  = buf_extra->get_tensor_traits(gate);
            // both weights must be handled by the same traits (same layout and kernel)
            if (traits_g && traits_g == buf_extra->get_tensor_traits(up) &&
                traits_g->compute_forward_mmid_glu(params, gate, up, glu)) {
                if (ggml_cpu_kernel_trace_on && params->ith == 0) {
                    ggml_cpu_kernel_trace(extra, traits_g, glu);
                }
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_norm_pack(const struct ggml_tensor * op, struct ggml_cpu_r4_pack * pack) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra = (ggml::cpu::extra_buffer_type *) extra->context;
            auto traits = buf_extra->get_tensor_traits(op);
            if (traits) {
                return traits->norm_pack(op, *pack);
            }
        }
    }
    return false;
}
