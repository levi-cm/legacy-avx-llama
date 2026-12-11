#pragma once
#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

// return true if op part of extra "accelerator"
bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op);
bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size);
// fused GLU(MUL_MAT_ID(w_gate, x, ids), MUL_MAT_ID(w_up, x, ids)) (task 022): true if an extra buffer type computed glu
// (gate and up are then not written); false = not handled, nothing touched, the caller runs the three nodes
bool ggml_cpu_extra_compute_forward_mmid_glu(const struct ggml_compute_params * params, const struct ggml_tensor * gate,
                                             const struct ggml_tensor * up, struct ggml_tensor * glu);

#ifdef __cplusplus
}

namespace ggml::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) = 0;

    // optional fused GLU(MUL_MAT_ID(gate), MUL_MAT_ID(up)) for weights that share these traits (task 022).
    // Must decide from the tensors alone (every thread calls it and all must agree) and touch nothing when it returns false.
    virtual bool compute_forward_mmid_glu(const struct ggml_compute_params * params, const struct ggml_tensor * gate,
                                          const struct ggml_tensor * up, struct ggml_tensor * glu) {
        (void) params; (void) gate; (void) up; (void) glu;
        return false;
    }
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct ggml_tensor * op)                   = 0;
};
}  // namespace ggml::cpu

// implemented in ggml-cpu.cpp.
std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types();

#endif
