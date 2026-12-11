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
bool ggml_cpu_extra_norm_pack(const struct ggml_tensor * op, struct ggml_cpu_r4_pack * pack);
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

    // Opt in only for layouts with a row-local activation pack.
    virtual bool norm_pack(const struct ggml_tensor * op, struct ggml_cpu_r4_pack & pack) const {
        (void) op; (void) pack;
        return false;
    }

    // optional fused GLU(MUL_MAT_ID(gate), MUL_MAT_ID(up)) for weights that share these traits (task 022).
    // Must decide from the tensors alone (every thread calls it and all must agree) and touch nothing when it returns false.
    virtual bool compute_forward_mmid_glu(const struct ggml_compute_params * params, const struct ggml_tensor * gate,
                                          const struct ggml_tensor * up, struct ggml_tensor * glu) {
        (void) params; (void) gate; (void) up; (void) glu;
        return false;
    }

    // ---- repacked-layout interface (task 040, docs/research/numa-repack-design.md) ----------------------------------
    // Traits that describe a repacked weight layout implement these so that the NUMA placement buffer types
    // (CPU_NUMA_REPL_PACKED: one copy per node, CPU_NUMA_SHARD: node row ranges of every expert) can hold weights in
    // that layout and still run these traits' kernels. A layout whose kernels are not NUMA-aware keeps the defaults:
    // its weights then stay x1 in the layout's own buffer type (the pre-040 "either kernel or placement" behaviour).

    // name of the layout for logs / introspection (e.g. "mxfp4_r4_snb")
    virtual const char * layout_name() const { return "repacked"; }

    // repack a whole tensor from the standard GGUF layout (`data`, ggml_nbytes(t) bytes) into t->data; 0 = ok
    virtual int repack(struct ggml_tensor * t, const void * data, size_t data_size) {
        (void) t; (void) data; (void) data_size;
        return -1;
    }

    // bytes the repacked layout of t occupies (>= ggml_nbytes(t), e.g. rows padded to the interleave)
    virtual size_t repacked_size(const struct ggml_tensor * t) const { return ggml_nbytes(t); }

    // can `op` run with op->src[0] stored in this layout? Same conditions as the layout's own buffer type's
    // supports_op, minus the "src[0] is in my buffer" test (the placement buffer types ask this for their tensors)
    virtual bool layout_supports_op(const struct ggml_tensor * op) const {
        (void) op;
        return false;
    }

    // true if every kernel of these traits that reads src[0] (MUL_MAT, GET_ROWS, ...) takes the weight base from
    // ggml_cpu_src_data(params, src0) (MUL_MAT_ID: ggml_cpu_mmid_expert_data), so a byte-identical per-node replica
    // of the repacked bytes is read node-locally. Then CPU_NUMA_REPL_PACKED may hold these weights.
    virtual bool numa_repl_ok() const { return false; }

    // task 032: true if every MUL_MAT_ID path of these traits (incl. compute_forward_mmid_glu) splits rows with
    // ggml_cpu_mmid_work_init and reads experts via ggml_cpu_mmid_expert_data, and the repacked layout keeps rows
    // [r0, r1) at bytes [r0 * nb01, r1 * nb01) of each expert for r0, r1 multiples of GGML_NUMA_SHARD_ROW_ALIGN.
    // Only then may a CPU_NUMA_SHARD buffer hold such weights in the repacked layout (else they stay x1 in CPU_REPACK).
    virtual bool numa_shard_ok() const { return false; }
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct ggml_tensor * op)                   = 0;

    // task 040: for a buffer type that stores weights in a repacked layout, the traits its init_tensor would install
    // for weight t (nullptr = t would be stored in the standard layout, or this buffer type does not repack). Must
    // depend on t alone (type, shape, name), like init_tensor. The NUMA placement buffer types use it to find a
    // weight's layout (ggml_cpu_layout_traits in numa-repl.cpp).
    virtual tensor_traits * layout_traits(const struct ggml_tensor * t) {
        (void) t;
        return nullptr;
    }
};
}  // namespace ggml::cpu

// implemented in ggml-cpu.cpp.
std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types();

// task 040 (numa-repl.cpp): the NUMA placement buffer types (CPU_NUMA_REPL, CPU_NUMA_REPL_PACKED, CPU_NUMA_SHARD)
bool ggml_cpu_is_numa_buft(ggml_backend_buffer_type_t buft);
// the repacked layout weight t gets: layout_traits(t) of the first non-NUMA extra buffer type that has one (nullptr =
// standard layout). The placement buffer types use exactly this rule in their probe, init_tensor and get_alloc_size.
ggml::cpu::tensor_traits * ggml_cpu_layout_traits(const struct ggml_tensor * t);
// GGML_NUMA_TRACE=1: count which extra buffer type / layout ran which op (printed at exit), see traits.cpp
extern int ggml_cpu_kernel_trace_on;
void ggml_cpu_kernel_trace(ggml_backend_buffer_type_t buft, const ggml::cpu::tensor_traits * traits, const struct ggml_tensor * op);

#endif
