// SNB Q8_0 TG path: repack-at-load into Q8_0_R4 (fp32 block scales) + batch-1..4 GEMV.
//
// Task: docs/tasks/020-q8_0-tg-kernel.md.  Design note + numbers: docs/research/kernel-q8_0-tg.md.
//
// Why: on the Sandy Bridge build every fp16 -> fp32 conversion is a lookup in
// ggml_table_f32_f16[1 << 16] (256 KB == one SNB core's whole L2, docs/research/fp16-audit.md
// item 1). Q8_0 vec_dot does two of those per 32 weights, and the table evicts the weights the
// kernel is streaming. This file adds an extra buffer type that repacks Q8_0 weights once at
// load (D4) into a 4-row-interleaved layout with *fp32* scales, and a GEMV that
//   * reads 4 rows per pass (weights and the activation block are fetched once per 4 rows),
//   * never does a per-block horizontal add (one int32 lane per row),
//   * has no fp16 anywhere in the inner loop.
//
// Scope: MUL_MAT only (attention / shared expert / head / dense FFN). MUL_MAT_ID is refused on
// purpose (Q8_0 routed experts are not a D26 requirement; they keep the plain vec_dot path).
// n <= 4 columns use the GEMV, n > 4 (PP) uses a dequantize-to-fp32 fallback; see the header.
//
// Only SNB-legal code: SSE2..SSE4.1 integer (128-bit), AVX1 float. No AVX2/FMA/F16C/AVX-512.

#define GGML_COMMON_IMPL_CPP
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "traits.h"

#include "snb-q8_0.h"
#include "snb-q8_0-gemv.h"

#include <cstdlib>
#include <cstring>

#if defined(__AVX__) && !defined(__AVX2__)

namespace {

// One instance for every repacked Q8_0 weight: the layout is fully determined by (k, nrows),
// which the op carries, so no per-tensor state is needed.
class snb_q8_0_tensor_traits : public ggml::cpu::tensor_traits {
  public:
    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) override {
        if (op->op != GGML_OP_MUL_MAT || op->src[0]->type != GGML_TYPE_Q8_0) {
            return false;
        }
        const int64_t k     = op->src[0]->ne[0];
        const int64_t ncols = op->src[1]->ne[1];
        if (ncols > 4) {
            size = 0;   // PP fallback dequantizes into a stack tile
            return true;
        }
        size = (size_t) ncols * snb_q8_0_act_col_stride(k) +
               (size_t) n_threads * snb_q8_0_act_scratch_bytes(k);
        return true;
    }

    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];

        if (op->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32) {
            return false;
        }

        ggml_tensor * dst = op;   // for GGML_TENSOR_BINARY_OP_LOCALS
        GGML_TENSOR_BINARY_OP_LOCALS

        const int ith = params->ith;
        const int nth = params->nth;

        const int64_t k     = ne00;   // values per row (multiple of 32)
        const int64_t nrows = ne01;   // rows of the weight matrix
        const int64_t ncols = ne11;   // activation columns (tokens)

        GGML_ASSERT(k % SNB_Q8_0_QK == 0);
        GGML_ASSERT(ne0 == nrows && ne1 == ncols && ne2 == ne12 && ne3 == ne13);
        GGML_ASSERT(nb00 == sizeof(block_q8_0));   // ggml_type_size(Q8_0): d + 32 quants
        GGML_ASSERT(nb01 == ggml_row_size(GGML_TYPE_Q8_0, k));
        GGML_ASSERT(nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));

        const uint8_t * w          = (const uint8_t *) src0->data;
        const int64_t   ngroups    = (nrows + SNB_Q8_0_ROWS - 1) / SNB_Q8_0_ROWS;
        const int64_t   row_begin  = SNB_Q8_0_ROWS * (ngroups * ith / nth);
        const int64_t   row_end    = SNB_Q8_0_ROWS * (ngroups * (ith + 1) / nth);
        const size_t    dst_col    = nb1 / sizeof(float);
        const size_t    act_stride = snb_q8_0_act_col_stride(k);

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;

        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const float * x   = (const float *) ((const char *) src1->data + i12 * nb12);
            float *       out = (float *)       ((char *)       op->data   + i12 * nb2);

            if (ncols <= 4) {
                uint8_t * act     = (uint8_t *) params->wdata;
                uint8_t * scratch = act + (size_t) ncols * act_stride +
                                    (size_t) ith * snb_q8_0_act_scratch_bytes(k);

                for (int64_t c = ith; c < ncols; c += nth) {
                    snb_q8_0_pack_act(k, (const float *) ((const char *) x + c * nb11),
                                      act + (size_t) c * act_stride, scratch, from_float);
                }
                ggml_barrier(params->threadpool);

                const uint8_t * act_col[4] = {
                    act, act + act_stride, act + 2 * act_stride, act + 3 * act_stride,
                };
                snb_q8_0_gemv(k, nrows, (int) ncols, w, act_col, act_stride, out, dst_col,
                              row_begin, row_end);

                ggml_barrier(params->threadpool);
            } else {
                snb_q8_0_gemm_f32(k, nrows, ncols, w, x, nb11, out, dst_col, row_begin, row_end);
            }
        }

        return true;
    }
};

snb_q8_0_tensor_traits & snb_q8_0_traits() {
    static snb_q8_0_tensor_traits traits;
    return traits;
}

class snb_q8_0_extra_buffer_type : public ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (op->op != GGML_OP_MUL_MAT) {
            // GGML_OP_MUL_MAT_ID deliberately unsupported: Q8_0 experts stay on the plain path.
            return false;
        }
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];

        if (!src0->buffer || src0->buffer->buft != ggml_backend_cpu_snb_q8_0_buffer_type()) {
            return false;
        }
        if (src0->type != GGML_TYPE_Q8_0 || ggml_n_dims(src0) != 2) {
            return false;
        }
        if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float)) {
            return false;
        }
        if (op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float)) {
            return false;
        }
        if (src0->ne[0] % SNB_Q8_0_QK != 0) {
            return false;
        }
        if (src0->nb[0] != sizeof(block_q8_0) || src0->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, src0->ne[0])) {
            return false;
        }
        if (src0->ne[2] != 1 || src0->ne[3] != 1) {
            return false;
        }
        return true;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT && op->src[0]->buffer &&
            op->src[0]->buffer->buft == ggml_backend_cpu_snb_q8_0_buffer_type() &&
            op->src[0]->type == GGML_TYPE_Q8_0) {
            return &snb_q8_0_traits();
        }
        return nullptr;
    }
};

}  // namespace

static enum ggml_status ggml_backend_cpu_snb_q8_0_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    // The layout needs (k, nrows) only, so there is no per-tensor state; `extra` marks "repack".
    tensor->extra = (tensor->type == GGML_TYPE_Q8_0 && ggml_n_dims(tensor) == 2) ? &snb_q8_0_traits() : nullptr;
    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_snb_q8_0_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                        const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_UNUSED(buffer);

    if (tensor->extra != nullptr) {
        snb_q8_0_repack(tensor->ne[0], tensor->ne[1], data, tensor->data);
    } else {
        memcpy(tensor->data, data, size);
    }
}

static const char * ggml_backend_cpu_snb_q8_0_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_SNB_Q8_0";
    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_snb_q8_0_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);

    if (buffer == nullptr) {
        return nullptr;
    }

    buffer->buft              = buft;
    buffer->iface.init_tensor = ggml_backend_cpu_snb_q8_0_buffer_init_tensor;
    buffer->iface.set_tensor  = ggml_backend_cpu_snb_q8_0_buffer_set_tensor;
    buffer->iface.get_tensor  = nullptr;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}

static size_t ggml_backend_cpu_snb_q8_0_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;
    GGML_UNUSED(buft);
}

// Q8_0_R4 is 9.0 bpw instead of 8.5 bpw (+5.9% bytes) because the block scales are fp32.
static size_t ggml_backend_cpu_snb_q8_0_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);

    if (tensor->type != GGML_TYPE_Q8_0 || ggml_n_dims(tensor) != 2) {
        return ggml_nbytes(tensor);
    }
    const size_t size = snb_q8_0_tensor_bytes(tensor->ne[0], tensor->ne[1]);
    return size > ggml_nbytes(tensor) ? size : ggml_nbytes(tensor);
}

ggml_backend_buffer_type_t ggml_backend_cpu_snb_q8_0_buffer_type(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
                           /* .get_name             = */ ggml_backend_cpu_snb_q8_0_buffer_type_get_name,
                           /* .alloc_buffer         = */ ggml_backend_cpu_snb_q8_0_buffer_type_alloc_buffer,
                           /* .alloc_buffer_n       = */ nullptr,
                           /* .get_alignment        = */ ggml_backend_cpu_snb_q8_0_buffer_type_get_alignment,
                           /* .get_max_size         = */ nullptr,  // defaults to SIZE_MAX
                           /* .get_alloc_size       = */ ggml_backend_cpu_snb_q8_0_buffer_type_get_alloc_size,
                           /* .get_alloc_size_n     = */ nullptr,
                           /* .is_host              = */ nullptr,
                           },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new snb_q8_0_extra_buffer_type(),
    };

    // A/B and bisect switch: GGML_CPU_DISABLE_SNB_Q8_0=1 keeps the plain vec_dot path.
    static const bool enabled = []() {
        const char * env = getenv("GGML_CPU_DISABLE_SNB_Q8_0");
        return env == nullptr || atoi(env) != 1;
    }();

    return enabled ? &buft : nullptr;
}

#endif // __AVX__ && !__AVX2__
