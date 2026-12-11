// SNB Q8_0 path: repack-at-load into Q8_0_R4 (byte-neutral) + batch-1..4 GEMV + PP GEMM.
//
// Tasks: docs/tasks/020-q8_0-tg-kernel.md (layout, GEMV), docs/tasks/043-q8_0-pp-gemm.md (PP GEMM).
// Design notes + numbers: docs/research/kernel-q8_0-tg.md, docs/research/kernel-q8_0-pp-gemm.md.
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
// Column dispatch: n <= 4 -> GEMV, 5..16 -> the per-column loop (bit-identical to the GEMV, which
// is what keeps a speculative-decoding verification batch equal to n = 1 decode, #27/task 031),
// n >= 17 -> the 4-column PP GEMM (also bit-identical to the GEMV; see the header).
//
// Only SNB-legal code: SSE2..SSE4.1 integer (128-bit), AVX1 float. No AVX2/FMA/F16C/AVX-512.
//
// NUMA (task 040, docs/research/numa-repack-design.md): the traits describe the layout (layout_traits, repack,
// repacked_size, layout_supports_op) and read the weight through ggml_cpu_src_data, so under `--numa replicate`
// CPU_NUMA_REPL_PACKED holds a Q8_0_R4 copy per node and runs these kernels on the node's copy (numa_repl_ok).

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

// The PP GEMM dispatch starts exactly one column above the batch-invariance bound (#27/task 031): a
// speculative-decoding verification batch must give every token the bits n = 1 decode gives it.
static_assert(SNB_Q8_0_PP_GEMM_MIN_COLS == GGML_CPU_BATCH_INVARIANT_N + 1,
              "the PP GEMM must start above GGML_CPU_BATCH_INVARIANT_N");

// A repacked tensor can also be reached through a view (a view has no `extra` of its own), so the
// "is this ours" test has to follow view_src -- otherwise the plain path would read the R4 layout as
// block_q8_0 and produce silent garbage. This was a real bug: with tied embeddings the output
// projection is ggml_mul_mat() on a view of the repacked token_embd tensor.
static bool snb_q8_0_in_our_buffer(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr && t->buffer->buft == ggml_backend_cpu_snb_q8_0_buffer_type() &&
           t->type == GGML_TYPE_Q8_0;
}

static bool snb_q8_0_tensor_enabled(const ggml_tensor * tensor);

namespace {

class snb_q8_0_tensor_traits;
snb_q8_0_tensor_traits & snb_q8_0_traits();
void * snb_q8_0_traits_ptr();

}  // namespace

// runtime test: was this tensor (or the tensor it is a view of) really repacked into Q8_0_R4 -- by this buffer type or
// by a NUMA placement buffer type that holds the layout (task 040)? `extra` is only set by init_tensor, i.e. after
// allocation -- the load-time probe and test-backend-ops' --repack probe hand us a zero-sized dummy buffer and no
// `extra`, so they must not require it (that mistake silently disabled the whole path once).
static bool snb_q8_0_is_repacked(const ggml_tensor * t) {
    if (t == nullptr || t->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const ggml_tensor * base = t->view_src != nullptr ? t->view_src : t;
    return base->extra != nullptr && base->extra == snb_q8_0_traits_ptr();
}

namespace {

// One instance for every repacked Q8_0 weight: the layout is fully determined by (k, nrows),
// which the op carries, so no per-tensor state is needed.
class snb_q8_0_tensor_traits : public ggml::cpu::tensor_traits {
  public:
    // ---- layout interface (task 040) ----
    const char * layout_name() const override { return "q8_0_r4_snb"; }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
        GGML_ASSERT(t->type == GGML_TYPE_Q8_0 && data_size == ggml_nbytes(t));
        snb_q8_0_repack(t->ne[0], t->ne[1], data, t->data);
        return 0;
    }

    // byte-neutral (34 B per 32 weights); only a row count that is not a multiple of 4 pads the last group
    size_t repacked_size(const ggml_tensor * t) const override {
        const size_t size = snb_q8_0_tensor_bytes(t->ne[0], t->ne[1]);
        return size > ggml_nbytes(t) ? size : ggml_nbytes(t);
    }

    // MUL_MAT and GET_ROWS (tied embeddings) read the weight via ggml_cpu_src_data -> node-local replicas
    bool numa_repl_ok() const override { return true; }

    // the conditions of this buffer type's supports_op minus "src0 is in my buffer"
    bool layout_supports_op(const ggml_tensor * op) const override {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];
        if (src0 == nullptr || src1 == nullptr || src0->type != GGML_TYPE_Q8_0) {
            return false;
        }
        if (src0->view_src != nullptr && src0->view_offs != 0) {
            // Q8_0_R4 is group-major, so a view that starts at a row offset cannot be addressed with
            // the tensor's own nb[1] (the plain Q8_0 row size). A view at offset 0 (same rows from
            // the start) is fine; anything else is refused here and rejected loudly in compute.
            return false;
        }
        if (op->op == GGML_OP_GET_ROWS) {
            // a tied token embedding is also the output projection: GET_ROWS must keep working
            return ggml_n_dims(src0) == 2 && src1->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32;
        }
        if (op->op != GGML_OP_MUL_MAT) {
            // GGML_OP_MUL_MAT_ID deliberately unsupported: Q8_0 experts stay on the plain path.
            return false;
        }
        if (ggml_n_dims(src0) != 2) {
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

    // ---- kernels ----
    bool work_size(int n_threads, const ggml_tensor * op, size_t & size) override {
        if (op->op == GGML_OP_GET_ROWS) {
            size = 0;   // dequantizes straight into dst
            return true;
        }
        if (op->op != GGML_OP_MUL_MAT || op->src[0]->type != GGML_TYPE_Q8_0) {
            return false;
        }
        const int64_t k     = op->src[0]->ne[0];
        const int64_t ncols = op->src[1]->ne[1];
        // Activation pack (Q8_0_A4) for every column, plus one quantizer scratch per thread and,
        // for the PP GEMM (n > GGML_CPU_BATCH_INVARIANT_N), one row-tile scale scratch per thread.
        size = (size_t) ncols * snb_q8_0_act_col_stride(k) +
               (size_t) n_threads * snb_q8_0_thread_scratch_bytes(k, ncols);
        return true;
    }

    bool compute_forward(ggml_compute_params * params, ggml_tensor * op) override {
        const ggml_tensor * src0 = op->src[0];
        const ggml_tensor * src1 = op->src[1];

        if (op->op == GGML_OP_GET_ROWS) {
            // Tied embeddings: llama.cpp shares one tensor between GET_ROWS (input embedding) and
            // the output MUL_MAT, so the repacked tensor is read by both ops (see the header).
            if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            ggml_tensor * dst = op;   // for GGML_TENSOR_BINARY_OP_LOCALS
            GGML_TENSOR_BINARY_OP_LOCALS
            GGML_ASSERT(ne0 == ne00);
            GGML_ASSERT(nb00 == sizeof(block_q8_0));
            GGML_ASSERT(nb01 == ggml_row_size(GGML_TYPE_Q8_0, ne00));

            const int64_t nr = ggml_nelements(src1);
            const int     ith = params->ith;
            const int     nth = params->nth;
            for (int64_t i = ith; i < nr; i += nth) {
                const int64_t i12 = i / (ne11 * ne10);
                const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
                const int64_t i10 = (i - i12 * ne11 * ne10 - i11 * ne10);
                const int64_t row = *(const int32_t *) ((const char *) src1->data + i10 * nb10 + i11 * nb11 + i12 * nb12);
                GGML_ASSERT(row >= 0 && row < ne01);
                snb_q8_0_dequant_row(ne00, (const uint8_t *) ggml_cpu_src_data(params, src0), row,
                                     (float *) ((char *) op->data + i10 * nb1 + i11 * nb2 + i12 * nb3));
            }
            return true;
        }
        if (op->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32) {
            // A repacked tensor can only be read by the kernels in this file: if some other op reaches
            // it, the plain path would read the R4 layout as block_q8_0 (silent garbage). Fail loudly.
            if (snb_q8_0_is_repacked(op->src[0])) {
                GGML_ABORT("[snb-q8-0] op %s on repacked tensor %s (src0 %s, src1 %s, dst %s) is not handled",
                           ggml_op_name(op->op), src0->name, ggml_type_name(src0->type),
                           ggml_type_name(src1->type), ggml_type_name(op->type));
            }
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
        if (src0->view_src != nullptr && src0->view_offs != 0) {
            GGML_ABORT("[snb-q8-0] MUL_MAT on a row view of a repacked tensor (view_offs=%zu, %s) is not supported",
                       src0->view_offs, src0->name);
        }
        GGML_ASSERT(ne0 == nrows && ne1 == ncols && ne2 == ne12 && ne3 == ne13);
        GGML_ASSERT(nb00 == sizeof(block_q8_0));   // ggml_type_size(Q8_0): d + 32 quants
        GGML_ASSERT(nb01 == ggml_row_size(GGML_TYPE_Q8_0, k));
        GGML_ASSERT(nb10 == sizeof(float));
        GGML_ASSERT(nb0 == sizeof(float));

        // the node's replica under --numa replicate (CPU_NUMA_REPL_PACKED, task 040), else src0->data
        const uint8_t * w          = (const uint8_t *) ggml_cpu_src_data(params, src0);
        const int64_t   ngroups    = (nrows + SNB_Q8_0_ROWS - 1) / SNB_Q8_0_ROWS;
        const int64_t   row_begin  = SNB_Q8_0_ROWS * (ngroups * ith / nth);
        const int64_t   row_end    = SNB_Q8_0_ROWS * (ngroups * (ith + 1) / nth);
        const size_t    dst_col    = nb1 / sizeof(float);
        const size_t    act_stride = snb_q8_0_act_col_stride(k);

        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const float * x   = (const float *) ((const char *) src1->data + i13 * nb13 + i12 * nb12);
            float *       out = (float *)       ((char *)       op->data   + i13 * nb3  + i12 * nb2);

            uint8_t * act     = (uint8_t *) params->wdata;
            uint8_t * scratch = act + (size_t) ncols * act_stride +
                                (size_t) ith * snb_q8_0_thread_scratch_bytes(k, ncols);
            // the PP GEMM's row-tile scale scratch sits behind this thread's quantizer scratch
            float * dscale = (float *) (scratch + snb_q8_0_act_scratch_bytes(k));

            for (int64_t c = ith; c < ncols; c += nth) {
                snb_q8_0_pack_act(k, (const float *) ((const char *) x + c * nb11),
                                  act + (size_t) c * act_stride, scratch, from_float);
            }
            ggml_barrier(params->threadpool);

            if (ncols <= 4) {
                snb_q8_0_gemv(k, nrows, (int) ncols, w, act, act_stride, out, dst_col,
                              row_begin, row_end);
            } else if (ncols < SNB_Q8_0_PP_GEMM_MIN_COLS || !snb_q8_0_gemm_enabled()) {
                // 5..16 columns stay on the per-column path: a speculative-decoding verification
                // batch must be bit-identical to n = 1 decode (#27/task 031, protocol item 6b). It is
                // also the A/B switch (GGML_CPU_SNB_Q8_0_GEMM=0) for the PP GEMM on the target.
                snb_q8_0_gemm_q8(k, nrows, ncols, w, act, act_stride, out, dst_col,
                                 row_begin, row_end);
            } else {
                // PP: 4 columns per pass, the ncols % 4 tail on the per-column path above - same
                // int8 arithmetic and the same fp32 summation order, so every column of the GEMM
                // output is bit-identical to what that path gives it.
                snb_q8_0_gemm_r4(k, nrows, ncols, w, act, act_stride, out, dst_col,
                                 row_begin, row_end, dscale);
            }

            ggml_barrier(params->threadpool);
        }
        }

        return true;
    }
};

snb_q8_0_tensor_traits & snb_q8_0_traits() {
    static snb_q8_0_tensor_traits traits;
    return traits;
}

// the address init_tensor stores in `extra` (as void *, via the base class pointer like every extra buffer type)
void * snb_q8_0_traits_ptr() {
    return (void *) static_cast<ggml::cpu::tensor_traits *>(&snb_q8_0_traits());
}

class snb_q8_0_extra_buffer_type : public ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        // task 040 removed #32's guard that stepped aside under --numa replicate: CPU_NUMA_REPL_PACKED is offered
        // before this buffer type and holds Q8_0_R4 replicas; weights it does not take (size cap) land here, x1
        if (!snb_q8_0_in_our_buffer(op->src[0])) {
            return false;
        }
        return snb_q8_0_traits().layout_supports_op(op);
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        // only for tensors this buffer type actually repacked (`extra` set in init_tensor)
        if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_GET_ROWS) && snb_q8_0_in_our_buffer(op->src[0]) &&
            snb_q8_0_is_repacked(op->src[0])) {
            return &snb_q8_0_traits();
        }
        return nullptr;
    }

    // task 040: the layout init_tensor installs, for the NUMA placement buffer types
    ggml::cpu::tensor_traits * layout_traits(const struct ggml_tensor * t) override {
        return snb_q8_0_tensor_enabled(t) ? &snb_q8_0_traits() : nullptr;
    }
};

}  // namespace

static bool snb_q8_0_tensor_enabled(const ggml_tensor * tensor) {
    if (tensor->type != GGML_TYPE_Q8_0 || ggml_n_dims(tensor) != 2) {
        return false;
    }
    // debugging aid: GGML_CPU_SNB_Q8_0_SKIP=<substring> leaves matching tensors on the plain path
    static const char * skip = getenv("GGML_CPU_SNB_Q8_0_SKIP");
    if (skip != nullptr && skip[0] != '\0') {
        // plain substring search: strstr() from the MSVC CRT drags a tzcnt helper into the DLL, and
        // tzcnt (rep bsf) is not an SNB instruction class we want to add for a debug switch
        for (const char * h = tensor->name; h[0] != '\0'; ++h) {
            const char * a = h;
            const char * b = skip;
            while (b[0] != '\0' && a[0] == b[0]) {
                ++a;
                ++b;
            }
            if (b[0] == '\0') {
                return false;
            }
        }
    }
    return true;
}

static enum ggml_status ggml_backend_cpu_snb_q8_0_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    // The layout needs (k, nrows) only, so there is no per-tensor state; `extra` marks "repack".
    tensor->extra = snb_q8_0_tensor_enabled(tensor) ? snb_q8_0_traits_ptr() : nullptr;

    static const char * trace = getenv("GGML_CPU_SNB_Q8_0_TRACE");
    if (trace != nullptr) {
        GGML_LOG_INFO("[snb-q8-0] %-40s %s ne=[%lld, %lld] bytes=%zu -> %zu %s\n", tensor->name,
                      ggml_type_name(tensor->type), (long long) tensor->ne[0], (long long) tensor->ne[1],
                      ggml_nbytes(tensor), ggml_backend_buft_get_alloc_size(buffer->buft, tensor),
                      tensor->extra ? "repacked" : "plain copy");
    }
    GGML_UNUSED(buffer);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cpu_snb_q8_0_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                        const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_UNUSED(buffer);

    if (tensor->extra != nullptr) {
        snb_q8_0_traits().repack(tensor, data, size);

        // debug: check the repack against the bytes the loader just gave us (first 4 rows)
        static const char * trace = getenv("GGML_CPU_SNB_Q8_0_TRACE");
        if (trace != nullptr) {
            const int64_t k     = tensor->ne[0];
            const int64_t nb    = k / SNB_Q8_0_QK;
            const size_t  srow  = (size_t) nb * 34;
            int64_t nbad       = 0;
            float * row        = new float[(size_t) k];
            const int64_t nchk = tensor->ne[1] < 4 ? tensor->ne[1] : 4;
            for (int64_t r = 0; r < nchk; ++r) {
                snb_q8_0_dequant_row(k, (const uint8_t *) tensor->data, r, row);
                const uint8_t * src = (const uint8_t *) data + (size_t) r * srow;
                for (int64_t b = 0; b < nb; ++b) {
                    uint16_t h;
                    memcpy(&h, src + 34 * b, 2);
                    float dt[4];
                    _mm_storeu_ps(dt, ggml_snb_f16_to_f32_x4(&h));
                    const float d = dt[0];
                    for (int j = 0; j < 32; ++j) {
                        const float w = (float) (int8_t) src[34 * b + 2 + j] * d;
                        if (row[(size_t) (32 * b + j)] != w) {
                            nbad++;
                        }
                    }
                }
            }
            GGML_LOG_INFO("[snb-q8-0] set %-32s k=%lld rows=%lld self-check: %s (%lld mismatches)%s", tensor->name,
                          (long long) k, (long long) tensor->ne[1], nbad == 0 ? "OK" : "MISMATCH",
                          (long long) nbad, "\n");
        }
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
    return snb_q8_0_traits().repacked_size(tensor);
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
