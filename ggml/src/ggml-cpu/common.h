#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64

// Bound the per-thread sparse mask list to 256 KiB (GLM-5.3 uses 2048 entries).
#define GGML_FA_COLS_MAX 65536

// Flash-attention decode on a Q8_0 K/V cache with heads as columns (task 026): at most this many
// query heads that share a K/V row, and this many query rows (decode streams), are processed
// together. See ggml_compute_forward_flash_attn_ext_q8_0_hc in ops.cpp.
#define GGML_FA_HC_MAX_Q     4
#define GGML_FA_HC_MAX_HEADS 8
// heads per KQ pass: the KQ dot keeps one float accumulator per head, and 5+ of them spill the
// SNB register file (4: 5.8 MAC/cycle, 8: 4.4 MAC/cycle by uiCA/llvm-mca, see the task 026 PR)
#define GGML_FA_HC_KQ_HEADS  4
// Visible V rows accumulated together between online-softmax rescales.
#define GGML_FA_HC_V_KEYS    4

// KV rows per chunk of that path (task 041). A work unit is (batch, KV head, head block, KV chunk):
// the KV range is split over threads instead of the head block, so the head block stays at the
// register/L1 budget with any thread count and every shared K/V row is read once per head block.
//
// The chunk grid is ABSOLUTE - chunk c covers rows [c*GGML_FA_HC_KV_CHUNK_ROWS, (c+1)*...) and neither
// the KV length nor the query-row count enters - because that is what keeps the batch-invariance
// contract of task 027/031: a speculative verification batch has a *longer* K/V tensor than the
// n = 1 reference it is compared with, so a partition that moved with the KV length would sum the
// same rows in a different order. Extra rows of the batch land in trailing chunks that are fully
// masked for the row in question, and a merged chunk with S == 0 is skipped, so the merge sequence
// of a row is the one the reference run has. 512 rows keeps the partial buffers small: per (unit,
// chunk, state) the merge writes and reads GGML_FA_HC_PARTIAL_HDR+DV floats, i.e. at h = 8, 64 q
// heads and DV = 512 the partial traffic is +2.9 % written and +2.9 % read on top of the KV row
// traffic of one layer (task 041 PR, bytes model).
#define GGML_FA_HC_KV_CHUNK_ROWS 512

// Floats per (unit, chunk, query row, head) partial: M, S, then the VKQ accumulator, whose start is
// kept 32-byte aligned (the merge loop is one 256-bit load and one 256-bit store per 8 floats).
#define GGML_FA_HC_PARTIAL_HDR 8

// Heads per pass of the heads-as-columns path: the largest block that fits the register/L1 budget of
// n_q query rows (the accumulators are n_q*n_h*DV floats). The thread count does NOT enter - the KV
// range is split instead (task 041). 0 = use the per-head path (no shared rows, or DV too large).
static inline int ggml_fa_q8_0_hc_heads(int64_t rk2, int n_q, int64_t DV) {
    if (rk2 < 2) {
        return 0;
    }

    int h_blk = (int) MIN(rk2, (int64_t) GGML_FA_HC_MAX_HEADS);

    // the accumulators are n_q*h_blk*DV floats: keep them within about half of the 32 KB L1
    while (h_blk > 1 && (int64_t) h_blk*n_q*DV > 4096) {
        h_blk >>= 1;
    }

    return h_blk > 1 ? h_blk : 0;
}

// number of (batch, KV head, head block) units of that path, i.e. of independent KV row walks
static inline int64_t ggml_fa_q8_0_hc_units(int64_t rk2, int64_t n_groups, int h_blk) {
    return n_groups*((rk2 + h_blk - 1)/h_blk);
}

// The most units this shape can have: the head block at the 1-query-row L1 budget, which is the
// largest block ggml_fa_q8_0_hc_heads() ever returns. Deliberately NOT the h_blk the kernel uses -
// that one shrinks with n_q, and the KV split has to stay a function of the thread count and the
// shape only (batch invariance, task 027/031).
static inline int64_t ggml_fa_q8_0_hc_max_units(int64_t rk2, int64_t n_groups, int64_t DV) {
    const int h_max = ggml_fa_q8_0_hc_heads(rk2, 1, DV);
    return h_max > 0 ? ggml_fa_q8_0_hc_units(rk2, n_groups, h_max) : 0;
}

// Rows per KV chunk. The split is only taken when the head blocks do not already give every thread
// a unit of its own (max_units < nth); otherwise one chunk covers the range, which is the
// single-pass accumulation bit for bit and leaves the pre-041 numerics alone. When it is taken, the
// grid is absolute (see the GGML_FA_HC_KV_CHUNK_ROWS note above) and the thread count only decides
// how many chunks run at once.
//
// GGML_FA_HC_CHUNKS=<k> forces k chunks of ceil(n_kv/k) rows - that partition does depend on the KV
// length, so a comparison has to run both sides with the same value; it is the test hook that makes
// the merge reachable with 1-2 threads (D29). The work-buffer sizing in ggml_graph_plan and the
// kernel both call these, so the env var has to stay constant for a context's lifetime.
static inline int64_t ggml_fa_q8_0_hc_kv_chunk_rows(int64_t n_kv_cols, int64_t max_units, int nth) {
    const char * env = getenv("GGML_FA_HC_CHUNKS");
    const long long forced = env != NULL ? atoll(env) : 0;

    if (forced > 0 && n_kv_cols > 0) {
        const int64_t rows = (n_kv_cols + (int64_t) forced - 1)/(int64_t) forced;
        return rows > 0 ? rows : 1;
    }

    if (max_units >= nth) {
        return n_kv_cols > 0 ? n_kv_cols : 1;
    }

    return GGML_FA_HC_KV_CHUNK_ROWS;
}

static inline int64_t ggml_fa_q8_0_hc_kv_chunks(int64_t n_kv_cols, int64_t chunk_rows) {
    const int64_t n_chunks = (n_kv_cols + chunk_rows - 1)/chunk_rows;
    return n_chunks < 1 ? 1 : n_chunks;
}

// Per-thread work buffer of that path, in bytes: n_q*n_h VKQ accumulators of DV floats, the same
// number of quantized Q rows and their fp32 block scales, one K row and up to four V rows of block
// scales. ggml_compute_forward_flash_attn_ext_q8_0_hc in ops.cpp lays its scratch out the same way.
static inline size_t ggml_fa_q8_0_hc_thread_size(int64_t nb_k, int64_t nb_v, int64_t n_q, int64_t n_h, bool shared_q) {
    const int64_t n_state  = n_q*n_h;
    const int64_t n_floats = n_state*(nb_v*32) + nb_k + GGML_FA_HC_V_KEYS*nb_v;
    const size_t q_bytes   = shared_q ? 0 : n_state*nb_k*(sizeof(float) + ggml_type_size(GGML_TYPE_Q8_0));
    // + 2*32: the VKQ accumulators are 32-byte aligned (one load instead of a 128-bit load plus an
    // insert per accumulator), the Q pack follows at a 16-byte boundary
    return sizeof(float)*n_floats + q_bytes + 2*32;
}

// Planner and kernel must agree on when the mask is common to all heads.
static inline int32_t ggml_fa_sparse_cols_cap(const struct ggml_tensor * dst, int64_t n_kv_cols) {
    const struct ggml_tensor * mask = dst->src[3];
    const int32_t hint = ggml_get_op_params_i32(dst, 4);
    return mask && mask->ne[2] == 1 && ggml_get_op_params_f32(dst, 1) == 0.0f &&
           !ggml_flash_attn_ext_has_bias(dst) &&
           hint > 0 && hint <= GGML_FA_COLS_MAX && hint < n_kv_cols && n_kv_cols <= INT32_MAX ? hint : 0;
}

struct ggml_fa_hc_scratch {
    size_t thread_size;
    size_t partials_off;
    size_t setup_off;   // align the absolute address up to 64 B here
    size_t cols_stride; // [count, columns relative to chunk start], one slot per mask row/chunk
    size_t q_stride;    // [scales, padding, Q8_0 blocks], one slot per head block, or 0
    size_t qp_off;      // Q8_0 blocks within a Q slot
    size_t size;
};

static inline struct ggml_fa_hc_scratch ggml_fa_q8_0_hc_scratch(
        int64_t nb_k, int64_t nb_v, int64_t n_q, int64_t n_h, int64_t n_units, int64_t n_chunks,
        int nth, int64_t n_lists, int32_t col_cap) {
    struct ggml_fa_hc_scratch s;
    const bool shared_q = n_lists > 0 && n_chunks > 1;
    s.thread_size  = ggml_fa_q8_0_hc_thread_size(nb_k, nb_v, n_q, n_h, shared_q);
    s.partials_off = (nth*s.thread_size + 31) & ~(size_t) 31;
    // Partials layout: [unit][chunk][state][M, S, pad, VKQ[DV]] floats.
    s.setup_off = s.partials_off + sizeof(float)*n_units*n_chunks*n_q*n_h*(GGML_FA_HC_PARTIAL_HDR + nb_v*32);
    s.cols_stride = n_lists > 0 ? (sizeof(int32_t)*(1 + col_cap) + 63) & ~(size_t) 63 : 0;
    s.qp_off = (sizeof(float)*n_h*nb_k + 15) & ~(size_t) 15;
    s.q_stride = shared_q ? (s.qp_off + n_h*nb_k*ggml_type_size(GGML_TYPE_Q8_0) + 63) & ~(size_t) 63 : 0;
    s.size = s.setup_off + (n_lists > 0 ? 63 + n_lists*s.cols_stride + n_units*s.q_stride : 0);
    return s;
}

#ifdef __cplusplus

#include <cstdlib>
#include <utility>

// convenience functions/macros for use in template calls
// note: these won't be required after the 'traits' lookup table is used.
static inline ggml_fp16_t f32_to_f16(float x) {
    return GGML_CPU_FP32_TO_FP16(x);
}

static inline float f16_to_f32(ggml_fp16_t x) {
    return GGML_CPU_FP16_TO_FP32(x);
}

static inline ggml_bf16_t f32_to_bf16(float x) {
    return GGML_FP32_TO_BF16(x);
}

static inline float bf16_to_f32(ggml_bf16_t x) {
    return GGML_BF16_TO_FP32(x);
}

static inline float i32_to_f32(int32_t x) {
    return x;
}

static inline int32_t f32_to_i32(float x) {
    return x;
}

static inline float f32_to_f32(float x) {
    return x;
}

static inline float f8_e4m3_to_f32(ggml_fp8_e4m3_t x) {
    return ggml_f8_e4m3_to_fp32(x.bits);
}

static inline ggml_fp8_e4m3_t f32_to_f8_e4m3(float x) {
    return { ggml_fp32_to_f8_e4m3(x) };
}

// TODO - merge this into the traits table, after using row-based conversions
template <class T>
struct type_conversion_table;

template <>
struct type_conversion_table<ggml_fp16_t> {
    static constexpr float (*to_f32)(ggml_fp16_t) = f16_to_f32;
    static constexpr ggml_fp16_t (*from_f32)(float) = f32_to_f16;
};

template <>
struct type_conversion_table<float> {
    static constexpr float (*to_f32)(float) = f32_to_f32;
    static constexpr float (*from_f32)(float) = f32_to_f32;
};

template <>
struct type_conversion_table<ggml_bf16_t> {
    static constexpr float (*to_f32)(ggml_bf16_t) = bf16_to_f32;
    static constexpr ggml_bf16_t (*from_f32)(float) = f32_to_bf16;
};

template <>
struct type_conversion_table<ggml_fp8_e4m3_t> {
    static constexpr float (*to_f32)(ggml_fp8_e4m3_t) = f8_e4m3_to_f32;
    static constexpr ggml_fp8_e4m3_t (*from_f32)(float) = f32_to_f8_e4m3;
};

template <>
struct type_conversion_table<int32_t> {
    static constexpr float (*to_f32)(int32_t) = i32_to_f32;
    static constexpr int32_t (*from_f32)(float) = f32_to_i32;
};

static std::pair<int64_t, int64_t> get_thread_range(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nr  = ggml_nrows(src0);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    return {ir0, ir1};
}

struct ggml_fa_tile_config {
    static constexpr size_t Q  = GGML_FA_TILE_Q;
    static constexpr size_t KV = GGML_FA_TILE_KV;
};

// AVX1 (Sandy Bridge) versions of the small element-wise ops that run on every token.
//
// Only 256-bit *float* is used (AVX1): Sandy Bridge has no 256-bit integer ops, no FMA and no F16C,
// so all of these are plain add/sub/mul/div/sqrt and compare masks. The scalar loops stay next to them
// for the tails, for non-f32 types and for builds without AVX; they are the reference.
//
// GGML_CPU_DISABLE_SNB_VEC=1 forces the scalar loops in the same binary. That is how bit-exactness of
// the element-wise ops is proven (identical model output) and how the KLD baseline is produced.
#if defined(__AVX__)
static inline bool ggml_cpu_snb_vec_disabled() {
    static const bool disabled = []() {
        const char * env = getenv("GGML_CPU_DISABLE_SNB_VEC");
        return env != nullptr && atoi(env) != 0;
    }();
    return disabled;
}
#endif

#endif
