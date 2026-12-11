#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64

// Flash-attention decode on a Q8_0 K/V cache with heads as columns (task 026): at most this many
// query heads that share a K/V row, and this many query rows (decode streams), are processed
// together. See ggml_compute_forward_flash_attn_ext_q8_0_hc in ops.cpp.
#define GGML_FA_HC_MAX_Q     4
#define GGML_FA_HC_MAX_HEADS 8
// heads per KQ pass: the KQ dot keeps one float accumulator per head, and 5+ of them spill the
// SNB register file (4: 5.8 MAC/cycle, 8: 4.4 MAC/cycle by uiCA/llvm-mca, see the task 026 PR)
#define GGML_FA_HC_KQ_HEADS  4

// Per-thread work buffer of that path, in bytes: n_q*n_h VKQ accumulators of DV floats, the same
// number of quantized Q rows and their fp32 block scales, the K/V row block scales and the softmax
// weights. ggml_compute_forward_flash_attn_ext_q8_0_hc in ops.cpp lays its scratch out the same way.
static inline size_t ggml_fa_q8_0_hc_thread_size(int64_t nb_k, int64_t nb_v, int64_t n_q, int64_t n_h) {
    const int64_t n_state  = n_q*n_h;
    const int64_t n_floats = n_state*(nb_v*32) + n_state*nb_k + nb_k + nb_v + n_state + 4;
    const int64_t q_bytes  = n_state*nb_k*ggml_type_size(GGML_TYPE_Q8_0);
    // + 2*32: the VKQ accumulators are 32-byte aligned (one load instead of a 128-bit load plus an
    // insert per accumulator), the Q pack follows at a 16-byte boundary
    return sizeof(float)*n_floats + q_bytes + 2*32;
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
