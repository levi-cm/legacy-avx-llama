#pragma once

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include "traits.h"
#include "ggml.h"

// GGML internal header

ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type(void);

// Task 032: the repacked layout + kernel CPU_REPACK would give tensor t (nullptr = none, or repack disabled in
// this build), and the repack into t->data. The CPU_NUMA_SHARD buffer (numa-repl.cpp) uses them to hold
// repacked routed experts, so experts keep the repack kernels when they are row-sharded by NUMA node.
ggml::cpu::tensor_traits * ggml_cpu_repack_traits(const struct ggml_tensor * t);
int                        ggml_cpu_repack_tensor(ggml::cpu::tensor_traits * traits, struct ggml_tensor * t,
                                                  const void * data, size_t size);

template <int K> constexpr int QK_0() {
    if constexpr (K == 1) {
        return QK1_0;
    }
    if constexpr (K == 4) {
        return QK4_0;
    }
    if constexpr (K == 8) {
        return QK8_0;
    }
    return -1;
}

template <int K, int N> struct block {
    ggml_half d[N];                         // deltas for N qK_0 blocks
    int8_t    qs[(QK_0<K>() * N * K) / 8];  // quants for N qK_0 blocks
};

// control size
static_assert(sizeof(block<1, 4>) == 4 * sizeof(ggml_half) + QK1_0 / 2, "wrong block<1,4> size/padding");
static_assert(sizeof(block<4, 4>) == 4 * sizeof(ggml_half) + QK8_0 * 2, "wrong block<4,4> size/padding");
static_assert(sizeof(block<4, 8>) == 8 * sizeof(ggml_half) + QK8_0 * 4, "wrong block<4,8> size/padding");
static_assert(sizeof(block<4, 16>) == 16 * sizeof(ggml_half) + QK8_0 * 8, "wrong block<4,16> size/padding");
static_assert(sizeof(block<8, 4>) == 4 * sizeof(ggml_half) + QK8_0 * 4, "wrong block<8,4> size/padding");
static_assert(sizeof(block<8, 8>) == 8 * sizeof(ggml_half) + QK8_0 * 8, "wrong block<8,8> size/padding");
static_assert(sizeof(block<8, 16>) == 16 * sizeof(ggml_half) + QK8_0 * 16, "wrong block<8,16> size/padding");

using block_q1_0x4 = block<1, 4>;
using block_q4_0x4 = block<4, 4>;
using block_q4_0x8 = block<4, 8>;
using block_q4_0x16 = block<4, 16>;
using block_q8_0x4 = block<8, 4>;
using block_q8_0x8 = block<8, 8>;
using block_q8_0x16 = block<8, 16>;

struct block_q4_Kx8 {
    ggml_half d[8];      // super-block scale for quantized scales
    ggml_half dmin[8];   // super-block scale for quantized mins
    uint8_t scales[96];  // scales and mins, quantized with 6 bits
    uint8_t qs[1024];    // 4--bit quants
};

static_assert(sizeof(block_q4_Kx8) == sizeof(ggml_half) * 16 + K_SCALE_SIZE * 8 + QK_K * 4, "wrong q4_K block size/padding");
struct block_q4_Kx16 {
    ggml_half d[16];      // super-block scale for quantized scales
    ggml_half dmin[16];   // super-block scale for quantized mins
    uint8_t scales[192];  // scales and mins, quantized with 6 bits
    uint8_t qs[2048];    // 4--bit quants
};

static_assert(sizeof(block_q4_Kx16) == sizeof(ggml_half) * 32 + K_SCALE_SIZE * 16 + QK_K * 8, "wrong q4_K block size/padding");
struct block_q2_Kx8 {
    ggml_half d[8];      // super-block scale for quantized scales
    ggml_half dmin[8];   // super-block scale for quantized mins
    uint8_t scales[128];  // scales and mins, quantized with 4 bits
    uint8_t qs[512];    // 2--bit quants
};

static_assert(sizeof(block_q2_Kx8) == sizeof(ggml_half) * 16 + QK_K/2 + QK_K * 2, "wrong q2_K block size/padding");
struct block_q2_Kx16 {
    ggml_half d[16];       // Super-block scale for quantized scales
    ggml_half dmin[16];    // Super-block scale for quantized mins
    uint8_t   scales[256]; // Sub-block scales (16 cols * 16 sub-blocks)
    uint8_t   qs[1024];    // Data (16 cols * 64 bytes per block)
};
static_assert(sizeof(block_q2_Kx16) == sizeof(ggml_half) * 32 + QK_K + QK_K * 4, "wrong q2_K block size/padding");

struct block_q5_Kx8 {
    ggml_half d[8];              // super-block scale for quantized scales
    ggml_half dmin[8];           // super-block scale for quantized mins
    uint8_t   scales[96];        // scales and mins, quantized with 6 bits
    uint8_t   qh[QK_K * 8 / 8];  // high bits of 5-bit quants
    uint8_t   qs[QK_K * 8 / 2];  // low bits of 5-bit quants (in groups of 4)
};

static_assert(sizeof(block_q5_Kx8) == sizeof(ggml_half) * 16 + K_SCALE_SIZE * 8 + QK_K * 5,
              "wrong q5_K block size/padding");

struct block_q6_Kx8 {
    ggml_half d[8];
    int8_t    scales[QK_K / 16 * 8];
    uint8_t   ql[QK_K / 2 * 8];  // low bits of 6-bit quants (groups of 2)
    uint8_t   qh[QK_K / 4 * 8];  // high bits of 6-bit quants (groups of 4)
};

static_assert(sizeof(block_q6_Kx8) == sizeof(ggml_half) * 8 + QK_K / 16 * 8 + 3 * QK_K / 4 * 8,
              "wrong q6_K block size/padding");

struct block_q8_Kx4 {
    float d[4];              // delta
    int8_t qs[QK_K * 4];     // quants
    int16_t bsums[QK_K / 4]; // sum of quants in groups of 16
};

static_assert(sizeof(block_q8_Kx4) == sizeof(float) * 4 + QK_K * 4 + (QK_K / 4) * sizeof(int16_t), "wrong q8_K block size/padding");

struct block_iq4_nlx4 {
    ggml_half d[4];            // deltas for 4 iq4_nl blocks
    uint8_t   qs[QK4_NL * 2];  // nibbles / quants for 4 iq4_nl blocks
};

static_assert(sizeof(block_iq4_nlx4) == 4 * sizeof(ggml_half) + QK4_NL * 2, "wrong iq4_nlx4 block size/padding");

struct block_iq4_nlx8 {
    ggml_half d[8];            // deltas for 8 iq4_nl blocks
    uint8_t   qs[QK4_NL * 4];  // nibbles / quants for 8 iq4_nl blocks
};

static_assert(sizeof(block_iq4_nlx8) == 8 * sizeof(ggml_half) + QK4_NL * 4, "wrong iq4_nlx8 block size/padding");

struct block_iq4_nlx16 {
    ggml_half d[16];            // deltas for 16 iq4_nl blocks
    uint8_t   qs[QK4_NL * 8];  // nibbles / quants for 16 iq4_nl blocks
};

static_assert(sizeof(block_iq4_nlx16) == 16 * sizeof(ggml_half) + QK4_NL * 8, "wrong iq4_nlx16 block size/padding");
struct block_mxfp4x4 {
    uint8_t e[4];
    uint8_t qs[QK_MXFP4 * 2];
};
static_assert(sizeof(block_mxfp4x4) == 4 + QK_MXFP4 * 2, "wrong mxfp4x4 block size/padding");

struct block_mxfp4x8 {
    uint8_t e[8];
    uint8_t qs[QK_MXFP4 * 4];
};
static_assert(sizeof(block_mxfp4x8) == 8 + QK_MXFP4 * 4, "wrong mxfp4x8 block size/padding");

// Q6_K "R4 SNB" layout for Sandy Bridge (AVX1 float + 128-bit integer SIMD), see
// docs/research/kernel-q6_K-tg.md. One group of 4 rows of a tensor (ne[1] % 4 == 0), nb = n / QK_K blocks.
// Byte-neutral (protocol item 6a): 840 bytes per block and group = the plain 4 x 210, no extra TG traffic.
//   ql01[QK_K]  : byte w = lo4(row 0, w) | lo4(row 1, w) << 4     (low 4 bits of the 6-bit quants)
//   ql23[QK_K]  : byte w = lo4(row 2, w) | lo4(row 3, w) << 4
//   qh  [QK_K]  : byte w = hi2(row 0, w) | hi2(row 1, w) << 2 | hi2(row 2, w) << 4 | hi2(row 3, w) << 6
//   scales[64]  : byte 16*r + s = int8 sub-block scale of weights 16*s .. 16*s+15 of row r
//   d[4]        : the plain fp16 super-block scale per row, converted per block in the kernel with
//                 ggml_snb_f16_to_f32_x4 (bit-exact, keeps the 256 KB fp16 LUT out of the loop)
// The unsigned 6-bit quant q = lo4 + 16*hi2 (0..63) is the unsigned operand of pmaddubsw; its +32 offset is
// removed once per block and row with the q8_K bsums (see the activation layout below).
struct block_q6_Kx4_snb {
    uint8_t   ql01[QK_K];
    uint8_t   ql23[QK_K];
    uint8_t   qh[QK_K];
    uint8_t   scales[QK_K / 16 * 4];
    ggml_half d[4];
};

static_assert(sizeof(block_q6_Kx4_snb) == 4 * 210, "wrong q6_Kx4_snb block size/padding");

#if defined(__cplusplus)
extern "C" {
#endif

void ggml_quantize_mat_q8_0_4x4(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_0_4x8(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x4(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x8(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q1_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q5_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q5_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q6_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q6_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q1_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q1_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q5_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q5_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q6_K_8x4_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q6_K_8x8_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_8x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
#if defined __riscv_zvfh
void ggml_quantize_mat_q8_0_4x1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q4_0_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_16x1_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_16x1_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_16x1_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_16x1_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_16x1_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
#endif

// Native implementations
void ggml_quantize_mat_q8_0_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_0_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x4_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x8_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q1_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q1_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q1_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q1_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q5_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q5_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q6_K_8x4_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q6_K_8x8_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_mxfp4_8x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_4x8_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
#if defined __riscv_zvfh
void ggml_quantize_mat_q8_0_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_quantize_mat_q8_K_4x1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k);
void ggml_gemv_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemv_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q4_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q8_0_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_q2_K_16x1_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
void ggml_gemm_iq4_nl_16x1_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int nr, int nc);
#endif

// MXFP4 "R4 SNB" layout for Sandy Bridge (AVX1 float + 128-bit integer), see docs/research/kernel-mxfp4-tg.md.
// Weights, per group of 4 rows (4 * nb01 bytes, same size as the plain rows), nb = n / QK_MXFP4:
//   qs[nb][64]: byte 16*L + 4*r + c = row r, block b, plain qs[4*L + c] (L, c = 0..3);
//               low nibble -> k = 4*L + c, high nibble -> k = 16 + 4*L + c
//   es[nb][4] : row r, block b: E8M0 exponent e stored as (e > 1 ? e - 1 : 0), so (es << 23) is the fp32
//               bit pattern of GGML_E8M0_TO_FP32_HALF(e) for e >= 2 (e = 0/1, i.e. scale <= 2^-127, decode to 0)
// Activations, per src1 column (ggml_mxfp4_r4_snb_act_stride(n) bytes, 64-byte aligned), in pairs of blocks
// (320 bytes per pair p = blocks 2p, 2p+1, so one pointer walks all of it; an odd last block uses half a pair):
//   +0   yq[2][8][16] int8 : q8_0 quants of k-quad q (k = 4q..4q+3), repeated 4 times (one copy per row)
//   +256 yd[2][4]   float  : q8_0 scale d (fp16-rounded, exactly as in block_q8_0), repeated 4 times
//   +288 ys[2][4]   int32  : 12 * sum(q8_0 quants of the block), repeated 4 times (unsigned-offset correction)
// s[c] points at the output of the first row of the first group for column c.
#define GGML_MXFP4_R4_SNB_ACT_PAIR 320
size_t ggml_mxfp4_r4_snb_act_stride(int64_t n);
void ggml_mxfp4_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
void ggml_gemv_mxfp4_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#if defined(__AVX__) && !defined(__AVX2__)
void ggml_gemv_mxfp4_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
// prompt processing: 1..8 columns per weight pass (task 030), same layout and activation buffer
void ggml_gemm_mxfp4_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#endif

// Q4_K "R4 SNB" layout for Sandy Bridge (AVX1 float + 128-bit integer), see docs/research/kernel-q4_K-tg.md.
// Weights, per group of 4 rows, per 256-block (576 bytes = 144 bytes per row and block, 4.5 bpw: byte-neutral with
// the plain block_q4_K, protocol item 6a). nrows/4 groups, each group nb = n / QK_K blocks of 576 bytes:
//   qs[512] : byte 16*i + 4*r + c = row r, plain qs[32*(i/8) + 4*(i%8) + c] (i = 0..31, c = 0..3);
//             low nibble of load i -> sub-block 2*(i/8), k = 64*(i/8) + 4*(i%8) + c,
//             high nibble            -> sub-block 2*(i/8)+1, k = the same + 32
//   sm[48]  : the 12 packed 6-bit scale/min bytes of the four rows (block_q4_K scales[12]), transposed into three
//             16-byte groups so that all four rows' fields come out of one 16-byte load each:
//               +512 A[4*r + j] = row r scales[j]     (j = 0..3)
//               +528 B[4*r + j] = row r scales[4 + j] (j = 0..3)
//               +544 C[4*r + j] = row r scales[8 + j] (j = 0..3)
//             Same 6-bit packing as block_q4_K, same 12 bytes per row: with j = sub-block & 3,
//               sub-block j     : scale = A[4r+j] & 63,          min = B[4r+j] & 63
//               sub-block 4 + j : scale = (A[4r+j] >> 6) << 4 | (C[4r+j] & 0x0f),
//                                 min   = (B[4r+j] >> 6) << 4 | (C[4r+j] >> 4)
//   dm[16]  : +560 fp16 d[4] (super-block scale), fp16 dmin[4] (super-block min), one per row, raw bits, i.e.
//             exactly the 2+2 bytes of each row's block_q4_K; converted per block in registers with
//             ggml_snb_f16_to_f32_x8() (simd-fp16-snb.h) - no fp16 LUT and no bytes added.
//   (all 16-byte aligned inside the block: qs at +0, sm at +512, dm at +560, 4 lines + 64 bytes per block.)
// The kernel unpacks the 6-bit scales/mins per block with SSSE3 pshufb/shift/and into the int16 pmaddwd operands
// (arch/x86/repack.cpp); nothing is de-packaged at load beyond the row transpose.
// Activations, per src1 column (ggml_q4_K_r4_snb_act_stride(n) bytes, 64-byte aligned), block b at +b*1104:
//   +0    yq[64][16] int8 : quad 2*i   = q8_K quants k = 64*(i/8) + 4*(i%8) + 0..3, repeated 4x (one copy per row)
//                           quad 2*i+1 = q8_K quants k = the same + 32, repeated 4x
//   +1024 dy        float : the q8_K block scale d
//   +1040 bs[4][16] int16 : [bs(2p), bs(2p+1)] repeated 4x, bs(sb) = sum of the 32 q8_K quants of sub-block sb
// s[c] points at the output of the first row of the first group for column c.
#define GGML_Q4_K_R4_SNB_GROUP      576
#define GGML_Q4_K_R4_SNB_ACT_BLOCK 1104
size_t ggml_q4_K_r4_snb_act_stride(int64_t n);
void ggml_q4_K_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
void ggml_gemv_q4_K_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#if defined(__AVX__) && !defined(__AVX2__)
void ggml_gemv_q4_K_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemm_q4_K_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#endif

// Q4_0 / IQ4_NL / IQ4_XS "R4 SNB" layouts for Sandy Bridge (task 035): the same 4-row interleave and
// kernel structure as MXFP4 above, with the format's own codebook and scale handling.
// Design and cost model: docs/research/kernel-iq4-q4_0-tg.md.
//
// Q4_0 and IQ4_NL, per group of 4 rows (4 * nb01 bytes, the same size as the plain rows), nb = n / 32:
//   d16[nb][4] : row r, block b: the block scale d, fp16 as in the GGUF (72 B per 128 weights = 4.5 bpw)
//   qs[nb][64] : byte 16*L + 4*r + c = row r, plain qs[4*L + c] (L, c = 0..3);
//                low nibble -> k = 4*L + c, high nibble -> 16 + 4*L + c
//   -> 8 + 4*16 = 72 B per 128 weights = 4.5 bpw, exactly the plain Q4_0 / IQ4_NL size. The fp16 scale
//   is kept (fp32 would cost 5.0 bpw, +11 % DRAM traffic in a memory-bound kernel) and converted in the
//   kernel with the same formula as ggml_compute_fp16_to_fp32 (bit-exact, no 256 KB table).
//
// IQ4_XS, per group of 4 rows and 256-element super-block (4 * 136 bytes = 544 B, 4.25 bpw):
//   d16[4]    : row r: the fp16 super-block scale d
//   ls[8][3]  : 6-bit sub-block scales, sub-block i, row r in bits 6*r..6*r+5 of the little-endian
//               24-bit word i (the stored value is the GGUF `ls` field as is; the kernel subtracts 32)
//   qs[8][64] : sub-block i, the 64-byte pattern above (8 x 32 weights)
//   -> 8 + 24 + 512 = 544 B per 4 rows x 256 weights = 4.25 bpw, exactly the plain IQ4_XS size, so no
//   layout padding and no change to nb[] (the sub-block scales stay 6-bit packed for that reason).
//
// Activations:
//   Q4_0 / IQ4_NL: the q8_0 activation pairs of MXFP4 (GGML_Q4_R4_SNB_ACT_PAIR bytes: pre-broadcast k-quads
//   at +0, dy at +256, the unsigned-offset correction off*sum(q8) at +288 with off = 8 for Q4_0's (q - 8)
//   and off = 0 for IQ4_NL's signed codebook). Integer dots are bit-identical to ggml_vec_dot_q4_0_q8_0 /
//   ggml_vec_dot_iq4_nl_q8_0.
//   IQ4_XS: per 256-element super-block, GGML_IQ4_XS_R4_SNB_ACT_BLOCK bytes: yq[64][16] (the q8_K k-quads,
//   pre-broadcast as above) at +0 and d[4] (the fp32 q8_K block scale, 4 copies) at +1024. The q8_K
//   quantizer is the one of the plain path, so the int32 sums are bit-identical to
//   ggml_vec_dot_iq4_xs_q8_K.
#define GGML_Q4_R4_SNB_ACT_PAIR 320
#define GGML_IQ4_XS_R4_SNB_ACT_BLOCK 1088
size_t ggml_q4_r4_snb_act_stride(int64_t n);
void ggml_q4_0_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
void ggml_iq4_nl_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
size_t ggml_iq4_xs_r4_snb_act_stride(int64_t n);
void ggml_iq4_xs_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
void ggml_gemv_q4_0_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemv_iq4_nl_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemv_iq4_xs_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#if defined(__AVX__) && !defined(__AVX2__)
void ggml_gemv_q4_0_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemv_iq4_nl_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemv_iq4_xs_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
// prompt processing: 2..8 columns per weight pass (task 045), same layout and activation buffers
void ggml_gemm_q4_0_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemm_iq4_nl_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemm_iq4_xs_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#endif
// Activations, per src1 column (ggml_q6_K_r4_snb_act_stride(n) bytes, 64-byte aligned), one 320-byte slot per
// Q6_K block (16-byte aligned so every load in the kernel is aligned):
//   +0   float  d       : q8_K super-block scale (as produced by quantize_row_q8_K)
//   +16  int8   qs[256] : q8_K quants k = 0..255 in order (the signed operand of pmaddubsw)
//   +272 int16  bsums[16]: q8_K bsums, sum of the 16 quants of sub-block s (removes the +32 of the quants)
#define GGML_Q6_K_R4_SNB_ACT_BLOCK 320
size_t ggml_q6_K_r4_snb_act_stride(int64_t n);
void ggml_q6_K_r4_snb_quantize_act(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t b0, int64_t b1);
void ggml_gemv_q6_K_r4_snb_generic(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#if defined(__AVX__) && !defined(__AVX2__)
void ggml_gemv_q6_K_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
void ggml_gemm_q6_K_r4_snb(int n, int ngroups, const void * GGML_RESTRICT vx, size_t gstride, int ncols, const void * const * vy, float * const * s);
#endif


#if defined(__cplusplus)
} // extern "C"
#endif
