#pragma once

// GGML CPU internal header

#include "ggml.h"
#include "ggml-impl.h"

#include <stdlib.h> // load `stdlib.h` before other headers to work around MinGW bug: https://sourceforge.net/p/mingw-w64/bugs/192/
//#include <stddef.h>
#include <stdbool.h>
#include <string.h> // memcpy
#include <math.h>   // fabsf

#ifdef __cplusplus
extern "C" {
#endif

// task 018: number of packed-src1 slots. One token interleaves a few distinct activations (e.g. attn_norm,
// qr, comp_latent), so a single slot would evict a still-needed pack right away.
#define GGML_CPU_SRC1_PACK_SLOTS 4

// task 018: what one packed-src1 slot holds (see ggml_compute_params.src1_pack).
// Every thread keeps its own copy: all threads make the same decision in the same order, so the copies
// evolve identically and no synchronization is needed for the keys themselves.
struct ggml_cpu_src1_pack {
    bool         valid;
    uint64_t     stamp;       // for least-recently-used replacement
    const void * src1_data;   // src1->data the pack was made from
    size_t       src1_nbytes; // span of that tensor, for write-overlap invalidation
    size_t       pack_size;   // bytes written to the packed region
    enum ggml_type src1_type;
    enum ggml_type vec_dot_type;
    int64_t      ne[4];
    size_t       nb[4];
};

struct ggml_compute_params {
    // ith = thread index, nth = number of threads
    int ith, nth;

    // work buffer for all threads
    size_t wsize;
    void * wdata;

    struct ggml_threadpool * threadpool;

    // use reference implementation
    bool use_ref;

    // task 018: dedicated region of the work buffer (reserved by ggml_graph_plan) holding up to
    // GGML_CPU_SRC1_PACK_SLOTS packs of src1, one per slot, plus their keys. NULL/0 when reuse is off.
    void *   src1_pack;
    size_t   src1_pack_size; // bytes per slot
    struct ggml_cpu_src1_pack src1_pack_key[GGML_CPU_SRC1_PACK_SLOTS];
    uint64_t src1_pack_stamp;

    // where the packed src1 of the node currently being computed lives (src1->type != vec_dot_type),
    // so that helpers outside ggml-cpu.c (tiled/) read the same buffer. NULL outside such a node.
    const void * src1_packed;
};

// Batch invariance for speculative decoding (task 031). A verification batch of n = 1 + n_draft tokens must give
// every token bit for bit the logits a plain n = 1 decode gives it, otherwise greedy output with speculation is not
// token-identical to greedy output without it. The per-column vec_dot / GEMV paths compute each (row, column) dot
// product the same way for any n; the GEMM paths (llamafile tinyBLAS, the tiled K-quant matmul) block the
// reduction differently and do not. So matmuls whose src1 has at most this many columns (tokens) never take a GEMM
// path. 16 covers DSpark (n <= 6), MTP and n-gram drafts up to 15 tokens; prompt batches above it are unaffected.
#define GGML_CPU_BATCH_INVARIANT_N 16


#if defined(_MSC_VER) && !defined(__clang__)

#define m512bh(p) p
#define m512i(p) p

#else

#define m512bh(p) (__m512bh)(p)
#define m512i(p) (__m512i)(p)

#endif

// __FMA__ and __F16C__ are not defined in MSVC, however they are implied with AVX2/AVX512
#if defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__))
#ifndef __FMA__
#define __FMA__
#endif
#ifndef __F16C__
#define __F16C__
#endif
#endif

// __SSE3__ and __SSSE3__ are not defined in MSVC, but SSE3/SSSE3 are present when AVX/AVX2/AVX512 are available
#if defined(_MSC_VER) && (defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__))
#ifndef __SSE3__
#define __SSE3__
#endif
#ifndef __SSSE3__
#define __SSSE3__
#endif
#endif

#if defined(__s390x__) && defined(__VEC__)
#ifndef __VXE__
#define __VXE__
#endif  // __VXE__
#ifndef __VXE2__
#define __VXE2__
#endif  // __VXE2__
#endif  // __s390x__ && __VEC__

#if defined(__ARM_FEATURE_SVE) && defined(__linux__)
#include <sys/prctl.h>
#endif

#if defined(__ARM_NEON)

// ref: https://github.com/ggml-org/llama.cpp/pull/5404
#if defined(_MSC_VER) && !defined(__clang__)
#define ggml_vld1q_u32(w,x,y,z) { ((w) + ((uint64_t)(x) << 32)), ((y) + ((uint64_t)(z) << 32)) }
#else
#define ggml_vld1q_u32(w,x,y,z) { (w), (x), (y), (z) }
#endif // _MSC_VER

#if !defined(__aarch64__)

// 32-bit ARM compatibility

// vaddlvq_s16
// vpaddq_s16
// vpaddq_s32
// vaddvq_s32
// vaddvq_f32
// vmaxvq_f32
// vcvtnq_s32_f32
// vzip1_u8
// vzip2_u8

inline static int32_t vaddlvq_s16(int16x8_t v) {
    int32x4_t v0 = vreinterpretq_s32_s64(vpaddlq_s32(vpaddlq_s16(v)));
    return vgetq_lane_s32(v0, 0) + vgetq_lane_s32(v0, 2);
}

inline static int16x8_t vpaddq_s16(int16x8_t a, int16x8_t b) {
    int16x4_t a0 = vpadd_s16(vget_low_s16(a), vget_high_s16(a));
    int16x4_t b0 = vpadd_s16(vget_low_s16(b), vget_high_s16(b));
    return vcombine_s16(a0, b0);
}

inline static int32x4_t vpaddq_s32(int32x4_t a, int32x4_t b) {
    int32x2_t a0 = vpadd_s32(vget_low_s32(a), vget_high_s32(a));
    int32x2_t b0 = vpadd_s32(vget_low_s32(b), vget_high_s32(b));
    return vcombine_s32(a0, b0);
}

inline static int32_t vaddvq_s32(int32x4_t v) {
    return vgetq_lane_s32(v, 0) + vgetq_lane_s32(v, 1) + vgetq_lane_s32(v, 2) + vgetq_lane_s32(v, 3);
}

inline static float vaddvq_f32(float32x4_t v) {
    return vgetq_lane_f32(v, 0) + vgetq_lane_f32(v, 1) + vgetq_lane_f32(v, 2) + vgetq_lane_f32(v, 3);
}

inline static float vmaxvq_f32(float32x4_t v) {
    return
        MAX(MAX(vgetq_lane_f32(v, 0), vgetq_lane_f32(v, 1)),
            MAX(vgetq_lane_f32(v, 2), vgetq_lane_f32(v, 3)));
}

inline static int32x4_t vcvtnq_s32_f32(float32x4_t v) {
    int32x4_t res;

    res[0] = roundf(vgetq_lane_f32(v, 0));
    res[1] = roundf(vgetq_lane_f32(v, 1));
    res[2] = roundf(vgetq_lane_f32(v, 2));
    res[3] = roundf(vgetq_lane_f32(v, 3));

    return res;
}

inline static uint8x8_t vzip1_u8(uint8x8_t a, uint8x8_t b) {
    uint8x8_t res;

    res[0] = a[0]; res[1] = b[0];
    res[2] = a[1]; res[3] = b[1];
    res[4] = a[2]; res[5] = b[2];
    res[6] = a[3]; res[7] = b[3];

    return res;
}

inline static uint8x8_t vzip2_u8(uint8x8_t a, uint8x8_t b) {
    uint8x8_t res;

    res[0] = a[4]; res[1] = b[4];
    res[2] = a[5]; res[3] = b[5];
    res[4] = a[6]; res[5] = b[6];
    res[6] = a[7]; res[7] = b[7];

    return res;
}

// vld1q_s16_x2
// vld1q_u8_x2
// vld1q_u8_x4
// vld1q_s8_x2
// vld1q_s8_x4
// TODO: double-check these work correctly

typedef struct ggml_int16x8x2_t {
    int16x8_t val[2];
} ggml_int16x8x2_t;

inline static ggml_int16x8x2_t ggml_vld1q_s16_x2(const int16_t * ptr) {
    ggml_int16x8x2_t res;

    res.val[0] = vld1q_s16(ptr + 0);
    res.val[1] = vld1q_s16(ptr + 8);

    return res;
}

typedef struct ggml_uint8x16x2_t {
    uint8x16_t val[2];
} ggml_uint8x16x2_t;

inline static ggml_uint8x16x2_t ggml_vld1q_u8_x2(const uint8_t * ptr) {
    ggml_uint8x16x2_t res;

    res.val[0] = vld1q_u8(ptr + 0);
    res.val[1] = vld1q_u8(ptr + 16);

    return res;
}

typedef struct ggml_uint8x16x4_t {
    uint8x16_t val[4];
} ggml_uint8x16x4_t;

inline static ggml_uint8x16x4_t ggml_vld1q_u8_x4(const uint8_t * ptr) {
    ggml_uint8x16x4_t res;

    res.val[0] = vld1q_u8(ptr + 0);
    res.val[1] = vld1q_u8(ptr + 16);
    res.val[2] = vld1q_u8(ptr + 32);
    res.val[3] = vld1q_u8(ptr + 48);

    return res;
}

typedef struct ggml_int8x16x2_t {
    int8x16_t val[2];
} ggml_int8x16x2_t;

inline static ggml_int8x16x2_t ggml_vld1q_s8_x2(const int8_t * ptr) {
    ggml_int8x16x2_t res;

    res.val[0] = vld1q_s8(ptr + 0);
    res.val[1] = vld1q_s8(ptr + 16);

    return res;
}

typedef struct ggml_int8x16x4_t {
    int8x16_t val[4];
} ggml_int8x16x4_t;

inline static ggml_int8x16x4_t ggml_vld1q_s8_x4(const int8_t * ptr) {
    ggml_int8x16x4_t res;

    res.val[0] = vld1q_s8(ptr + 0);
    res.val[1] = vld1q_s8(ptr + 16);
    res.val[2] = vld1q_s8(ptr + 32);
    res.val[3] = vld1q_s8(ptr + 48);

    return res;
}

// NOTE: not tested
inline static int8x16_t ggml_vqtbl1q_s8(int8x16_t a, uint8x16_t b) {
    int8x16_t res;

    res[ 0] = a[b[ 0]];
    res[ 1] = a[b[ 1]];
    res[ 2] = a[b[ 2]];
    res[ 3] = a[b[ 3]];
    res[ 4] = a[b[ 4]];
    res[ 5] = a[b[ 5]];
    res[ 6] = a[b[ 6]];
    res[ 7] = a[b[ 7]];
    res[ 8] = a[b[ 8]];
    res[ 9] = a[b[ 9]];
    res[10] = a[b[10]];
    res[11] = a[b[11]];
    res[12] = a[b[12]];
    res[13] = a[b[13]];
    res[14] = a[b[14]];
    res[15] = a[b[15]];

    return res;
}

// NOTE: not tested
inline static uint8x16_t ggml_vqtbl1q_u8(uint8x16_t a, uint8x16_t b) {
    uint8x16_t res;

    res[ 0] = a[b[ 0]];
    res[ 1] = a[b[ 1]];
    res[ 2] = a[b[ 2]];
    res[ 3] = a[b[ 3]];
    res[ 4] = a[b[ 4]];
    res[ 5] = a[b[ 5]];
    res[ 6] = a[b[ 6]];
    res[ 7] = a[b[ 7]];
    res[ 8] = a[b[ 8]];
    res[ 9] = a[b[ 9]];
    res[10] = a[b[10]];
    res[11] = a[b[11]];
    res[12] = a[b[12]];
    res[13] = a[b[13]];
    res[14] = a[b[14]];
    res[15] = a[b[15]];

    return res;
}

#else

#define ggml_int16x8x2_t  int16x8x2_t
#define ggml_uint8x16x2_t uint8x16x2_t
#define ggml_uint8x16x4_t uint8x16x4_t
#define ggml_int8x16x2_t  int8x16x2_t
#define ggml_int8x16x4_t  int8x16x4_t

#define ggml_vld1q_s16_x2 vld1q_s16_x2
#define ggml_vld1q_u8_x2  vld1q_u8_x2
#define ggml_vld1q_u8_x4  vld1q_u8_x4
#define ggml_vld1q_s8_x2  vld1q_s8_x2
#define ggml_vld1q_s8_x4  vld1q_s8_x4
#define ggml_vqtbl1q_s8   vqtbl1q_s8
#define ggml_vqtbl1q_u8   vqtbl1q_u8

#endif // !defined(__aarch64__)

#if !defined(__ARM_FEATURE_DOTPROD)

// NOTE: this fallback produces the same total sum as native vdotq_s32 but with different per-lane grouping — do not use when individual lane values matter.
inline static int32x4_t ggml_vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    const int16x8_t p0 = vmull_s8(vget_low_s8 (a), vget_low_s8 (b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));

    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)));
}

#else

#define ggml_vdotq_s32(a, b, c) vdotq_s32(a, b, c)

#endif // !defined(__ARM_FEATURE_DOTPROD)

static inline int32x4_t ggml_nvfp4_dot8(const int8x8_t q4_lo, const int8x8_t q8_lo,
                                         const int8x8_t q4_hi, const int8x8_t q8_hi) {
    const int16x8_t p_lo = vmull_s8(q4_lo, q8_lo);
    const int16x8_t p_hi = vmull_s8(q4_hi, q8_hi);
    const int32x4_t sum_lo = vpaddlq_s16(p_lo);
    const int32x4_t sum_hi = vpaddlq_s16(p_hi);
    return vaddq_s32(sum_lo, sum_hi);
}

#endif // defined(__ARM_NEON)

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#ifdef __POWER9_VECTOR__
#include <altivec.h>
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <intrin.h>
#elif defined(__SSE__) || defined(__SSE3__) || defined(__SSSE3__) || defined(__AVX__) || defined(__F16C__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__AVX512BF16__)
#include <immintrin.h>
#endif

#if defined(__riscv_v)
#include <riscv_vector.h>
#endif

#if defined(__loongarch64)
#if defined(__loongarch_asx)
#include <lasxintrin.h>
#endif
#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif
#endif

#if defined(__VXE__) || defined(__VXE2__)
#include <vecintrin.h>

#define vec_neg(a)    (-(a))                // Vector Negate
#define vec_add(a, b) ((a) + (b))           // Vector Add
#define vec_sub(a, b) ((a) - (b))           // Vector Subtract
#define vec_mul(a, b) ((a) * (b))           // Vector Multiply
#define vec_div(a, b) ((a) / (b))           // Vector Divide
#define vec_sl(a, b)  ((a) << (b))          // Vector Shift Left
#define vec_sra(a, b) ((a) >> (b))          // Vector Shift Right
#define vec_sr(a, b)  ((a) >> (b))          // Vector Shift Right Algebraic
#define vec_slo(a, b) vec_slb(a, (b) << 64) // Vector Shift Left by Octet
#define vec_sro(a, b) vec_srb(a, (b) << 64) // Vector Shift Right by Octet

#ifndef vec_and
#define vec_and(a, b) ((a) & (b)) // Vector AND
#endif

#ifndef vec_or
#define vec_or(a, b)  ((a) | (b)) // Vector OR
#endif

#ifndef vec_xor
#define vec_xor(a, b) ((a) ^ (b)) // Vector XOR
#endif

typedef signed   char char8x16_t  __attribute__((vector_size(16)));
typedef unsigned char uchar8x16_t __attribute__((vector_size(16)));

typedef int8_t  int8x16_t __attribute__((vector_size(16)));
typedef int16_t int16x8_t __attribute__((vector_size(16)));
typedef int32_t int32x4_t __attribute__((vector_size(16)));
typedef int64_t int64x2_t __attribute__((vector_size(16)));

typedef uint8_t  uint8x16_t __attribute__((vector_size(16)));
typedef uint16_t uint16x8_t __attribute__((vector_size(16)));
typedef uint32_t uint32x4_t __attribute__((vector_size(16)));
typedef uint64_t uint64x2_t __attribute__((vector_size(16)));

typedef float  float32x4_t  __attribute__((vector_size(16)));
typedef double double64x2_t __attribute__((vector_size(16)));

typedef struct ggml_uint8x16x2_t {
    uint8x16_t val[2];
} ggml_uint8x16x2_t;

inline static ggml_uint8x16x2_t ggml_vec_xl_u8x2(const uint8_t * ptr) {
    ggml_uint8x16x2_t res;

    res.val[0] = vec_xl( 0, ptr);
    res.val[1] = vec_xl(16, ptr);

    return res;
}

typedef struct ggml_uint8x16x4_t {
    uint8x16_t val[4];
} ggml_uint8x16x4_t;

inline static ggml_uint8x16x4_t ggml_vec_xl_u8x4(const uint8_t * ptr) {
    ggml_uint8x16x4_t res;

    res.val[0] = vec_xl( 0, ptr);
    res.val[1] = vec_xl(16, ptr);
    res.val[2] = vec_xl(32, ptr);
    res.val[3] = vec_xl(48, ptr);

    return res;
}

typedef struct ggml_int8x16x4_t {
    int8x16_t val[4];
} ggml_int8x16x4_t;

inline static ggml_int8x16x4_t ggml_vec_xl_s8x4(const int8_t * ptr) {
    ggml_int8x16x4_t res;

    res.val[0] = vec_xl( 0, ptr);
    res.val[1] = vec_xl(16, ptr);
    res.val[2] = vec_xl(32, ptr);
    res.val[3] = vec_xl(48, ptr);

    return res;
}

// load 4 bytes and replicate them into all 4 word lanes
inline static int8x16_t ggml_vec_xl_s8x4_splat(const int8_t * ptr) {
    uint32_t tmp;
    memcpy(&tmp, ptr, sizeof(tmp));
    return (int8x16_t)vec_splats(tmp);
}

typedef struct ggml_int16x8x2_t {
    int16x8_t val[2];
} ggml_int16x8x2_t;

inline static ggml_int16x8x2_t ggml_vec_xl_s16x2(const int16_t * ptr) {
    ggml_int16x8x2_t res;

    res.val[0] = vec_xl( 0, ptr);
    res.val[1] = vec_xl(16, ptr);

    return res;
}

// faster fp16 -> fp32 conversion using vector intrinsics
// WARNING: fp16 inf converts into 65536.0f. use this only for finite values.
inline static float32x4_t ggml_vec_xl_f16x4_finite(const ggml_fp16_t * x) {
    uint64_t tmp;
    memcpy(&tmp, x, sizeof(tmp));

    const uint64x2_t  v_x    = { tmp, tmp };
    const uint32x4_t  v_xh   = vec_unpackh((uint16x8_t)v_x);
    const uint32x4_t  v_bits = vec_sl(vec_and(v_xh, vec_splats((uint32_t)0x7FFF)), 13);
    const float32x4_t v_abs  = vec_mul((float32x4_t)v_bits, vec_splats(0x1.0p+112f));
    return (float32x4_t)vec_or((uint32x4_t)v_abs, vec_sl(vec_and(v_xh, vec_splats((uint32_t)0x8000)), 16));
}

inline static int16x8_t vec_padd_s16(int16x8_t a, int16x8_t b) {
    const uchar8x16_t v_maske = {  0,  1,  4,  5,  8,  9, 12, 13,
                                  16, 17, 20, 21, 24, 25, 28, 29 };

    const int16x8_t v_abo = vec_pack((int32x4_t)a, (int32x4_t)b);
    const int16x8_t v_abe = vec_perm(a, b, v_maske);
    return v_abo + v_abe;
}

inline static int32x4_t vec_paddl_s16(int16x8_t a) {
    const int16x8_t v_ones = vec_splats((int16_t)1);
    return vec_meadd(a, v_ones, vec_mulo(a, v_ones));
}

/**
 * @see https://github.com/ggml-org/llama.cpp/pull/14037
 */
inline static float vec_hsum_f32x4(float32x4_t v) {
    float32x4_t v_temp = v + vec_reve(v);
    return v_temp[0] + v_temp[1];
}

inline static int32_t vec_hsum_i32x4(int32x4_t v) {
    int32x4_t v_temp = v + vec_reve(v);
    return v_temp[0] + v_temp[1];
}

inline static int16x8_t ggml_vec_dot_s16(int16x8_t acc, int8x16_t a, int8x16_t b) {
    return vec_meadd(a, b, vec_moadd(a, b, acc));
}

// a * b, each pair of 16-bit products summed into one 32-bit lane
inline static int32x4_t ggml_vec_madd_s16(int16x8_t a, int16x8_t b) {
    return vec_meadd(a, b, vec_mulo(a, b));
}

inline static int32x4_t ggml_vec_dot_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    const int16x8_t p = vec_meadd(a, b, vec_mulo(a, b));
    return acc + ggml_vec_madd_s16(p, vec_splats((int16_t)1));
}

#endif

#if defined(__loongarch_sx)
/* float type data load instructions */
static __m128 __lsx_vreplfr2vr_s(const float val) {
    v4f32 res = {val, val, val, val};
    return (__m128)res;
}
#endif

#if defined(__loongarch_asx)
static __m256 __lasx_xvreplfr2vr_s(const float val) {
    v8f32 res = {val, val, val, val, val, val, val, val};
    return (__m256)res;
}
#endif

// TODO: move to ggml-threading
void ggml_barrier(struct ggml_threadpool * tp);

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value);
int  ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value);

// the internal ops of the CPU backend (see ggml_custom_4d)
bool ggml_cpu_internal_op_supported(const char * id);

// NUMA weight replicas (numa-repl.cpp, task 015). ggml_cpu_numa_repl_n is 0 unless
// ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE) ran; then it is the number of replicas.
extern int ggml_cpu_numa_repl_n;
void         ggml_cpu_numa_repl_init(int n_real_nodes);
bool         ggml_cpu_numa_repl_is_fake(void);
const void * ggml_cpu_numa_repl_data(const struct ggml_tensor * t, int ith);
// task 056: sysfs id of engine node k (ggml-cpu.c; nodes outside the process affinity are dropped, so
// k == id only on an unrestricted box), and the placement self-check (numa-repl.cpp): samples the pages of
// every region mbind-ed since the last call and prints one "NUMA-CHECK" line; no-op when nothing is new
int  ggml_cpu_numa_node_id(int k);
void ggml_cpu_numa_placement_check(void);

// data pointer a compute thread should read a weight (src0) from: its node's replica when the
// tensor lives in a CPU_NUMA_REPL buffer (or a CPU_NUMA_KV buffer, task 055), else t->data. Replicas are
// byte-identical.
static inline const void * ggml_cpu_src_data(const struct ggml_compute_params * params, const struct ggml_tensor * t) {
    if (ggml_cpu_numa_repl_n == 0) {
        return t->data;
    }
    return ggml_cpu_numa_repl_data(t, params->ith);
}

// KV cache / memory replicas (numa-repl.cpp, task 055). With `--numa replicate` (unless GGML_NUMA_REPL_KV=0)
// llama allocates its KV caches (and the DSV4 compressor state) in a CPU_NUMA_KV buffer: one byte-identical
// replica per node like CPU_NUMA_REPL, but written by the graph. Reads go through ggml_cpu_src_data (node
// replica); writes must reach every replica:
//  - SET_ROWS (the KV write) writes each row to all replicas itself (ggml_cpu_numa_repl_ptrs);
//  - any other op whose dst lives in a replica buffer (K-shift rope, cpy into a cache view, ...) is mirrored
//    from replica 0 after it ran (ggml_cpu_numa_repl_after_node: one extra barrier, only for those nodes).
// Returns the number of replicas of t's buffer and the address of t->data in replica k (ptrs[k], k < n), or 0
// when t is not in a replica buffer.
int  ggml_cpu_numa_repl_ptrs(const struct ggml_tensor * t, char ** ptrs);
// true if t (or the tensor it views) lives in a CPU_NUMA_REPL / CPU_NUMA_KV buffer
bool ggml_cpu_numa_is_replicated(const struct ggml_tensor * t);
// called by every thread after a graph node (or fused group) ran, only when ggml_cpu_numa_repl_n > 0
void ggml_cpu_numa_repl_after_node(const struct ggml_compute_params * params, const struct ggml_tensor * node);

// Routed experts row-sharded by NUMA node (numa-repl.cpp, task 032). With `--numa replicate` (unless
// GGML_NUMA_SHARD_EXPERTS=0 or GGML_NUMA_REPL_EXPERTS=1), MUL_MAT_ID weights (routed experts, plain or repacked layout) live in a
// CPU_NUMA_SHARD buffer: node k holds rows R_k = [r0_k, r1_k) of every expert (ggml_cpu_numa_shard_rows),
// and the threads of node k (ith % n == k, the pinning of set_numa_thread_affinity) compute exactly those
// rows of every active expert. Storage inside the tensor is node-major: part k = rows R_k of expert 0, of
// expert 1, ... (n_expert x |R_k| rows, the standard row layout inside), each part starts on a page
// boundary (ggml_cpu_numa_shard_part_offset) and is mbind-ed to node k. Within one part, row r of expert a
// is at part_k + (a * |R_k| + r - r0_k) * nb01, i.e. the kernels keep their usual `base + r * nb01` row
// addressing with a per-node expert base (ggml_cpu_mmid_expert_data) and a node-aligned row split
// (ggml_cpu_mmid_work_init). ggml_cpu_numa_shard_n is 0 when sharding is off (default).
#define GGML_NUMA_SHARD_MAX_NODES 8
#define GGML_NUMA_SHARD_ROW_ALIGN 64   // inner R_k boundaries: multiple of every kernel's row unit (R4: 4, tiled: 64)
#define GGML_NUMA_SHARD_PART_ALIGN 4096 // node parts start on a page (mbind granularity)

extern int ggml_cpu_numa_shard_n;
bool ggml_cpu_numa_is_sharded(const struct ggml_tensor * t);

// rows [*r0, *r1) of every expert (nrows rows each) that node k of n holds: contiguous, inner boundaries
// aligned to GGML_NUMA_SHARD_ROW_ALIGN, the last node takes the remainder (a node may get no rows when
// nrows < 64 n - correct, only unbalanced; real expert shapes have >= 1024 rows)
static inline void ggml_cpu_numa_shard_rows(int64_t nrows, int n, int k, int64_t * r0, int64_t * r1) {
    const int64_t a = GGML_NUMA_SHARD_ROW_ALIGN;
    *r0 = k == 0 ? 0 : ((int64_t) k * nrows / n) / a * a;
    *r1 = k == n - 1 ? nrows : ((int64_t) (k + 1) * nrows / n) / a * a;
}

// number of experts (dims 2 and 3 flattened) of a sharded weight
static inline int64_t ggml_cpu_numa_shard_n_experts(const struct ggml_tensor * t) {
    return t->ne[2] * t->ne[3];
}

// byte offset of node k's part from t->data; k == n gives the padded total (the allocation size)
static inline size_t ggml_cpu_numa_shard_part_offset(const struct ggml_tensor * t, int n, int k) {
    size_t off = 0;
    for (int j = 0; j < k; ++j) {
        int64_t r0, r1;
        ggml_cpu_numa_shard_rows(t->ne[1], n, j, &r0, &r1);
        const size_t part = (size_t) ggml_cpu_numa_shard_n_experts(t) * (size_t) (r1 - r0) * t->nb[1];
        off += (part + GGML_NUMA_SHARD_PART_ALIGN - 1) / GGML_NUMA_SHARD_PART_ALIGN * GGML_NUMA_SHARD_PART_ALIGN;
    }
    return off;
}

// The MUL_MAT_ID work split hook (generic: every kernel that splits an expert's rows statically over the
// threads uses it). A thread computes, for every active expert, the row units [u0[s], u1[s]) (units of
// `unit` rows, unit | GGML_NUMA_SHARD_ROW_ALIGN) of each segment s < n_seg; node[s] is the node whose part
// holds them (-1 = not sharded). Not sharded: one segment, units nunits * ith / nth .. (ith + 1) (the static
// split the R4 / tiled kernels always used). Sharded, nth >= n: one segment, node ith % n's units split
// among that node's threads. Sharded, nth < n: thread ith takes every node k with k % nth == ith whole.
// In all cases every output element is computed by exactly one thread with the same kernel and summation
// order (nothing is split along K), so the result is bit-identical to the non-sharded path.
struct ggml_cpu_mmid_work {
    int     n_seg;
    int     node[GGML_NUMA_SHARD_MAX_NODES];
    int64_t u0[GGML_NUMA_SHARD_MAX_NODES];
    int64_t u1[GGML_NUMA_SHARD_MAX_NODES];
};

static inline void ggml_cpu_mmid_work_init(const struct ggml_compute_params * params, const struct ggml_tensor * src0,
                                           int64_t unit, struct ggml_cpu_mmid_work * w) {
    const int64_t ne01 = src0->ne[1];
    const int     ith  = params->ith;
    const int     nth  = params->nth;
    const int     n    = ggml_cpu_numa_shard_n;
    if (n > 0 && ggml_cpu_numa_is_sharded(src0)) {
        w->n_seg = 0;
        for (int k = ith % n; k < n; k += (nth >= n ? n : nth)) {
            int64_t r0, r1;
            ggml_cpu_numa_shard_rows(ne01, n, k, &r0, &r1);
            const int64_t lo = r0 / unit;               // r0 is a multiple of unit
            const int64_t hi = (r1 + unit - 1) / unit;  // r1 == ne01 or a multiple of unit
            int64_t a = lo, b = hi;
            if (nth >= n) {
                const int j  = ith / n;                 // index among node k's threads
                const int nk = (nth - k + n - 1) / n;   // threads of node k
                a = lo + (hi - lo) * j / nk;
                b = lo + (hi - lo) * (j + 1) / nk;
            }
            w->node[w->n_seg] = k;
            w->u0[w->n_seg]   = a;
            w->u1[w->n_seg]   = b;
            w->n_seg++;
            if (nth >= n) {
                break;
            }
        }
        return;
    }
    const int64_t nu = (ne01 + unit - 1) / unit;
    w->n_seg   = 1;
    w->node[0] = -1;
    w->u0[0]   = nu * ith / nth;
    w->u1[0]   = nu * (ith + 1) / nth;
}

// base pointer of expert a for the rows of segment node `node` (from ggml_cpu_mmid_work): row r of expert a
// (r in that node's range) is at base + r * nb01. node < 0: the usual data + a * nb02 (via the replica of
// the thread's node when src0 is a CPU_NUMA_REPL tensor)
static inline const char * ggml_cpu_mmid_expert_data(const struct ggml_compute_params * params,
                                                     const struct ggml_tensor * src0, int node, int64_t a) {
    if (node < 0 || !ggml_cpu_numa_is_sharded(src0)) {
        return (const char *) ggml_cpu_src_data(params, src0) + a * src0->nb[2];
    }
    int64_t r0, r1;
    ggml_cpu_numa_shard_rows(src0->ne[1], ggml_cpu_numa_shard_n, node, &r0, &r1);
    const char * part = (const char *) src0->data + ggml_cpu_numa_shard_part_offset(src0, ggml_cpu_numa_shard_n, node);
    // part + (a * |R_k| - r0) * nb01; the offset is negative only for an expert-0 base that is never
    // dereferenced below row r0
    return part + (a * (r1 - r0) - r0) * (int64_t) src0->nb[1];
}

// Single-copy tables row-sharded by node (numa-repl.cpp, task 055): GET_ROWS-only weights too large to
// replicate (> GGML_NUMA_REPL_MAX_MIB, i.e. the DSV4.1 Engram table) live in a CPU_NUMA_ROWS buffer. The layout
// is the standard one (row r at data + r * nb01); node k holds the contiguous rows [r0_k, r1_k)
// (ggml_cpu_numa_rows_part, page-aligned byte boundaries) and that byte range is mbind-ed to node k. GET_ROWS
// splits its indices by the node that holds the row (ggml_cpu_rows_work): the threads of node k fetch exactly
// the rows of node k. Any other op may read the tensor (standard layout). ggml_cpu_numa_rows_n is 0 when off.
extern int ggml_cpu_numa_rows_n;
bool ggml_cpu_numa_is_rows(const struct ggml_tensor * t);
// test hook (ggml_backend_cpu_numa_rows_set_trace): when set, GET_ROWS on a CPU_NUMA_ROWS tensor reports
// every (thread, row) it fetched, so a test can check each row was read by a thread of the node that holds it
typedef void (*ggml_cpu_numa_rows_trace_t)(int ith, int64_t row);
extern ggml_cpu_numa_rows_trace_t ggml_cpu_numa_rows_trace;

// rows [*r0, *r1) of node k of n for a tensor with nrows rows of row_bytes each: contiguous, inner boundaries
// rounded down to a multiple of the smallest row count whose bytes are a whole number of pages
static inline void ggml_cpu_numa_rows_part(const struct ggml_tensor * t, int n, int k, int64_t * r0, int64_t * r1) {
    const int64_t nrows = t->ne[1];
    const size_t row_bytes = t->nb[1];
    size_t a = GGML_NUMA_SHARD_PART_ALIGN, b = row_bytes;
    while (b != 0) { // gcd(page, row_bytes)
        const size_t t = a % b;
        a = b;
        b = t;
    }
    int64_t align = (int64_t) (GGML_NUMA_SHARD_PART_ALIGN / a);
    // These formats may be packed in four-row groups. Both alignments are powers of two.
    if (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q6_K) {
        align = MAX(align, 4);
    }
    *r0 = k == 0 ? 0 : MIN(nrows, ((int64_t) k * nrows / n) / align * align);
    *r1 = k == n - 1 ? nrows : MIN(nrows, ((int64_t) (k + 1) * nrows / n) / align * align);
}

// MUL_MAT assigns all columns of a weight row to its owner. With fewer threads
// than nodes, each thread also covers the parts of nodes without a worker.
static inline void ggml_cpu_numa_rows_matmul_work(const struct ggml_compute_params * params,
        const struct ggml_tensor * weight, int64_t unit, struct ggml_cpu_mmid_work * w) {
    const int ith = params->ith;
    const int nth = params->nth;
    const int n = ggml_cpu_numa_rows_n;
    const int stride = MIN(n, nth);
    const int rank = ith / stride;
    const int team = (nth - ith % stride + stride - 1) / stride;
    w->n_seg = 0;
    for (int k = ith % stride; k < n; k += stride) {
        int64_t r0, r1;
        ggml_cpu_numa_rows_part(weight, n, k, &r0, &r1);
        const int64_t lo = r0 / unit;
        const int64_t count = (r1 + unit - 1) / unit - lo;
        w->u0[w->n_seg] = lo + count * rank / team;
        w->u1[w->n_seg++] = lo + count * (rank + 1) / team;
    }
    if (ggml_cpu_numa_rows_trace) {
        for (int s = 0; s < w->n_seg; ++s) {
            for (int64_t r = w->u0[s] * unit; r < MIN(weight->ne[1], w->u1[s] * unit); ++r) {
                ggml_cpu_numa_rows_trace(ith, r);
            }
        }
    }
}

void ggml_cpu_numa_rows_trace_matmul(const struct ggml_compute_params * params, const struct ggml_tensor * op);

// GET_ROWS work split on a CPU_NUMA_ROWS src0: every thread walks all indices in the same order and takes the
// ones whose row lies on one of its nodes (nth >= n: node ith % n, then every nk-th such index among the nk
// threads of that node; nth < n: the nodes k with k % nth == ith, all of them). Each output row is still
// produced by exactly one thread with the same conversion, so the result is bit-identical to the plain split.
struct ggml_cpu_rows_work {
    int     n;                                  // nodes
    int     mask;                               // nodes of this thread (bit k)
    int     rank, n_rank;                       // index among / number of threads sharing the node
    int64_t cnt;                                // matching indices seen so far
    int64_t r1[GGML_NUMA_SHARD_MAX_NODES];      // end row of node k
};

static inline int ggml_cpu_rows_work_init(const struct ggml_compute_params * params, const struct ggml_tensor * src0,
                                          struct ggml_cpu_rows_work * w) {
    const int n = ggml_cpu_numa_rows_n;
    if (n <= 0 || !ggml_cpu_numa_is_rows(src0)) {
        return 0;
    }
    const int ith = params->ith;
    const int nth = params->nth;
    w->n    = n;
    w->mask = 0;
    w->cnt  = 0;
    for (int k = 0; k < n; ++k) {
        int64_t r0;
        ggml_cpu_numa_rows_part(src0, n, k, &r0, &w->r1[k]);
    }
    if (nth >= n) {
        const int k = ith % n;
        w->mask   = 1 << k;
        w->rank   = ith / n;
        w->n_rank = (nth - k + n - 1) / n;
    } else {
        for (int k = ith; k < n; k += nth) {
            w->mask |= 1 << k;
        }
        w->rank   = 0;
        w->n_rank = 1;
    }
    return 1;
}

// should this thread fetch row `row` (the next index in the common order)?
static inline int ggml_cpu_rows_take(struct ggml_cpu_rows_work * w, int64_t row) {
    int k = 0;
    while (k < w->n - 1 && row >= w->r1[k]) {
        k++;
    }
    if (((w->mask >> k) & 1) == 0) {
        return 0;
    }
    return (int) (w->cnt++ % w->n_rank) == w->rank;
}

#ifdef __cplusplus
}
#endif
