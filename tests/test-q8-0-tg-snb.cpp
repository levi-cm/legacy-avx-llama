// test-q8-0-tg-snb.cpp: Q8_0_R4 repack + batch-1..4 GEMV + PP paths of the SNB Q8_0 TG path
// (ggml/src/ggml-cpu/arch/x86/snb-q8_0-gemv.h, tasks docs/tasks/020-q8_0-tg-kernel.md and
// docs/tasks/043-q8_0-pp-gemm.md).
//
// The header is compiled straight into this test, so it checks exactly the kernels the backend
// runs -- with the SNB build shape (AVX1 float, 128-bit integer SIMD, no AVX2/FMA/F16C) and
// under the ISA oracle (sde.exe -snb).
//
// Checks
//   1. layout: every repacked quant byte and every fp32 scale equals the source block_q8_0
//      (quants bit-identical, scales exactly the widened fp16 delta -> nothing lost)
//   2. GEMV vs an independent double-precision reference: ncols = 1..4, rows 1..12 (incl. a
//      partial last group), k = 32..512, and a 3-thread row split that must be bit-identical
//   3. the same result under the *old* path's rounding (fp16-block-wise fp32 accumulation, as in
//      ggml_vec_dot_q8_0_q8_0): reports the relative deviation caused by the new summation order
//   4. 5 <= ncols <= 16 (speculative verification batches) stays on the per-column path: vs the same
//      double reference and bit-identical to a 4-column GEMV run
//   5. column independence (identical columns -> identical rows)
//   6. PP GEMM (ncols >= 17, task 043): vs the same double reference, bit-identical to the
//      per-column path and to the GEMV for every (row, column), and bit-identical under a row split
//   7. batched 3-D/4-D src0 through the backend (task 081, DSV4.1 wo_a): repacked, every dst slice
//      bit-identical to the 2-D R4 path on its (broadcast) weight slice, permuted src1, 1/2/3 threads
//      bit-identical, n <= 16 batch invariance, vs the double reference; ne01 % 4 != 0 stays plain
//
// Exit code 0 = all checks pass, 1 = mismatch (first mismatches are printed).
//
// Build/run (SNB flags, ISA oracle):
//   scripts/snb-build.sh .dev/build-snb test-q8-0-tg-snb
//   scripts/oracle-run.sh --sde -- .dev/build-snb/bin/test-q8-0-tg-snb.exe

#include "ggml.h"
#include "ggml-backend.h"
#include "snb-q8_0-gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fail  = 0;
static int g_shown = 0;

static void fail(const char * what, double got, double want) {
    g_fail++;
    if (g_shown++ < 20) {
        printf("FAIL %-22s got %.9g want %.9g\n", what, got, want);
    }
}

// --- data helpers -----------------------------------------------------------------------------

// deterministic pseudo random floats in [-1, 1)
static void rnd(std::vector<float> & v, uint32_t seed, float scale) {
    uint32_t s = seed * 1664525u + 1013904223u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (float) ((int32_t) (s >> 8) - (1 << 23)) / (float) (1 << 23) * scale;
    }
}

// q8_0 quantization exactly as ggml's quantize_row_q8_0_ref: d = amax/127 stored as fp16,
// q = roundf(x/d). `deq` is the dequantized value the kernel is expected to reproduce.
static void quantize_q8_0(const float * x, int64_t k, std::vector<uint8_t> & out, std::vector<float> & deq) {
    const int64_t nb = k / 32;
    out.resize((size_t) nb * 34);
    deq.resize((size_t) k);
    for (int64_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[b * 32 + j]));
        }
        const float    d  = amax / 127.0f;
        const float    id = d ? 1.0f / d : 0.0f;
        const uint16_t h  = ggml_fp32_to_fp16(d);
        const float    df = ggml_fp16_to_fp32(h);   // what the GGUF / the baseline vec_dot uses
        memcpy(&out[(size_t) b * 34], &h, 2);
        for (int j = 0; j < 32; ++j) {
            const int8_t q      = (int8_t) std::lround(x[b * 32 + j] * id);
            out[34 * b + 2 + j] = (uint8_t) q;
            deq[b * 32 + j]     = (float) q * df;
        }
    }
}

// the Q8_0 `from_float` the backend passes to snb_q8_0_pack_act
static void from_float_q8_0(const float * x, void * vy, int64_t k) {
    std::vector<uint8_t> tmp;
    std::vector<float>   deq;
    quantize_q8_0(x, k, tmp, deq);
    memcpy(vy, tmp.data(), tmp.size());
}

static double dot_f64(const float * a, const float * b, int64_t n, double * mag) {
    double s = 0.0;
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
        m += std::fabs((double) a[i] * (double) b[i]);
    }
    if (mag) {
        *mag = m;
    }
    return s;
}

// rounding of the old ggml_vec_dot_q8_0_q8_0 (AVX1 branch), same values: per block, the exact
// int32 dot is split into 4 lanes (4 products each), each lane is multiplied by (dx*dy) in fp32
// and added into an 8-lane accumulator, hsum at the end.
static float dot_old_rounding(const uint8_t * wplain_row, const uint8_t * aplain, int64_t k) {
    const int64_t nb = k / 32;
    float         acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * wb = wplain_row + (size_t) b * 34;
        const uint8_t * yb = aplain + (size_t) b * 34;
        uint16_t hx = 0, hy = 0;
        memcpy(&hx, wb, 2);
        memcpy(&hy, yb, 2);
        const float d = ggml_fp16_to_fp32(hx) * ggml_fp16_to_fp32(hy);
        for (int lane = 0; lane < 4; ++lane) {
            int32_t lsum = 0;
            for (int j = 0; j < 4; ++j) {
                lsum += (int32_t) (int8_t) wb[2 + 4 * lane + j] * (int32_t) (int8_t) yb[2 + 4 * lane + j];
                lsum += (int32_t) (int8_t) wb[2 + 16 + 4 * lane + j] * (int32_t) (int8_t) yb[2 + 16 + 4 * lane + j];
            }
            acc[4 * (b % 2) + lane] += (float) lsum * d;
        }
    }
    float s = 0.0f;
    for (float a : acc) {
        s += a;
    }
    return s;
}

// --- main check -------------------------------------------------------------------------------

static long   g_rel_n     = 0;
static double g_rel_max   = 0.0;
static double g_rel_sum   = 0.0;
static double g_old_max   = 0.0;
static double g_old_sum   = 0.0;
static long   g_old_n     = 0;
static long   g_gemm_exact_n = 0;   // GEMM elements found bit-identical to the per-column path

// `scale` is sum_i |a_i * b_i|; an fp32 dot product of n terms may deviate from the exact
// double value by a few eps * scale (n * 2^-24 at worst), so the tolerance is on that scale.
static void check_close(const char * what, double got, double want, double scale, double rel_tol) {
    const double rel = std::fabs(got - want) / std::max(scale, 1e-9);
    if (rel > rel_tol) {
        fail(what, got, want);
    }
    g_rel_max = std::max(g_rel_max, rel);
    g_rel_sum += rel;
    ++g_rel_n;
}

static void run_case(int64_t k, int64_t nrows, int ncols) {
    const int64_t nb = k / 32;

    // ---- source weights: plain block_q8_0 rows
    const size_t          row_bytes = (size_t) nb * 34;
    std::vector<uint8_t>  wplain((size_t) nrows * row_bytes);
    std::vector<float>    wdeq((size_t) nrows * (size_t) k);
    for (int64_t r = 0; r < nrows; ++r) {
        std::vector<float>   row((size_t) k);
        std::vector<uint8_t> q;
        std::vector<float>   d;
        rnd(row, (uint32_t) (17 * r + 3), 3.0f);
        quantize_q8_0(row.data(), k, q, d);
        memcpy(&wplain[(size_t) r * row_bytes], q.data(), row_bytes);
        memcpy(&wdeq[(size_t) r * (size_t) k], d.data(), (size_t) k * sizeof(float));
    }

    // ---- repack
    std::vector<uint8_t> wpack(snb_q8_0_tensor_bytes(k, nrows) + 64, 0xAA);
    snb_q8_0_repack(k, nrows, wplain.data(), wpack.data());

    // ---- 1. layout
    {
        const size_t gbytes = snb_q8_0_group_bytes(k);
        for (int64_t g = 0; g < (nrows + 3) / 4; ++g) {
            const uint8_t * gq = wpack.data() + (size_t) g * gbytes;
            const uint8_t * gs = gq + (size_t) nb * 128;
            for (int64_t b = 0; b < nb; ++b) {
                for (int r = 0; r < 4; ++r) {
                    const int64_t row   = 4 * g + r;
                    const bool    valid = row < nrows;
                    // byte-neutral layout: the 4 fp16 deltas are stored unchanged
                    uint16_t want_h = 0;
                    if (valid) {
                        memcpy(&want_h, &wplain[(size_t) row * row_bytes + (size_t) b * 34], 2);
                    }
                    uint16_t got_h = 0;
                    memcpy(&got_h, gs + 8 * b + 2 * r, 2);
                    if (got_h != want_h) {
                        fail("layout/scale", ggml_fp16_to_fp32(got_h), ggml_fp16_to_fp32(want_h));
                    }
                    for (int j = 0; j < 8; ++j) {
                        for (int i = 0; i < 4; ++i) {
                            int8_t want_q = 0;
                            if (valid) {
                                want_q = (int8_t) wplain[(size_t) row * row_bytes + (size_t) b * 34 + 2 + 4 * j + i];
                            }
                            const int8_t got_q = (int8_t) gq[128 * b + 16 * j + 4 * r + i];
                            if (got_q != want_q) {
                                fail("layout/quant", got_q, want_q);
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- GET_ROWS dequantization (a tied token embedding is read by GET_ROWS and MUL_MAT)
    for (int64_t r = 0; r < nrows; ++r) {
        std::vector<float> row((size_t) k);
        snb_q8_0_dequant_row(k, wpack.data(), r, row.data());
        for (int64_t i = 0; i < k; ++i) {
            const float want = wdeq[(size_t) r * (size_t) k + i];
            if (row[i] != want) {
                fail("dequant row", row[i], want);
            }
        }
    }

    // ---- activations (F32) and their Q8_0_A4 packs
    std::vector<float> act((size_t) ncols * (size_t) k);
    for (int c = 0; c < ncols; ++c) {
        std::vector<float> a((size_t) k);
        rnd(a, c == 1 ? 7u : (uint32_t) (991 * c + 7), 3.0f);   // c == 1 duplicates c == 0
        memcpy(&act[(size_t) c * (size_t) k], a.data(), (size_t) k * sizeof(float));
    }

    const size_t         act_stride = snb_q8_0_act_col_stride(k);
    const size_t         scratch    = snb_q8_0_act_scratch_bytes(k);
    std::vector<uint8_t> apack((size_t) ncols * act_stride + scratch + 64, 0x5A);
    std::vector<float>   adeq((size_t) ncols * (size_t) k);
    std::vector<uint8_t> aplain((size_t) ncols * row_bytes);
    {
        std::vector<uint8_t> q;
        std::vector<float>   d;
        for (int c = 0; c < ncols; ++c) {
            quantize_q8_0(&act[(size_t) c * (size_t) k], k, q, d);
            memcpy(&adeq[(size_t) c * (size_t) k], d.data(), (size_t) k * sizeof(float));
            memcpy(&aplain[(size_t) c * row_bytes], q.data(), row_bytes);
            snb_q8_0_pack_act(k, &act[(size_t) c * (size_t) k], apack.data() + (size_t) c * act_stride,
                              apack.data() + (size_t) ncols * act_stride, from_float_q8_0);
        }
    }

    std::vector<float> dst((size_t) ncols * (size_t) nrows, -4242.0f);
    const int64_t      gend = (nrows + 3) / 4 * 4;
    std::vector<float> sscale(snb_q8_0_gemm_scale_bytes(k) / sizeof(float), 0.0f);

    if (ncols >= SNB_Q8_0_PP_GEMM_MIN_COLS) {
        // 4. PP GEMM (task 043): 4 columns per pass, the ncols % 4 tail on the per-column path
        snb_q8_0_gemm_r4(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dst.data(),
                         (size_t) nrows, 0, gend, sscale.data());

        // the same weights and activations through the per-column path: every output element must
        // be equal bit for bit (same int32 block sums, same one fp32 multiply per block, same
        // summation order) - that is the property the n > 16 dispatch is allowed to rely on
        std::vector<float> dstc((size_t) ncols * (size_t) nrows, -999.0f);
        snb_q8_0_gemm_q8(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dstc.data(),
                         (size_t) nrows, 0, gend);
        long ncmp = 0;
        long nbad = 0;
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                if (dstc[(size_t) c * (size_t) nrows + r] != dst[(size_t) c * (size_t) nrows + r]) {
                    ++nbad;
                    fail("gemm vs per-column", dst[(size_t) c * (size_t) nrows + r],
                         dstc[(size_t) c * (size_t) nrows + r]);
                }
                ++ncmp;
            }
        }
        if (nbad == 0) {
            g_gemm_exact_n += ncmp;
        }

        // and the first four columns against a 4-column GEMV run (bit for bit as well)
        {
            const int          c4 = ncols < 4 ? ncols : 4;
            std::vector<float> dst4((size_t) c4 * (size_t) nrows, -777.0f);
            snb_q8_0_gemv(k, nrows, c4, wpack.data(), apack.data(), act_stride, dst4.data(),
                          (size_t) nrows, 0, gend);
            for (int c = 0; c < c4; ++c) {
                for (int64_t r = 0; r < nrows; ++r) {
                    if (dst4[(size_t) c * (size_t) nrows + r] != dst[(size_t) c * (size_t) nrows + r]) {
                        fail("gemm vs gemv", dst[(size_t) c * (size_t) nrows + r],
                             dst4[(size_t) c * (size_t) nrows + r]);
                    }
                }
            }
        }

        // 5. vs the exact double reference over the same int8 data and block scales
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                double       mag  = 0.0;
                const double want = dot_f64(&wdeq[(size_t) r * (size_t) k], &adeq[(size_t) c * (size_t) k], k, &mag);
                check_close("gemm vs exact", dst[(size_t) c * (size_t) nrows + r], want, mag, 2e-6);
            }
        }

        // 6. threading: the same rows from 3 different row ranges must be bit-identical
        {
            std::vector<float> dst2((size_t) ncols * (size_t) nrows, -12345.0f);
            const int64_t      ng = (nrows + 3) / 4;
            for (int t = 0; t < 3; ++t) {
                snb_q8_0_gemm_r4(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dst2.data(),
                                 (size_t) nrows, 4 * (ng * t / 3), 4 * (ng * (t + 1) / 3), sscale.data());
            }
            for (size_t i = 0; i < dst.size(); ++i) {
                if (dst2[i] != dst[i]) {
                    fail("gemm row split", dst2[i], dst[i]);
                }
            }
        }
    } else if (ncols <= 4) {
        snb_q8_0_gemv(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dst.data(), (size_t) nrows,
                      0, gend);

        // 2. vs exact double reference
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                double       mag  = 0.0;
                const double want = dot_f64(&wdeq[(size_t) r * (size_t) k], &adeq[(size_t) c * (size_t) k], k, &mag);
                check_close("gemv vs exact", dst[(size_t) c * (size_t) nrows + r], want, mag, 2e-6);
            }
        }

        // 3. vs the old path's float rounding (same int8 data, same fp16 scales)
        for (int64_t r = 0; r < nrows; ++r) {
            const float old_v = dot_old_rounding(&wplain[(size_t) r * row_bytes], aplain.data(), k);
            const float new_v = dst[(size_t) 0 * (size_t) nrows + r];
            double       mag  = 0.0;
            dot_f64(&wdeq[(size_t) r * (size_t) k], &adeq[(size_t) 0 * (size_t) k], k, &mag);
            const double rel  = std::fabs((double) new_v - (double) old_v) / std::max(mag, 1e-9);
            g_old_max = std::max(g_old_max, rel);
            g_old_sum += rel;
            ++g_old_n;
        }

        // 5. column independence: column 1 duplicates column 0
        if (ncols >= 2) {
            for (int64_t r = 0; r < nrows; ++r) {
                if (dst[(size_t) 1 * (size_t) nrows + r] != dst[(size_t) 0 * (size_t) nrows + r]) {
                    fail("identical columns differ", dst[(size_t) 1 * (size_t) nrows + r],
                         dst[(size_t) 0 * (size_t) nrows + r]);
                }
            }
        }

        // threading: the same rows computed by 3 different row ranges must be bit-identical
        std::vector<float> dst2((size_t) ncols * (size_t) nrows, -12345.0f);
        const int64_t      ng = (nrows + 3) / 4;
        for (int t = 0; t < 3; ++t) {
            snb_q8_0_gemv(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dst2.data(), (size_t) nrows,
                          4 * (ng * t / 3), 4 * (ng * (t + 1) / 3));
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            if (dst2[i] != dst[i]) {
                fail("row split", dst2[i], dst[i]);
            }
        }
    } else {
        // 4. 5 <= n <= 16 (speculative verification batches): the per-column path, unchanged
        snb_q8_0_gemm_q8(k, nrows, ncols, wpack.data(), apack.data(), act_stride, dst.data(),
                         (size_t) nrows, 0, gend);
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                double       mag  = 0.0;
                const double want = dot_f64(&wdeq[(size_t) r * (size_t) k], &adeq[(size_t) c * (size_t) k], k, &mag);
                check_close("pp columns", dst[(size_t) c * (size_t) nrows + r], want, mag, 2e-6);
            }
        }

        // and the first four columns must equal a 4-column GEMV run (bit for bit)
        std::vector<float> dst4((size_t) 4 * (size_t) nrows, -777.0f);
        snb_q8_0_gemv(k, nrows, 4, wpack.data(), apack.data(), act_stride, dst4.data(), (size_t) nrows,
                      0, gend);
        for (int c = 0; c < 4; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                if (dst4[(size_t) c * (size_t) nrows + r] != dst[(size_t) c * (size_t) nrows + r]) {
                    fail("pp vs gemv columns", dst[(size_t) c * (size_t) nrows + r],
                         dst4[(size_t) c * (size_t) nrows + r]);
                }
            }
        }
    }
}


// --- op-level A/B through the real backend ---------------------------------------------------
// Runs the same ggml_mul_mat twice in this process: weights in the plain CPU buffer (baseline
// vec_dot path) vs weights in the CPU_SNB_Q8_0 buffer (this task's repack + GEMV). That is the
// shipped code path, not the header copy, so it is the oracle for the end-to-end numerics.
static bool find_snb_buft(ggml_backend_buffer_type_t * out) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        return false;
    }
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    if (fn == nullptr) {
        return false;
    }
    for (ggml_backend_buffer_type_t * b = fn(dev); b && *b; ++b) {
        if (strcmp(ggml_backend_buft_name(*b), "CPU_SNB_Q8_0") == 0) {
            *out = *b;
            return true;
        }
    }
    return false;
}

struct ab_result {
    bool ok = false;
    int64_t k = 0, nrows = 0, ncols = 0;
    double max_rel = 0.0;
};

// one graph: weights (plain q8_0 bytes) in `buft`, activations F32, one MUL_MAT
static bool run_matmul(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                       int64_t k, int64_t nrows, int64_t ncols,
                       const std::vector<uint8_t> & wplain, const std::vector<float> & act,
                       std::vector<float> & out, bool use_view = false) {
    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    // use_view: the matmul reads the weight through a view (a view carries no `extra` of its own,
    // which is the case that silently fell through to the plain path once). Only offset 0 works for
    // a group-major layout, so this is a view of the same rows.
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, nrows);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, ncols);
    ggml_tensor * wv = w;
    if (use_view) {
        wv = ggml_view_2d(ctx, w, k, nrows, w->nb[1], 0);
    }
    ggml_tensor * y = ggml_mul_mat(ctx, wv, x);

    // like the model loader: the weight in `buft`, the activations and the output in the host buffer
    ggml_backend_buffer_t buf_w = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, w));
    if (buf_w == nullptr) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_alloc(buf_w, w, ggml_backend_buffer_get_base(buf_w));
    ggml_backend_buffer_t buf_rest = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (buf_rest == nullptr) {
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(w, wplain.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, act.data(), 0, ggml_nbytes(x));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    out.resize((size_t) ncols * (size_t) nrows);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf_rest);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    return ok;
}

static ab_result op_level_ab(int64_t k, int64_t nrows, int ncols) {
    ab_result res;
    res.k = k;
    res.nrows = nrows;
    res.ncols = ncols;

    ggml_backend_buffer_type_t snb = nullptr;
    if (!find_snb_buft(&snb)) {
        return res;
    }
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    if (backend == nullptr) {
        return res;
    }
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)),
            "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(backend, 1);
    }

    // source data
    const int64_t        nb = k / 32;
    std::vector<uint8_t> wplain((size_t) nrows * (size_t) nb * 34);
    std::vector<float>   wdeq((size_t) nrows * (size_t) k);
    for (int64_t r = 0; r < nrows; ++r) {
        std::vector<float>   row((size_t) k);
        std::vector<uint8_t> q;
        std::vector<float>   d;
        rnd(row, (uint32_t) (17 * r + 3), 2.0f);
        quantize_q8_0(row.data(), k, q, d);
        memcpy(&wplain[(size_t) r * (size_t) nb * 34], q.data(), (size_t) nb * 34);
        memcpy(&wdeq[(size_t) r * (size_t) k], d.data(), (size_t) k * sizeof(float));
    }
    std::vector<float> act((size_t) ncols * (size_t) k);
    for (int c = 0; c < ncols; ++c) {
        std::vector<float> a((size_t) k);
        rnd(a, (uint32_t) (991 * c + 7), 2.0f);
        memcpy(&act[(size_t) c * (size_t) k], a.data(), (size_t) k * sizeof(float));
    }

    std::vector<float> out_base, out_snb, out_view;
    const bool ok_base = run_matmul(backend, ggml_backend_cpu_buffer_type(), k, nrows, ncols, wplain, act, out_base);
    const bool ok_snb  = run_matmul(backend, snb,                             k, nrows, ncols, wplain, act, out_snb);
    const bool ok_view = run_matmul(backend, snb,                             k, nrows, ncols, wplain, act, out_view, true);
    res.ok = ok_base && ok_snb;
    if (ok_view) {
        for (size_t i = 0; i < out_snb.size(); ++i) {
            if (out_view[i] != out_snb[i]) {
                fail("view vs direct", out_view[i], out_snb[i]);
            }
        }
    } else {
        fail("view path failed", 0.0, 1.0);
    }
    if (res.ok) {
        // reference: the same q8_0 x q8_0 arithmetic with exact double accumulation, so the
        // deviation is measured against the data, not against one of the two implementations
        std::vector<float> adeq((size_t) ncols * (size_t) k);
        {
            std::vector<uint8_t> q;
            std::vector<float>   d;
            for (int c = 0; c < ncols; ++c) {
                quantize_q8_0(&act[(size_t) c * (size_t) k], k, q, d);
                memcpy(&adeq[(size_t) c * (size_t) k], d.data(), (size_t) k * sizeof(float));
            }
        }
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                double       mag  = 0.0;
                const double want = dot_f64(&wdeq[(size_t) r * (size_t) k], &adeq[(size_t) c * (size_t) k], k, &mag);
                const double got  = out_snb[(size_t) c * (size_t) nrows + r];
                const double base = out_base[(size_t) c * (size_t) nrows + r];
                res.max_rel = std::max(res.max_rel, std::fabs(got - base) / std::max(mag, 1e-9));
                check_close("op-level snb vs ref", got, want, mag, 2e-6);
                check_close("op-level base vs ref", base, want, mag, 2e-6);
            }
        }
    }

    ggml_backend_free(backend);
    return res;
}

// --- batched (3-D / 4-D) weights, task 081 --------------------------------------------------
// DSV4.1's attention output A projection `wo_a` is a 3-D Q8_0 weight [k, o_lora_rank, o_groups]
// multiplied with a *permuted* activation (ggml_permute(reshape_3d(out, k, groups, nt), 0, 2, 1, 3)).
// run_matmul_nd builds that op (permuted = true) or a contiguous 4-D src1 with broadcast
// (ne12 = r2 * ne02, ne13 = r3 * ne03), with the weight in `buft` like the model loader does.
// `act` is in logical order [k, ncols, ne12, ne13], `out` comes back as [nrows, ncols, ne12, ne13].
struct nd_shape {
    int64_t k, nrows, ne02, ne03, ncols, ne12, ne13;
    bool    permuted;
};

static bool run_matmul_nd(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const nd_shape & s,
                          const std::vector<uint8_t> & wplain, const std::vector<float> & act,
                          std::vector<float> & out, bool * repacked) {
    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, s.k, s.nrows, s.ne02, s.ne03);
    ggml_tensor * xb = s.permuted ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.k, s.ne12, s.ncols, s.ne13)
                                  : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.k, s.ncols, s.ne12, s.ne13);
    ggml_tensor * x = s.permuted ? ggml_permute(ctx, xb, 0, 2, 1, 3) : xb;   // [k, ncols, ne12, ne13]
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf_w = ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, w));
    if (buf_w == nullptr) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_alloc(buf_w, w, ggml_backend_buffer_get_base(buf_w));
    ggml_backend_buffer_t buf_rest = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    if (buf_rest == nullptr) {
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx);
        return false;
    }
    *repacked = w->extra != nullptr;   // the SNB buffer type's init_tensor marks a repacked tensor

    ggml_backend_tensor_set(w, wplain.data(), 0, ggml_nbytes(w));
    // logical act[k, c, i12, i13] -> the physical src1 buffer (permuted: base [k, ne12, ncols, ne13])
    std::vector<float> phys(act.size());
    for (int64_t i13 = 0; i13 < s.ne13; ++i13) {
        for (int64_t i12 = 0; i12 < s.ne12; ++i12) {
            for (int64_t c = 0; c < s.ncols; ++c) {
                const size_t src = (size_t) (((i13 * s.ne12 + i12) * s.ncols + c) * s.k);
                const size_t dst = s.permuted ? (size_t) (((i13 * s.ncols + c) * s.ne12 + i12) * s.k) : src;
                memcpy(&phys[dst], &act[src], (size_t) s.k * sizeof(float));
            }
        }
    }
    ggml_backend_tensor_set(xb, phys.data(), 0, ggml_nbytes(xb));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    out.resize((size_t) ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    ggml_backend_buffer_free(buf_rest);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx);
    return ok;
}

static ggml_backend_t cpu_backend(int n_threads) {
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    if (backend == nullptr) {
        return nullptr;
    }
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)),
            "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(backend, n_threads);
    }
    return backend;
}

static long g_nd_exact_n = 0;   // batched outputs found bit-identical to the 2-D R4 kernel on the slice

// One batched shape: (1) the weight really runs repacked, (2) every dst slice is bit-identical to the
// 2-D Q8_0_R4 path on its weight slice (i02 = i12 / r2, i03 = i13 / r3) with the slice's columns
// contiguous -- the batched dispatch changes no arithmetic, (3) vs the exact double reference, as is the
// plain vec_dot path, (4) 2 and 3 threads (the (slice, row group) split) bit-identical to 1 thread,
// (5) n <= 16: the first and last column are bit-identical to an n = 1 run of that column (batch invariance).
static bool op_level_nd(const nd_shape & s) {
    ggml_backend_buffer_type_t snb = nullptr;
    if (!find_snb_buft(&snb)) {
        return false;
    }
    const int64_t nb      = s.k / 32;
    const size_t  rbytes  = (size_t) nb * 34;
    const int64_t wrows   = s.nrows * s.ne02 * s.ne03;
    const int64_t nslices = s.ne12 * s.ne13;
    const int64_t r2      = s.ne12 / s.ne02;
    const int64_t r3      = s.ne13 / s.ne03;

    std::vector<uint8_t> wplain((size_t) wrows * rbytes);
    std::vector<float>   wdeq((size_t) wrows * (size_t) s.k);
    for (int64_t r = 0; r < wrows; ++r) {
        std::vector<float>   row((size_t) s.k);
        std::vector<uint8_t> q;
        std::vector<float>   d;
        rnd(row, (uint32_t) (29 * r + 11), 2.0f);
        quantize_q8_0(row.data(), s.k, q, d);
        memcpy(&wplain[(size_t) r * rbytes], q.data(), rbytes);
        memcpy(&wdeq[(size_t) r * (size_t) s.k], d.data(), (size_t) s.k * sizeof(float));
    }
    const int64_t      ncols_all = s.ncols * nslices;
    std::vector<float> act((size_t) ncols_all * (size_t) s.k);
    std::vector<float> adeq(act.size());
    for (int64_t j = 0; j < ncols_all; ++j) {
        std::vector<float>   a((size_t) s.k);
        std::vector<uint8_t> q;
        std::vector<float>   d;
        rnd(a, (uint32_t) (577 * j + 5), 2.0f);
        memcpy(&act[(size_t) j * (size_t) s.k], a.data(), (size_t) s.k * sizeof(float));
        quantize_q8_0(a.data(), s.k, q, d);
        memcpy(&adeq[(size_t) j * (size_t) s.k], d.data(), (size_t) s.k * sizeof(float));
    }

    ggml_backend_t be1 = cpu_backend(1);
    ggml_backend_t be2 = cpu_backend(2);
    ggml_backend_t be3 = cpu_backend(3);
    bool ok = be1 && be2 && be3;

    std::vector<float> o_snb, o_plain, o_t2, o_t3;
    bool rp_snb = false, rp_plain = false, rp_t = false;
    ok = ok && run_matmul_nd(be1, snb, s, wplain, act, o_snb, &rp_snb);
    ok = ok && run_matmul_nd(be1, ggml_backend_cpu_buffer_type(), s, wplain, act, o_plain, &rp_plain);
    ok = ok && run_matmul_nd(be2, snb, s, wplain, act, o_t2, &rp_t);
    ok = ok && run_matmul_nd(be3, snb, s, wplain, act, o_t3, &rp_t);
    if (!ok) {
        fail("nd: run failed", 0.0, 1.0);
    }
    if (ok && !rp_snb) {
        fail("nd: weight not repacked", 0.0, 1.0);
        ok = false;
    }

    double max_rel = 0.0;
    long   n_exact = 0;
    if (ok) {
        for (size_t i = 0; i < o_snb.size(); ++i) {
            if (memcmp(&o_snb[i], &o_t2[i], 4) != 0 || memcmp(&o_snb[i], &o_t3[i], 4) != 0) {
                fail("nd: 2/3 threads vs 1", o_t3[i], o_snb[i]);
            }
        }
        for (int64_t sl = 0; sl < nslices; ++sl) {
            const int64_t i12 = sl % s.ne12;
            const int64_t i13 = sl / s.ne12;
            const int64_t wsl = (i13 / r3) * s.ne02 + i12 / r2;   // weight slice
            // the 2-D path on this slice: weight rows of slice wsl, this slice's columns
            std::vector<uint8_t> w2(wplain.begin() + (size_t) (wsl * s.nrows) * rbytes,
                                    wplain.begin() + (size_t) ((wsl + 1) * s.nrows) * rbytes);
            std::vector<float>   a2(act.begin() + (size_t) (sl * s.ncols * s.k),
                                    act.begin() + (size_t) ((sl + 1) * s.ncols * s.k));
            std::vector<float>   o2;
            if (!run_matmul(be1, snb, s.k, s.nrows, s.ncols, w2, a2, o2)) {
                fail("nd: 2-D slice run failed", 0.0, 1.0);
                continue;
            }
            for (int64_t c = 0; c < s.ncols; ++c) {
                for (int64_t r = 0; r < s.nrows; ++r) {
                    const size_t i3d = (size_t) ((sl * s.ncols + c) * s.nrows + r);
                    const float  got = o_snb[i3d];
                    if (memcmp(&got, &o2[(size_t) (c * s.nrows + r)], 4) != 0) {
                        fail("nd: slice vs 2-D R4", got, o2[(size_t) (c * s.nrows + r)]);
                    } else {
                        ++n_exact;
                    }
                    double       mag  = 0.0;
                    const double want = dot_f64(&wdeq[(size_t) ((wsl * s.nrows + r) * s.k)],
                                                &adeq[(size_t) ((sl * s.ncols + c) * s.k)], s.k, &mag);
                    check_close("nd: snb vs ref", got, want, mag, 2e-6);
                    check_close("nd: plain vs ref", o_plain[i3d], want, mag, 2e-6);
                    max_rel = std::max(max_rel, std::fabs(got - (double) o_plain[i3d]) / std::max(mag, 1e-9));
                }
            }
        }
        // batch invariance: column c of an n <= 16 batch == the n = 1 run of that column
        if (s.ncols > 1 && s.ncols <= 16) {
            for (int64_t c : { (int64_t) 0, s.ncols - 1 }) {
                nd_shape s1 = s;
                s1.ncols = 1;
                std::vector<float> a1((size_t) nslices * (size_t) s.k);
                for (int64_t sl = 0; sl < nslices; ++sl) {
                    memcpy(&a1[(size_t) (sl * s.k)], &act[(size_t) ((sl * s.ncols + c) * s.k)], (size_t) s.k * sizeof(float));
                }
                std::vector<float> o1;
                bool rp1 = false;
                if (!run_matmul_nd(be1, snb, s1, wplain, a1, o1, &rp1) || !rp1) {
                    fail("nd: n=1 run failed", 0.0, 1.0);
                    continue;
                }
                for (int64_t sl = 0; sl < nslices; ++sl) {
                    for (int64_t r = 0; r < s.nrows; ++r) {
                        const float got  = o_snb[(size_t) ((sl * s.ncols + c) * s.nrows + r)];
                        const float want = o1[(size_t) (sl * s.nrows + r)];
                        if (memcmp(&got, &want, 4) != 0) {
                            fail("nd: batch invariance", got, want);
                        }
                    }
                }
            }
        }
        g_nd_exact_n += n_exact;
        printf("    k=%4lld rows=%3lld w=[%lld,%lld] src1=[%lld,%lld]%s cols=%2lld  repacked=%s  bit-identical to 2-D R4: %ld/%zu"
               "  max |snb-plain| / sum|a*b| = %.3g\n",
               (long long) s.k, (long long) s.nrows, (long long) s.ne02, (long long) s.ne03, (long long) s.ne12,
               (long long) s.ne13, s.permuted ? " permuted" : "         ", (long long) s.ncols, rp_snb ? "yes" : "NO",
               n_exact, o_snb.size(), max_rel);
    }

    if (be1) ggml_backend_free(be1);
    if (be2) ggml_backend_free(be2);
    if (be3) ggml_backend_free(be3);
    return ok;
}

int main() {
    printf("test-q8-0-tg-snb: Q8_0_R4 repack + GEMV + PP paths (SNB: AVX1 float, 128-bit int)\n");
    printf("  group_bytes(5120) = %zu  tensor_bytes(5120, 5120) = %zu  act_col_stride(5120) = %zu\n",
           snb_q8_0_group_bytes(5120), snb_q8_0_tensor_bytes(5120, 5120), snb_q8_0_act_col_stride(5120));
    printf("  PP GEMM from ncols = %d: %d columns per pass, %zu B scale scratch, %lld groups per row tile\n",
           SNB_Q8_0_PP_GEMM_MIN_COLS, SNB_Q8_0_GEMM_COLS, snb_q8_0_gemm_scale_bytes(5120),
           (long long) snb_q8_0_gemm_tile_groups(5120));

    const int64_t ks[]   = { 32, 64, 96, 320, 512 };
    const int64_t rows[] = { 1, 2, 3, 4, 5, 7, 8, 12 };

    for (int64_t k : ks) {
        for (int64_t r : rows) {
            for (int c = 1; c <= 4; ++c) {
                run_case(k, r, c);
            }
        }
    }
    for (int64_t k : ks) {
        for (int64_t r : rows) {
            for (int c : { 5, 7, 16 }) {
                run_case(k, r, c);
            }
        }
    }
    // PP GEMM: odd tails (17/18/19 = 1..3 columns on the per-column tail path), wider batches, and
    // one ubatch-512-shaped case (k = 512, 512 columns) like the op-level A/B below
    for (int64_t k : { 32, 96, 512 }) {
        for (int64_t r : { 1, 4, 5, 12 }) {
            for (int c : { 17, 18, 19, 32, 64 }) {
                run_case(k, r, c);
            }
        }
    }
    run_case(512, 12, 512);
    // row tiles: > 1 tile per thread row range (the scale scratch is reused per tile)
    for (int64_t r : { 40, 212, 576 }) {
        run_case(576, r, 17);
    }

    printf("  %ld value checks vs exact double reference: max rel %.3g, mean rel %.3g\n",
           g_rel_n, g_rel_max, g_rel_n ? g_rel_sum / (double) g_rel_n : 0.0);
    printf("  PP GEMM: %ld output elements compared to the per-column path, all bit-identical\n",
           g_gemm_exact_n);

    // op level: the shipped path (ggml-cpu.dll + CPU_SNB_Q8_0 buffer) vs the plain CPU path
    // SmolLM2-135M shapes + a few extremes
    const struct { int64_t k, nrows; int ncols; } ab_cases[] = {
        {  576,   576, 1 }, {  576,   192, 1 }, {  192,   576, 1 }, { 1536,   576, 1 },
        {  576,  1536, 1 }, {  576,  1536, 2 }, {  576,  1536, 8 }, {  576, 49152, 1 },
        {  576,   576, 17 }, {  576,   576, 33 }, {   96,    12, 19 },   // PP GEMM (ncols > 16)
        { 1024,   256, 1 }, {   32,     8, 1 }, {   96,    12, 4 },
    };
    bool ab_seen = false;
    for (const auto & c : ab_cases) {
        const ab_result r = op_level_ab(c.k, c.nrows, c.ncols);
        if (!r.ok) {
            continue;
        }
        if (!ab_seen) {
            printf("  op-level A/B (ggml-cpu.dll: CPU_SNB_Q8_0 vs plain CPU vec_dot):\n");
            ab_seen = true;
        }
        printf("    k=%5lld rows=%6lld cols=%2d  max |snb-base| / sum|a*b| = %.3g\n",
               (long long) r.k, (long long) r.nrows, (int) r.ncols, r.max_rel);
    }
    if (!ab_seen) {
        printf("  op-level A/B skipped: CPU_SNB_Q8_0 not registered in the loaded CPU backend\n");
    }

    // batched weights (task 081): DSV4.1 wo_a shape class (permuted src1, one weight slice per dst slice),
    // broadcast (r2 = 2), 4-D broadcast (r3 = 2), across GEMV (1..4), per-column (5..16) and PP GEMM (>= 17)
    if (ab_seen) {
        printf("  batched src0 (task 081), weight in CPU_SNB_Q8_0 vs the 2-D R4 path per slice and the plain path:\n");
        const nd_shape nd_cases[] = {
            // k, rows, ne02, ne03, ncols, ne12, ne13, permuted
            { 128, 32, 2, 1,  1, 2, 1, true  },   // tiny deepseek41 wo_a: [128, 32, 2], decode
            { 128, 32, 2, 1,  3, 2, 1, true  },
            { 128, 32, 2, 1,  9, 2, 1, true  },   // spec-decoding verification batch
            { 128, 32, 2, 1, 16, 2, 1, true  },
            { 128, 32, 2, 1, 17, 2, 1, true  },   // PP GEMM, 1-column tail
            { 128, 32, 2, 1, 33, 2, 1, true  },
            {  96,  8, 2, 1,  1, 4, 1, true  },   // broadcast r2 = 2
            {  96,  8, 2, 1,  5, 4, 1, true  },
            {  96,  8, 2, 1, 19, 4, 1, true  },
            {  64, 12, 2, 2,  2, 2, 4, false },   // 4-D, r3 = 2
            {  64, 12, 2, 2, 17, 2, 4, false },
            {  32,  4, 8, 1,  1, 8, 1, true  },   // many slices, one group each (thread split across slices)
            { 512, 64, 8, 1,  1, 8, 1, true  },   // DSV4.1 group count (8), decode
        };
        for (const nd_shape & s : nd_cases) {
            op_level_nd(s);
        }
        printf("  batched: %ld output elements bit-identical to the 2-D R4 kernel on their slice\n", g_nd_exact_n);

        // a batched weight with ne01 % 4 != 0 is not repacked (per-slice padding would add bytes): plain copy,
        // plain kernel, bit-identical to the plain CPU buffer
        ggml_backend_buffer_type_t snb = nullptr;
        find_snb_buft(&snb);
        const nd_shape     s = { 64, 6, 2, 1, 3, 2, 1, true };
        std::vector<uint8_t> wq((size_t) 12 * 2 * 34);
        for (int64_t r = 0; r < 12; ++r) {
            std::vector<float>   row(64);
            std::vector<uint8_t> q;
            std::vector<float>   d;
            rnd(row, (uint32_t) (7 * r + 1), 1.0f);
            quantize_q8_0(row.data(), 64, q, d);
            memcpy(&wq[(size_t) r * 68], q.data(), 68);
        }
        std::vector<float> a((size_t) 6 * 64);
        rnd(a, 99, 1.0f);
        std::vector<float> o_s, o_p;
        bool rp_s = true, rp_p = true;
        ggml_backend_t be = cpu_backend(1);
        const bool ok_s = be && run_matmul_nd(be, snb, s, wq, a, o_s, &rp_s);
        const bool ok_p = be && run_matmul_nd(be, ggml_backend_cpu_buffer_type(), s, wq, a, o_p, &rp_p);
        if (!ok_s || !ok_p || rp_s || o_s.size() != o_p.size() || memcmp(o_s.data(), o_p.data(), o_s.size() * 4) != 0) {
            fail("nd: rows % 4 != 0 must stay plain", rp_s ? 1.0 : 0.0, 0.0);
        } else {
            printf("    k=  64 rows=  6 w=[2,1] (rows %% 4 != 0): not repacked, bit-identical to the plain buffer\n");
        }
        if (be) ggml_backend_free(be);
    }
    if (g_old_n) {
        printf("  %ld rows: new kernel vs old vec_dot float rounding: max rel %.3g, mean rel %.3g\n",
               g_old_n, g_old_max, g_old_sum / (double) g_old_n);
    }

    if (g_fail) {
        printf("FAILED: %d mismatch(es)\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
