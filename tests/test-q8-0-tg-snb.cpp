// test-q8-0-tg-snb.cpp: Q8_0_R4 repack + batch-1..4 GEMV + PP fallback of the SNB Q8_0 TG path
// (ggml/src/ggml-cpu/arch/x86/snb-q8_0-gemv.h, task docs/tasks/020-q8_0-tg-kernel.md).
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
//   4. PP fallback (ncols = 5, 7, 16) vs the same double reference, on the exact F32 activations
//   5. column independence (identical columns -> identical rows)
//
// Exit code 0 = all checks pass, 1 = mismatch (first mismatches are printed).
//
// Build/run (SNB flags, ISA oracle):
//   scripts/snb-build.sh .dev/build-snb test-q8-0-tg-snb
//   scripts/oracle-run.sh --sde -- .dev/build-snb/bin/test-q8-0-tg-snb.exe

#include "ggml.h"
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
                    const int64_t row    = 4 * g + r;
                    const bool    valid  = row < nrows;
                    float         want_d = 0.0f;
                    if (valid) {
                        uint16_t h = 0;
                        memcpy(&h, &wplain[(size_t) row * row_bytes + (size_t) b * 34], 2);
                        want_d = ggml_fp16_to_fp32(h);
                    }
                    float got_d = 0.0f;
                    memcpy(&got_d, gs + 16 * b + 4 * r, 4);
                    if (got_d != want_d) {
                        fail("layout/scale", got_d, want_d);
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

    if (ncols <= 4) {
        const uint8_t * cols[4] = {
            apack.data(), apack.data() + act_stride, apack.data() + 2 * act_stride, apack.data() + 3 * act_stride,
        };
        snb_q8_0_gemv(k, nrows, ncols, wpack.data(), cols, act_stride, dst.data(), (size_t) nrows,
                      0, (nrows + 3) / 4 * 4);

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
            snb_q8_0_gemv(k, nrows, ncols, wpack.data(), cols, act_stride, dst2.data(), (size_t) nrows,
                          4 * (ng * t / 3), 4 * (ng * (t + 1) / 3));
        }
        for (size_t i = 0; i < dst.size(); ++i) {
            if (dst2[i] != dst[i]) {
                fail("row split", dst2[i], dst[i]);
            }
        }
    } else {
        // 4. PP fallback: exact F32 activations
        snb_q8_0_gemm_f32(k, nrows, ncols, wpack.data(), act.data(), (size_t) k * sizeof(float), dst.data(),
                          (size_t) nrows, 0, (nrows + 3) / 4 * 4);
        for (int c = 0; c < ncols; ++c) {
            for (int64_t r = 0; r < nrows; ++r) {
                double       mag  = 0.0;
                const double want = dot_f64(&wdeq[(size_t) r * (size_t) k], &act[(size_t) c * (size_t) k], k, &mag);
                check_close("pp fallback", dst[(size_t) c * (size_t) nrows + r], want, mag, 2e-6);
            }
        }
    }
}

int main() {
    printf("test-q8-0-tg-snb: Q8_0_R4 repack + GEMV + PP fallback (SNB: AVX1 float, 128-bit int)\n");
    printf("  group_bytes(5120) = %zu  tensor_bytes(5120, 5120) = %zu  act_col_stride(5120) = %zu\n",
           snb_q8_0_group_bytes(5120), snb_q8_0_tensor_bytes(5120, 5120), snb_q8_0_act_col_stride(5120));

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

    printf("  %ld value checks vs exact double reference: max rel %.3g, mean rel %.3g\n",
           g_rel_n, g_rel_max, g_rel_n ? g_rel_sum / (double) g_rel_n : 0.0);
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
