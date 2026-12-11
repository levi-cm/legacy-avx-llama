// TG micro-benchmark for snb-tune (task 033): see tgbench.h.
//
// The weight stream is the repacked MXFP4 R4 layout of the engine kernel (task 008): per group of
// 4 rows, nb = K/32 blocks of 64 B packed nibbles + 4 B E8M0 scales = 68 B per 32 weights x 4 rows
// (4.25 bpw). Byte 16L + 4r + c of a block holds row r: low nibble = weight 4L+c, high nibble =
// weight 16+4L+c. The inner loop is the same shape as the engine kernel: pshufb into the
// kvalues_mxfp4 + 12 LUT, pmaddubsw against pre-broadcast q8 quads, 4 of them summed in int16,
// one pmaddwd, the +12 offset removed with 12*sum(y), and two blocks per ymm float step.
//
// Sandy Bridge only: AVX1 float (ymm), SSSE3/SSE4.1 128-bit integer. No AVX2, FMA, F16C.
#include "tgbench.h"

#include "platform.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <new>
#include <thread>
#include <utility>

// The standalone tool does not include ggml.h; same hint as GGML_RESTRICT there.
#if defined(_MSC_VER)
#define TG_RESTRICT __restrict
#else
#define TG_RESTRICT __restrict__
#endif

namespace snbtune {
namespace {

constexpr std::size_t k_align       = 2ull << 20;
constexpr int         k_block_bytes = 68;   // 64 B nibbles + 4 B E8M0, per 32 weights x 4 rows
constexpr int         k_nb          = 128;  // K = 128 * 32 = 4096 weights per synthetic row

// kvalues_mxfp4 (0..24, unsigned) shifted by +12, so pshufb can decode a nibble directly.
const uint8_t k_lut[16] = { 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0 };

// float of the signed value: LUT[nibble] - 12  ->  mxfp4 value (0,1,2,3,4,6,8,12 and the negatives)
inline float lut_signed(uint8_t nibble) {
    return (float) k_lut[nibble & 0x0f] - 12.0f;
}

void * alloc_bytes(std::size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    try {
        return ::operator new(bytes, std::align_val_t(k_align));
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

void free_bytes(void * p) {
    if (p != nullptr) {
        ::operator delete(p, std::align_val_t(k_align));
    }
}

std::uint64_t xorshift64(std::uint64_t & s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// ---------------------------------------------------------------------------------------------
// activation side: one prepared column
// ---------------------------------------------------------------------------------------------

struct ActCol {
    std::vector<int8_t>  q;    // raw q8 quants, nb*32 values (self-test reference only)
    std::vector<float>   d;    // per-block activation scale, nb values (reference only)
    std::vector<uint8_t> yq;   // nb * 8 * 16 B: block b, quad j, the 4 quant bytes repeated 4x
    std::vector<float>   yd;   // (nb/2 + 1) * 8 floats: [0..3] = d(2j), [4..7] = d(2j+1)
    std::vector<int32_t> ys;   // nb * 4 int32: 12 * sum(q in block), repeated 4x
};

void prepare_column(ActCol & a, int nb, std::uint64_t & seed) {
    a.q.assign((std::size_t) nb * 32, 0);
    a.d.assign((std::size_t) nb, 0.0f);
    a.yq.assign((std::size_t) nb * 8 * 16, 0);
    a.yd.assign((((std::size_t) nb + 1) / 2 + 1) * 8, 0.0f);
    a.ys.assign((std::size_t) nb * 4, 0);

    for (int b = 0; b < nb; ++b) {
        a.d[(std::size_t) b] = 0.01f + 0.001f * (float) (xorshift64(seed) % 100);
        int32_t sum = 0;
        for (int k = 0; k < 32; ++k) {
            const int8_t v = (int8_t) ((int) (xorshift64(seed) % 255) - 127);
            a.q[(std::size_t) b * 32 + k] = v;
            sum += v;
        }
        const int32_t corr = 12 * sum;
        for (int r = 0; r < 4; ++r) {
            a.ys[(std::size_t) b * 4 + r] = corr;
        }
        for (int j = 0; j < 8; ++j) {
            uint8_t * dst = &a.yq[((std::size_t) b * 8 + j) * 16];
            for (int rep = 0; rep < 4; ++rep) {
                for (int c = 0; c < 4; ++c) {
                    dst[rep * 4 + c] = (uint8_t) a.q[(std::size_t) b * 32 + 4 * j + c];
                }
            }
        }
        // two blocks share one ymm float step: lanes 0..3 = d(2j), lanes 4..7 = d(2j+1)
        const std::size_t pair = (std::size_t) b / 2;
        const int half = b % 2;
        for (int rep = 0; rep < 4; ++rep) {
            a.yd[pair * 8 + (std::size_t) half * 4 + rep] = a.d[(std::size_t) b];
        }
    }
}

// Deterministic synthetic weights in the R4 layout. Returns the advanced seed.
std::uint64_t fill_weights(uint8_t * w, std::size_t groups, int nb, std::uint64_t seed) {
    std::uint64_t s = seed | 1ull;
    const std::size_t gstride = (std::size_t) nb * k_block_bytes;
    for (std::size_t g = 0; g < groups; ++g) {
        uint8_t * base = w + g * gstride;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = base + (std::size_t) b * 64;
            for (int i = 0; i < 64; ++i) {
                blk[i] = (uint8_t) (xorshift64(s) & 0xff);
            }
        }
        uint8_t * es = base + (std::size_t) nb * 64;
        for (int b = 0; b < nb; ++b) {
            for (int r = 0; r < 4; ++r) {
                es[(std::size_t) b * 4 + r] = (uint8_t) (124 + xorshift64(s) % 9);  // 2^-4 .. 2^4
            }
        }
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// the kernel (mirrors ggml/src/ggml-cpu/arch/x86/repack.cpp, mxfp4_r4_snb_*)
// ---------------------------------------------------------------------------------------------

template <int NC>
inline void r4_block(const uint8_t * TG_RESTRICT q, const uint8_t * const * y, const int32_t * const * ys,
                     __m128i * isum, const __m128i lut, const __m128i m4, const __m128i ones) {
    for (int h = 0; h < 2; ++h) {
        const __m128i p0 = _mm_loadu_si128((const __m128i *) (q + 32 * h));
        const __m128i p1 = _mm_loadu_si128((const __m128i *) (q + 32 * h + 16));
        const __m128i w0 = _mm_shuffle_epi8(lut, _mm_and_si128(p0, m4));                     // k-quad 2h
        const __m128i w1 = _mm_shuffle_epi8(lut, _mm_and_si128(p1, m4));                     // k-quad 2h+1
        const __m128i w2 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p0, 4), m4));  // k-quad 2h+4
        const __m128i w3 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(p1, 4), m4));  // k-quad 2h+5
        for (int c = 0; c < NC; ++c) {
            const __m128i * yq = (const __m128i *) y[c];
            const __m128i s01 = _mm_add_epi16(_mm_maddubs_epi16(w0, _mm_load_si128(yq + 2 * h + 0)),
                                              _mm_maddubs_epi16(w1, _mm_load_si128(yq + 2 * h + 1)));
            const __m128i s23 = _mm_add_epi16(_mm_maddubs_epi16(w2, _mm_load_si128(yq + 2 * h + 4)),
                                              _mm_maddubs_epi16(w3, _mm_load_si128(yq + 2 * h + 5)));
            const __m128i s32 = _mm_madd_epi16(_mm_add_epi16(s01, s23), ones);
            isum[c] = h == 0 ? s32 : _mm_add_epi32(isum[c], s32);
        }
    }
    for (int c = 0; c < NC; ++c) {
        const int32_t corr = ys[c][0];
        isum[c] = _mm_sub_epi32(isum[c], _mm_set1_epi32(corr));
    }
}

// Streams `ngroups` 4-row groups of `nb` blocks each. `sinks` receives 4 outputs per column.
template <int NC>
void tg_gemv(const uint8_t * TG_RESTRICT w, int ngroups, int nb,
             const ActCol * const * cols, float * sinks, int pf_bytes) {
    const std::size_t gstride = (std::size_t) nb * k_block_bytes;
    const __m128i lut  = _mm_loadu_si128((const __m128i *) k_lut);
    const __m128i m4   = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();

    for (int g = 0; g < ngroups; ++g) {
        const uint8_t * qs = w + (std::size_t) g * gstride;
        const uint8_t * es = qs + (std::size_t) nb * 64;
        const uint8_t * qs_end = qs + (std::size_t) (nb & ~1) * 64;

        const uint8_t * yp[NC];
        __m256 acc[NC];
        __m128 acc1[NC];
        for (int c = 0; c < NC; ++c) {
            yp[c]   = cols[c]->yq.data();
            acc[c]  = _mm256_setzero_ps();
            acc1[c] = _mm_setzero_ps();
        }

        int b = 0;
        while (qs < qs_end) {
            if (pf_bytes > 0) {
                _mm_prefetch((const char *) qs + pf_bytes, _MM_HINT_T0);
                _mm_prefetch((const char *) qs + pf_bytes + 64, _MM_HINT_T0);
            }
            const uint8_t * y0[NC];
            const uint8_t * y1[NC];
            const int32_t * s0[NC];
            const int32_t * s1[NC];
            __m128i isum0[NC];
            __m128i isum1[NC];
            for (int c = 0; c < NC; ++c) {
                y0[c] = yp[c];
                y1[c] = yp[c] + 128;
                s0[c] = cols[c]->ys.data() + (std::size_t) b * 4;
                s1[c] = s0[c] + 4;
            }
            r4_block<NC>(qs,      y0, s0, isum0, lut, m4, ones);
            r4_block<NC>(qs + 64, y1, s1, isum1, lut, m4, ones);

            // E8M0 of 2 blocks x 4 rows: byte e' -> (e' << 8) -> pavgw with 0 -> (e' << 7) -> fp32 e' << 23
            const __m128i e8  = _mm_loadl_epi64((const __m128i *) (es + (std::size_t) b * 4));
            const __m128i e16 = _mm_avg_epu16(_mm_unpacklo_epi8(zero, e8), zero);
            const __m256  dx  = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi16(zero, e16))),
                    _mm_castsi128_ps(_mm_unpackhi_epi16(zero, e16)), 1);
            for (int c = 0; c < NC; ++c) {
                const __m256 dy  = _mm256_loadu_ps(cols[c]->yd.data() + ((std::size_t) b / 2) * 8);
                const __m256 fi  = _mm256_cvtepi32_ps(
                        _mm256_insertf128_si256(_mm256_castsi128_si256(isum0[c]), isum1[c], 1));
                acc[c] = _mm256_add_ps(acc[c], _mm256_mul_ps(fi, _mm256_mul_ps(dx, dy)));
            }

            qs += 128;
            b  += 2;
            for (int c = 0; c < NC; ++c) {
                yp[c] += 256;
            }
        }
        if (nb & 1) {
            // odd block count: the last block with 128-bit float ops
            const uint8_t * y0[NC];
            const int32_t * s0[NC];
            __m128i isum0[NC];
            for (int c = 0; c < NC; ++c) {
                y0[c] = yp[c];
                s0[c] = cols[c]->ys.data() + (std::size_t) b * 4;
            }
            r4_block<NC>(qs, y0, s0, isum0, lut, m4, ones);
            int32_t e4 = 0;
            std::memcpy(&e4, es + (std::size_t) b * 4, sizeof(e4));
            const __m128i e16 = _mm_avg_epu16(_mm_unpacklo_epi8(zero, _mm_cvtsi32_si128(e4)), zero);
            const __m128  dx  = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, e16));
            for (int c = 0; c < NC; ++c) {
                const __m128 dxy = _mm_mul_ps(dx, _mm_set1_ps(cols[c]->yd[((std::size_t) b / 2) * 8]));
                acc1[c] = _mm_add_ps(acc1[c], _mm_mul_ps(_mm_cvtepi32_ps(isum0[c]), dxy));
            }
        }
        for (int c = 0; c < NC; ++c) {
            const __m128 r = _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(acc[c]),
                                                   _mm256_extractf128_ps(acc[c], 1)), acc1[c]);
            _mm_storeu_ps(sinks + 4 * c, r);
        }
    }
}

void dispatch_gemv(int n_cols, const ActCol * const * cols, const uint8_t * w, int ngroups, int nb,
                   float * sinks, int pf_bytes) {
    if (n_cols == 1) {
        tg_gemv<1>(w, ngroups, nb, cols, sinks, pf_bytes);
    } else if (n_cols == 2) {
        tg_gemv<2>(w, ngroups, nb, cols, sinks, pf_bytes);
    } else if (n_cols == 4) {
        tg_gemv<4>(w, ngroups, nb, cols, sinks, pf_bytes);
    } else {
        for (int c = 0; c < n_cols; ++c) {
            const ActCol * one[1] = { cols[c] };
            tg_gemv<1>(w, ngroups, nb, one, sinks + 4 * c, pf_bytes);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// scalar reference (self-test only)
// ---------------------------------------------------------------------------------------------

float scalar_dot(const uint8_t * g, int nb, const ActCol & col, int row) {
    const uint8_t * qs = g;
    const uint8_t * es = g + (std::size_t) nb * 64;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = qs + (std::size_t) b * 64;
        const uint8_t e = es[(std::size_t) b * 4 + row];
        // the kernel builds the fp32 bit pattern e' << 23, i.e. 2^(e'-127)
        const float dx = std::ldexp(1.0f, (int) e - 127);
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const int kk = k < 16 ? k : k - 16;
            const int L = kk / 4;
            const int c = kk % 4;
            const uint8_t byte = blk[16 * L + 4 * row + c];
            const uint8_t nib = k < 16 ? (uint8_t) (byte & 0x0f) : (uint8_t) (byte >> 4);
            sum += lut_signed(nib) * (float) col.q[(std::size_t) b * 32 + k];
        }
        acc += sum * dx * col.d[(std::size_t) b];
    }
    return acc;
}

}  // namespace

bool tg_kernel_selftest(std::vector<std::string> & warnings) {
    bool ok = true;
    // even and odd block counts: the kernel has a 128-bit tail for the odd case
    for (const int nb : { 3, k_nb }) {
        const std::size_t gstride = (std::size_t) nb * k_block_bytes;
        uint8_t * w = static_cast<uint8_t *>(alloc_bytes(2 * gstride));
        if (w == nullptr) {
            warnings.push_back("selftest: cannot allocate the TG weight buffer");
            return false;
        }
        std::uint64_t seed = fill_weights(w, 2, nb, 0x5EED0BADull);

        for (int n_cols = 1; n_cols <= 4; n_cols += 3) {  // 1 and 4: the measured shapes
            ActCol cols[4];
            for (int c = 0; c < n_cols; ++c) {
                prepare_column(cols[c], nb, seed);
            }
            const ActCol * ptrs[4] = { &cols[0], &cols[1], &cols[2], &cols[3] };
            float sinks[16] = { 0.0f };
            dispatch_gemv(n_cols, ptrs, w + gstride, 1, nb, sinks, 0);

            for (int c = 0; c < n_cols; ++c) {
                for (int r = 0; r < 4; ++r) {
                    const float ref = scalar_dot(w + gstride, nb, cols[c], r);
                    const float got = sinks[4 * c + r];
                    const float tol = 1e-3f * std::fabs(ref) + 1e-3f;
                    if (!(std::fabs(ref - got) <= tol)) {
                        std::printf("FAIL tg-kernel selftest: nb=%d cols=%d row=%d got %g, expected %g\n",
                                    nb, n_cols, r, (double) got, (double) ref);
                        ok = false;
                    }
                }
            }
        }
        free_bytes(w);
    }
    if (!ok) {
        warnings.push_back("selftest: the TG kernel model does not match its scalar reference");
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------
// measurement
// ---------------------------------------------------------------------------------------------

namespace {

// One thread's slice of the weight stream: which buffer and which 4-row groups of it.
struct TgPart {
    const uint8_t * w = nullptr;
    int begin         = 0;
    int count         = 0;
};

struct TgThreadArg {
    TgPart part;
    int    nb                 = k_nb;
    const ActCol * cols[4]    = { nullptr, nullptr, nullptr, nullptr };
    int    n_cols             = 1;
    int    pf_bytes           = 0;
    int    cpu                = -1;
    long   reps               = 1;
    double min_seconds        = 0.0;
    double deadline           = 0.0;
    std::atomic<int>  * ready = nullptr;
    std::atomic<bool> * go    = nullptr;
    double seconds            = 0.0;
    long   reps_done          = 0;
    std::uint64_t bytes       = 0;
    double sink               = 0.0;
};

void tg_worker(TgThreadArg * a) {
    platform::pin_current_thread(a->cpu);
    a->ready->fetch_add(1, std::memory_order_relaxed);
    while (!a->go->load(std::memory_order_acquire)) {
        platform::relax_cpu();
    }
    float sinks[16];
    for (int i = 0; i < 16; ++i) {
        sinks[i] = 0.0f;
    }
    const double t0 = platform::now_seconds();
    long done = 0;
    double acc = 0.0;
    // Every thread streams its own disjoint slice: starting at `begin`, `count` 4-row groups.
    const std::uint8_t * w = a->part.w + (std::size_t) a->part.begin * (std::size_t) a->nb * k_block_bytes;
    for (;;) {
        dispatch_gemv(a->n_cols, a->cols, w, a->part.count, a->nb, sinks, a->pf_bytes);
        for (int i = 0; i < 4 * a->n_cols; ++i) {
            acc += (double) sinks[i];
        }
        done = done + 1;
        // a point is at least `reps` passes and at least `min_seconds` long, so a single short pass
        // on a fast/cached dev host does not measure the timer resolution
        if (done >= a->reps && platform::now_seconds() - t0 >= a->min_seconds) {
            break;
        }
        if (platform::now_seconds() > a->deadline) {
            break;
        }
    }
    a->seconds   = platform::now_seconds() - t0;
    a->reps_done = done;
    a->bytes     = (std::uint64_t) a->part.count * (std::size_t) a->nb *
                   (std::size_t) k_block_bytes * (std::uint64_t) done;
    a->sink      = acc;
}

struct PointResult {
    double weights_per_s = 0.0;
    double gbs           = 0.0;
    double seconds       = 0.0;
    std::uint64_t weights = 0;
    std::uint64_t bytes   = 0;
    long reps             = 0;
};

PointResult run_point(const std::vector<TgPart> & parts, const std::vector<int> & cpus,
                      const std::vector<ActCol> & cols, int nb, int pf_bytes, long reps,
                      double min_seconds, double measure_max_seconds) {
    PointResult out;
    const std::size_t nthreads = cpus.size();
    if (nthreads == 0 || cols.empty() || parts.size() != nthreads || nb <= 0) {
        return out;
    }
    std::atomic<int>  ready{0};
    std::atomic<bool> go{false};
    const double deadline = platform::now_seconds() + measure_max_seconds;

    const ActCol * ptrs[4] = { &cols[0], &cols[0], &cols[0], &cols[0] };
    for (std::size_t c = 0; c < cols.size() && c < 4; ++c) {
        ptrs[c] = &cols[c];
    }

    std::vector<TgThreadArg> args(nthreads);
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (std::size_t i = 0; i < nthreads; ++i) {
        TgThreadArg & a = args[i];
        a.part    = parts[i];
        a.nb      = nb;
        a.n_cols  = (int) cols.size();
        for (int c = 0; c < 4; ++c) {
            a.cols[c] = ptrs[c];
        }
        a.pf_bytes    = pf_bytes;
        a.cpu         = cpus[i];
        a.reps        = reps;
        a.min_seconds = min_seconds;
        a.deadline    = deadline;
        a.ready    = &ready;
        a.go       = &go;
        threads.emplace_back(tg_worker, &a);
    }
    while (ready.load(std::memory_order_acquire) != (int) nthreads) {
        platform::relax_cpu();
    }
    go.store(true, std::memory_order_release);
    for (std::thread & t : threads) {
        t.join();
    }

    std::uint64_t bytes = 0;
    std::uint64_t weights = 0;
    double seconds = 0.0;
    long done = -1;
    for (const TgThreadArg & a : args) {
        seconds  = std::max(seconds, a.seconds);
        done     = done < 0 ? a.reps_done : std::min(done, a.reps_done);
        bytes   += a.bytes;
        weights += a.bytes * 32 / 17;  // 4.25 bits per weight
    }
    out.seconds       = seconds;
    out.bytes         = bytes;
    out.weights       = weights;
    out.reps          = done;
    out.gbs           = seconds > 0.0 ? (double) bytes / 1e9 / seconds : 0.0;
    out.weights_per_s = seconds > 0.0 ? (double) weights / seconds : 0.0;
    return out;
}

// threads per node sweep: half, three quarters, all physical cores, 1.5x, 2x (HT)
std::vector<int> thread_counts(int cores, int logical, int max_threads) {
    const int cap = max_threads > 0 ? std::min(max_threads, logical) : logical;
    std::vector<int> counts = {
        std::max(1, cores / 2),
        std::max(1, (3 * cores) / 4),
        cores,
        std::max(1, (3 * cores) / 2),
        std::min(logical, 2 * cores),
    };
    for (int & c : counts) {
        c = std::min(c, cap);
    }
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    return counts;
}

int threads_per_core_of(const Topology & topo, const std::vector<int> & cpus) {
    std::map<std::pair<int, int>, int> cores;
    for (const int cpu : cpus) {
        if (const CpuInfo * c = find_cpu(topo, cpu)) {
            cores[{c->package_id, c->core_id}] += 1;
        }
    }
    int tpc = 1;
    for (const auto & kv : cores) {
        tpc = std::max(tpc, kv.second);
    }
    return tpc;
}

// Splits `ngroups` groups of a node buffer over the threads that were pinned to that node.
std::size_t node_index(const Topology & topo, int node) {
    for (std::size_t i = 0; i < topo.nodes.size(); ++i) {
        if (topo.nodes[i].id == node) {
            return i;
        }
    }
    return 0;
}

std::vector<TgPart> make_parts(const Topology & topo, const std::vector<uint8_t *> & node_w,
                               const std::vector<int> & cpus, int ngroups) {
    std::vector<TgPart> parts;
    parts.reserve(cpus.size());

    // threads per node, in the order of `cpus` (select_cpus groups by node)
    std::map<int, int> per_node;
    for (const int cpu : cpus) {
        const CpuInfo * c = find_cpu(topo, cpu);
        per_node[c != nullptr ? c->node_id : 0] += 1;
    }
    std::map<int, int> used;
    for (const int cpu : cpus) {
        const CpuInfo * c = find_cpu(topo, cpu);
        const int node = c != nullptr ? c->node_id : 0;
        const int k    = used[node]++;
        const int n    = std::max(1, per_node[node]);
        const std::size_t idx = node_index(topo, node);
        TgPart p;
        p.w     = node_w[idx];
        p.begin = (ngroups * k) / n;
        p.count = (ngroups * (k + 1)) / n - p.begin;
        parts.push_back(p);
    }
    return parts;
}

}  // namespace

TgResults run_tg_benchmarks(const Topology & topo, const TgParams & params,
                            std::vector<std::string> & warnings) {
    TgResults res;

    res.kernel_ok = tg_kernel_selftest(warnings);
    if (!res.kernel_ok) {
        return res;
    }

    const double t_start = platform::now_seconds();
    const double deadline = params.budget_seconds > 0.0 ? t_start + params.budget_seconds : 0.0;
    auto out_of_time = [&deadline]() { return deadline > 0.0 && platform::now_seconds() > deadline; };

    const std::size_t nn  = topo.nodes.size();
    const std::size_t gstride = (std::size_t) k_nb * k_block_bytes;
    const std::size_t weights_bytes =
            std::max<std::size_t>(params.weights_bytes / gstride, 1) * gstride;
    const int ngroups = (int) (weights_bytes / gstride);
    res.weights_bytes = weights_bytes;
    res.nb_blocks     = k_nb;
    res.columns       = params.columns;

    // --- synthetic weights, one buffer per node, bound to that node -----------------------
    std::vector<uint8_t *> node_w(nn, nullptr);
    int bind_ok = 0;
    int bind_failed = 0;
    int bind_errno = 0;
    int bind_unavailable = 0;
    for (std::size_t i = 0; i < nn; ++i) {
        uint8_t * w = static_cast<uint8_t *>(alloc_bytes(weights_bytes));
        if (w == nullptr) {
            warnings.push_back("TG benchmark: cannot allocate " + std::to_string(weights_bytes >> 20) +
                               " MB of synthetic weights for node " + std::to_string(topo.nodes[i].id));
            break;
        }
        (void) platform::madvise_hugepage(w, weights_bytes);
        const int rc = platform::bind_memory_to_node(w, weights_bytes, topo.nodes[i].id);
        if (rc == 0) {
            ++bind_ok;
        } else if (rc < 0) {
            ++bind_unavailable;
        } else {
            ++bind_failed;
            if (bind_errno == 0) {
                bind_errno = rc;
            }
        }
        // First touch decides placement when mbind did not work: do it from a thread pinned to the
        // node, otherwise every buffer lands on whichever node the main thread runs on and the
        // per-node points would measure remote reads.
        const bool touch_pinned = rc != 0 && !topo.nodes[i].cpus.empty() &&
                                  platform::pin_current_thread(topo.nodes[i].cpus.front());
        std::uint64_t seed = params.seed + 1000 * (i + 1);
        fill_weights(w, (std::size_t) ngroups, k_nb, seed);  // also makes the pages resident
        if (touch_pinned) {
            platform::unpin_current_thread();
        }
        node_w[i] = w;
    }
    bool have_weights = nn > 0 && node_w[0] != nullptr;
    for (std::size_t i = 0; i < nn && have_weights; ++i) {
        have_weights = node_w[i] != nullptr;
    }
    if (!have_weights) {
        warnings.push_back("TG benchmark skipped: no synthetic weight buffers");
        for (uint8_t * w : node_w) {
            free_bytes(w);
        }
        return res;
    }
    if (bind_failed > 0) {
        warnings.push_back("TG benchmark: mbind failed for " + std::to_string(bind_failed) +
                           " node buffer(s) (errno " + std::to_string(bind_errno) +
                           "); the buffers were first-touched on their node instead, but expect some "
                           "remote reads - check the thread counts against the bandwidth matrix");
    }
    if (bind_unavailable > 0) {
        warnings.push_back("TG benchmark: no memory binding on this platform, the weights are local by "
                           "allocation order (dev host, not a target number)");
    }
    (void) bind_ok;

    // --- activation columns (prepared once, shared by all points) -------------------------
    std::vector<ActCol> cols;
    {
        std::uint64_t seed = params.seed * 7 + 3;
        for (int c = 0; c < 4; ++c) {
            ActCol a;
            prepare_column(a, k_nb, seed);
            cols.push_back(std::move(a));
        }
    }

    // --- per-node thread count sweep ------------------------------------------------------
    for (std::size_t i = 0; i < nn; ++i) {
        const int node   = topo.nodes[i].id;
        const int cores  = std::max(1, node_core_count(topo, node));
        const int logical = std::max(1, node_thread_count(topo, node));
        const std::vector<int> counts = thread_counts(cores, logical, params.max_threads);
        for (const int t : counts) {
            if (std::find(res.thread_counts.begin(), res.thread_counts.end(), t) == res.thread_counts.end()) {
                res.thread_counts.push_back(t);
            }
        }
        for (const int t : counts) {
            if (out_of_time()) {
                res.complete = false;
                warnings.push_back("TG benchmark: time budget exhausted, the per-node sweep is partial");
                break;
            }
            const std::vector<int> cpus = select_cpus(topo, {node}, t);
            if (cpus.empty()) {
                continue;
            }
            const std::vector<TgPart> parts = make_parts(topo, node_w, cpus, ngroups);
            const int tpc = threads_per_core_of(topo, cpus);
            for (const int n_cols : params.columns) {
                if (n_cols < 1 || n_cols > 4) {
                    continue;
                }
                std::vector<ActCol> use(cols.begin(), cols.begin() + n_cols);
                const PointResult r = run_point(parts, cpus, use, k_nb, 0, params.reps,
                                                params.min_seconds, params.measure_max_seconds);
                TgPoint p;
                p.node          = node;
                p.threads       = (int) cpus.size();
                p.cores         = (int) cpus.size() / std::max(1, tpc);
                p.ht            = (int) cpus.size() > cores;
                p.columns       = n_cols;
                p.reps          = r.reps;
                p.seconds       = r.seconds;
                p.bytes         = r.bytes;
                p.weights       = r.weights;
                p.gbs           = r.gbs;
                p.weights_per_s = r.weights_per_s;
                res.points.push_back(p);
            }
        }
    }
    std::sort(res.thread_counts.begin(), res.thread_counts.end());
    res.done = !res.points.empty();

    // --- decisions ------------------------------------------------------------------------
    auto mean_wps = [&](int threads, int n_cols) {
        double sum = 0.0;
        int    n   = 0;
        for (const TgPoint & p : res.points) {
            if (p.threads == threads && p.columns == n_cols && p.weights_per_s > 0.0) {
                sum += p.weights_per_s;
                ++n;
            }
        }
        return n > 0 ? sum / n : 0.0;
    };

    int    best_t     = 0;
    double best_wps   = 0.0;
    int    best_cores = 0;
    {
        std::vector<int> counts;
        for (const TgPoint & p : res.points) {
            if (p.columns != 1) {
                continue;
            }
            counts.push_back(p.threads);
            best_cores = std::max(best_cores, p.cores);
        }
        std::sort(counts.begin(), counts.end());
        counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
        for (const int t : counts) {
            const double wps = mean_wps(t, 1);
            // > 2 % more throughput to justify more threads (headroom, D20)
            if (wps > best_wps * 1.02) {
                best_wps = wps;
                best_t   = t;
            }
        }
    }
    res.chosen_threads_per_node = best_t;
    res.chosen_ht               = best_t > best_cores;

    // PP proxy: 4 columns, physical cores vs 2x cores (HT). HT wins only with > 5 %.
    if (best_cores > 0) {
        const double w_base = mean_wps(best_cores, 4);
        const double w_ht   = mean_wps(2 * best_cores, 4);
        if (w_base > 0.0) {
            res.chosen_ht_pp = w_ht > w_base * 1.05 ? 1 : 0;
            // the thread count the comparison was made at, per node: this is what the engine applies
            res.chosen_pp_threads_per_node = best_cores * (res.chosen_ht_pp > 0 ? 2 : 1);
        } else {
            warnings.push_back("TG benchmark: no 4-column point, PP hyperthreading left undecided");
        }
    }

    // --- all nodes at once at the chosen setting ------------------------------------------
    if (best_t > 0) {
        // `best_t` threads on *every* node: selecting one flat set would fill node 0's cores first
        // (select_cpus goes node by node), which would measure fewer nodes than the engine uses.
        std::vector<int> cpus;
        for (const NumaNode & n : topo.nodes) {
            const std::vector<int> part = select_cpus(topo, {n.id}, best_t);
            cpus.insert(cpus.end(), part.begin(), part.end());
        }
        if (!cpus.empty()) {
            const std::vector<TgPart> parts = make_parts(topo, node_w, cpus, ngroups);
            std::vector<ActCol> use(cols.begin(), cols.begin() + 1);
            const PointResult r = run_point(parts, cpus, use, k_nb, 0, params.reps,
                                            params.min_seconds, params.measure_max_seconds);
            res.all_nodes.threads          = (int) cpus.size();
            res.all_nodes.threads_per_node = best_t;
            res.all_nodes.ht               = best_t > best_cores;
            res.all_nodes.columns          = 1;
            res.all_nodes.weights          = r.weights;
            res.all_nodes.bytes            = r.bytes;
            res.all_nodes.seconds          = r.seconds;
            res.all_nodes.gbs              = r.gbs;
            res.all_nodes.weights_per_s    = r.weights_per_s;
            res.all_nodes_done             = r.gbs > 0.0;
        }
    }

    // --- prefetch distance sweep (node 0, chosen thread count, 1 column) ------------------
    if (best_t > 0 && !params.prefetch_sweep.empty()) {
        const int node = topo.nodes[0].id;
        const std::vector<int> cpus = select_cpus(topo, {node}, best_t);
        if (!cpus.empty() && params.prefetch_sweep.size() <= 32) {
            const std::vector<TgPart> parts = make_parts(topo, node_w, cpus, ngroups);
            std::vector<ActCol> use(cols.begin(), cols.begin() + 1);
            for (const int pf : params.prefetch_sweep) {
                if (pf < 0 || out_of_time()) {
                    continue;
                }
                const PointResult r = run_point(parts, cpus, use, k_nb, pf, params.reps,
                                                params.min_seconds, params.measure_max_seconds);
                TgPrefetchPoint pp;
                pp.bytes         = pf;
                pp.gbs           = r.gbs;
                pp.weights_per_s = r.weights_per_s;
                res.prefetch.push_back(pp);
            }
            res.prefetch_done = !res.prefetch.empty();
            double best = 0.0;
            for (const TgPrefetchPoint & pp : res.prefetch) {
                if (pp.weights_per_s > best) {
                    best = pp.weights_per_s;
                    res.best_prefetch_bytes = pp.bytes;
                }
            }
        }
    }

    for (uint8_t * w : node_w) {
        free_bytes(w);
    }
    return res;
}

}  // namespace snbtune
