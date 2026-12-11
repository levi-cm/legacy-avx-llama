// Bandwidth / latency / barrier microbenchmarks.
//
// BW kernel: read-reduce with 8 independent AVX1 accumulators (Sandy Bridge:
// 1x256-bit load/clk, no FMA) plus a non-temporal-store variant. Latency:
// pointer chase over a randomized cyclic permutation, one pointer per cache
// line, regions aligned/advised to 2 MB pages. Barriers: sense-reversing spin,
// flat and two-level, 128 B padded.
#include "bench.h"

#include "barrier.h"
#include "platform.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <new>
#include <thread>
#include <utility>

namespace snbtune {
namespace {

constexpr std::size_t k_align = 2ull << 20;  // 2 MB: huge-page friendly, page aligned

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

// 8 independent accumulators: enough to cover the ~6-8 cycle AVX add latency at
// one load per cycle without a loop-carried dependency.
float reduce8_avx(const float * p, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        a0 = _mm256_add_ps(a0, _mm256_load_ps(p + i + 0));
        a1 = _mm256_add_ps(a1, _mm256_load_ps(p + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_load_ps(p + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_load_ps(p + i + 24));
        a4 = _mm256_add_ps(a4, _mm256_load_ps(p + i + 32));
        a5 = _mm256_add_ps(a5, _mm256_load_ps(p + i + 40));
        a6 = _mm256_add_ps(a6, _mm256_load_ps(p + i + 48));
        a7 = _mm256_add_ps(a7, _mm256_load_ps(p + i + 56));
    }
    __m256 s0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    __m256 s1 = _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7));
    const __m256 s = _mm256_add_ps(s0, s1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, s);
    float r = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
    for (; i < n; ++i) {
        r += p[i];
    }
    return r;
}

// Scalar reference for the selftest (same order is not required, only the value).
float reduce_scalar(const float * p, std::size_t n) {
    float r = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        r += p[i];
    }
    return r;
}

// Write-bandwidth variant: non-temporal stores, no read-for-ownership traffic.
void stream_store_avx(float * p, std::size_t n, float v) {
    const __m256 val = _mm256_set1_ps(v);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_stream_ps(p + i, val);
    }
    for (; i < n; ++i) {
        p[i] = v;
    }
    _mm_sfence();
}

void fill_buffer(float * p, std::size_t n, std::uint64_t seed) {
    std::uint64_t s = seed | 1ull;
    for (std::size_t i = 0; i < n; ++i) {
        s = xorshift64(s);
        // small values keep the reduce in a numerically boring range
        p[i] = static_cast<float>(static_cast<int>(s >> 40) % 1000) * 1e-3f;
    }
}

void touch_buffer(float * p, std::size_t n) {
    // First touch: pages must be resident (and, after mbind, on the wanted node)
    // before the timed loops; reading untouched anon pages would read the
    // shared zero page instead of DRAM.
    stream_store_avx(p, n, 1.0f);
}

struct BwThreadArg {
    const float * src = nullptr;
    float * dst = nullptr;
    std::size_t n = 0;
    long reps = 0;
    int cpu = -1;
    bool nt = false;
    double deadline = 0.0;
    std::atomic<int> * ready = nullptr;
    std::atomic<bool> * go = nullptr;
    double seconds = 0.0;
    std::uint64_t bytes = 0;
    float sink = 0.0f;
};

void bw_worker(BwThreadArg * a) {
    platform::pin_current_thread(a->cpu);
    a->ready->fetch_add(1, std::memory_order_relaxed);
    while (!a->go->load(std::memory_order_acquire)) {
        platform::relax_cpu();
    }
    const double t0 = platform::now_seconds();
    float acc = 0.0f;
    std::uint64_t bytes = 0;
    for (long r = 0; r < a->reps; ++r) {
        if (a->nt) {
            stream_store_avx(a->dst, a->n, 1.0f + static_cast<float>(r));
        } else {
            acc += reduce8_avx(a->src, a->n);
        }
        bytes += static_cast<std::uint64_t>(a->n) * sizeof(float);
        if (platform::now_seconds() > a->deadline) {
            break;
        }
    }
    a->seconds = platform::now_seconds() - t0;
    a->bytes = bytes;
    a->sink = acc;
}

struct BwSample {
    double gbs = 0.0;
    double seconds = 0.0;
    std::uint64_t bytes = 0;
};

// Streams `reps` passes over the buffer split across `cpus`.
BwSample bw_pass(float * buf, std::size_t n_floats, const std::vector<int> & cpus, bool nt, long reps,
                 double measure_max_seconds) {
    BwSample out;
    if (cpus.empty() || n_floats == 0) {
        return out;
    }
    const std::size_t nthreads = cpus.size();
    const std::size_t chunk = (n_floats / nthreads) & ~static_cast<std::size_t>(63);
    if (chunk == 0) {
        return out;
    }

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    const double deadline = platform::now_seconds() + measure_max_seconds;

    std::vector<BwThreadArg> args(nthreads);
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (std::size_t i = 0; i < nthreads; ++i) {
        BwThreadArg & a = args[i];
        a.src = buf + i * chunk;
        a.dst = buf + i * chunk;
        a.n = chunk;
        a.reps = reps;
        a.cpu = cpus[i];
        a.nt = nt;
        a.deadline = deadline;
        a.ready = &ready;
        a.go = &go;
        threads.emplace_back(bw_worker, &a);
    }
    while (ready.load(std::memory_order_acquire) != static_cast<int>(nthreads)) {
        platform::relax_cpu();
    }
    go.store(true, std::memory_order_release);
    for (std::thread & t : threads) {
        t.join();
    }

    double seconds = 0.0;
    std::uint64_t bytes = 0;
    for (const BwThreadArg & a : args) {
        seconds = std::max(seconds, a.seconds);
        bytes += a.bytes;
    }
    out.seconds = seconds;
    out.bytes = bytes;
    out.gbs = seconds > 0.0 ? static_cast<double>(bytes) / 1e9 / seconds : 0.0;
    return out;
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

// ---------------------------------------------------------------------------
// latency: pointer chase over a randomized cyclic permutation
// ---------------------------------------------------------------------------

char * chase(char * p, long hops) {
    for (long i = 0; i < hops; ++i) {
        p = *reinterpret_cast<char * volatile *>(p);
    }
    return p;
}

struct LatencyRegion {
    char * base = nullptr;
    std::size_t bytes = 0;
    std::size_t stride = 64;
    long lines = 0;
    int thp = -1;
    bool advised = false;
};

bool build_latency_region(LatencyRegion & r, std::size_t bytes, std::size_t stride, std::uint64_t seed,
                          bool bind, int node, std::vector<std::string> & warnings) {
    r = LatencyRegion();
    if (stride < sizeof(void *)) {
        stride = sizeof(void *);
    }
    bytes = (bytes / stride) * stride;
    if (bytes < stride * 1024) {
        warnings.push_back("latency region too small; skipped");
        return false;
    }
    char * base = static_cast<char *>(alloc_bytes(bytes));
    if (base == nullptr) {
        warnings.push_back("latency region allocation failed");
        return false;
    }
    if (bind) {
        (void) platform::bind_memory_to_node(base, bytes, node);
    }
    r.advised = platform::madvise_hugepage(base, bytes);
    std::memset(base, 0, bytes);  // resident pages before the chase

    const long lines = static_cast<long>(bytes / stride);
    std::vector<std::uint32_t> order(static_cast<std::size_t>(lines));
    for (long i = 0; i < lines; ++i) {
        order[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    std::uint64_t s = seed | 1ull;
    for (long i = lines - 1; i > 0; --i) {
        const long j = static_cast<long>(xorshift64(s) % static_cast<std::uint64_t>(i + 1));
        std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(j)]);
    }
    // Link i -> i+1 (cyclic permutation, one cycle covering every line).
    for (long i = 0; i < lines; ++i) {
        const long next = (i + 1) % lines;
        char ** slot = reinterpret_cast<char **>(base + static_cast<std::size_t>(order[static_cast<std::size_t>(i)]) * stride);
        *slot = base + static_cast<std::size_t>(order[static_cast<std::size_t>(next)]) * stride;
    }
    r.base = base;
    r.bytes = bytes;
    r.stride = stride;
    r.lines = lines;
    const long huge_kb = platform::anon_hugepages_kb(base, bytes);
    r.thp = huge_kb < 0 ? -1 : (huge_kb > 0 ? 1 : 0);
    return true;
}

double measure_latency(LatencyRegion & r, int cpu, bool * cycle_ok) {
    platform::pin_current_thread(cpu);
    char * end = chase(r.base, r.lines);
    *cycle_ok = (end == r.base);
    const double t0 = platform::now_seconds();
    (void) chase(r.base, r.lines);
    const double t1 = platform::now_seconds();
    return (t1 - t0) * 1e9 / static_cast<double>(r.lines);
}

// ---------------------------------------------------------------------------
// barrier measurement
// ---------------------------------------------------------------------------

struct BarrierArg {
    FlatBarrier * flat = nullptr;
    HierBarrier * hier = nullptr;
    int tid = 0;
    int cpu = -1;
    long rounds = 0;
    long rounds_done = 0;
    long warmup_rounds = 0;
    double deadline = 0.0;
    std::atomic<int> * ready = nullptr;
    std::atomic<bool> * go = nullptr;
    double seconds = 0.0;
};

void barrier_worker(BarrierArg * a) {
    platform::pin_current_thread(a->cpu);
    a->ready->fetch_add(1, std::memory_order_relaxed);
    while (!a->go->load(std::memory_order_acquire)) {
        platform::relax_cpu();
    }
    // Warmup rounds (timed out): first touch of the barrier lines, page faults
    // and cold caches must not land in the measurement.
    for (long r = 0; r < a->warmup_rounds; ++r) {
        if (a->flat != nullptr) {
            a->flat->wait(a->tid);
        } else {
            a->hier->wait(a->tid);
        }
    }
    const double t0 = platform::now_seconds();
    long done = 0;
    for (long r = 0; r < a->rounds; ++r) {
        if (a->flat != nullptr) {
            a->flat->wait(a->tid);
        } else {
            a->hier->wait(a->tid);
        }
        done = r + 1;
        if ((r & 63) == 0 && platform::now_seconds() > a->deadline) {
            break;
        }
    }
    a->seconds = platform::now_seconds() - t0;
    a->rounds_done = done;
}

BarrierPoint run_barrier(const Topology & topo, const std::vector<int> & cpus, bool hierarchical, long rounds,
                         double measure_max_seconds) {
    BarrierPoint point;
    point.threads = static_cast<int>(cpus.size());
    point.nodes = 1;
    point.rounds = rounds;
    point.threads_per_core = threads_per_core_of(topo, cpus);
    if (cpus.size() < 2 || rounds <= 0) {
        return point;
    }

    std::vector<int> node_of_tid;
    node_of_tid.reserve(cpus.size());
    if (hierarchical) {
        std::map<int, std::vector<int>> groups;
        for (const int cpu : cpus) {
            const CpuInfo * c = find_cpu(topo, cpu);
            groups[c != nullptr ? c->node_id : 0].push_back(cpu);
        }
        std::size_t n_per = static_cast<std::size_t>(-1);
        for (const auto & kv : groups) {
            n_per = std::min(n_per, kv.second.size());
        }
        if (n_per == static_cast<std::size_t>(-1) || n_per == 0) {
            return point;
        }
        point.nodes = static_cast<int>(groups.size());
        point.threads = static_cast<int>(n_per * groups.size());
        for (const auto & kv : groups) {
            for (std::size_t i = 0; i < n_per; ++i) {
                node_of_tid.push_back(kv.first);
            }
        }
        if (point.threads < 2) {
            return point;
        }
    }
    const std::size_t nthreads = static_cast<std::size_t>(point.threads);
    std::vector<int> used(cpus.begin(), cpus.begin() + static_cast<long>(nthreads));
    if (hierarchical) {
        // Keep group order: rebuild used[] from the groups above in the same order.
        used.clear();
        std::map<int, std::vector<int>> groups;
        for (const int cpu : cpus) {
            const CpuInfo * c = find_cpu(topo, cpu);
            groups[c != nullptr ? c->node_id : 0].push_back(cpu);
        }
        const std::size_t n_per = nthreads / static_cast<std::size_t>(point.nodes);
        for (const auto & kv : groups) {
            for (std::size_t i = 0; i < n_per; ++i) {
                used.push_back(kv.second[i]);
            }
        }
        point.threads_per_core = threads_per_core_of(topo, used);
    }

    // Report how many NUMA nodes the participants actually came from.
    {
        std::map<int, int> nodes_used;
        for (const int cpu : used) {
            const CpuInfo * c = find_cpu(topo, cpu);
            nodes_used[c != nullptr ? c->node_id : 0] += 1;
        }
        point.nodes = static_cast<int>(nodes_used.size());
    }

    FlatBarrier flat(static_cast<int>(nthreads));
    HierBarrier hier(node_of_tid, point.nodes, static_cast<int>(nthreads / static_cast<std::size_t>(point.nodes)));

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    const double deadline = platform::now_seconds() + measure_max_seconds;
    std::vector<BarrierArg> args(nthreads);
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (std::size_t i = 0; i < nthreads; ++i) {
        BarrierArg & a = args[i];
        a.flat = hierarchical ? nullptr : &flat;
        a.hier = hierarchical ? &hier : nullptr;
        a.tid = static_cast<int>(i);
        a.cpu = used[i];
        a.rounds = rounds;
        a.warmup_rounds = 64;
        a.deadline = deadline;
        a.ready = &ready;
        a.go = &go;
        threads.emplace_back(barrier_worker, &a);
    }
    while (ready.load(std::memory_order_acquire) != static_cast<int>(nthreads)) {
        platform::relax_cpu();
    }
    go.store(true, std::memory_order_release);
    for (std::thread & t : threads) {
        t.join();
    }
    double seconds = 0.0;
    long done = rounds;
    for (const BarrierArg & a : args) {
        seconds = std::max(seconds, a.seconds);
        done = std::min(done, a.rounds_done);
    }
    point.rounds = done;
    point.ns_per_round = done > 0 ? seconds * 1e9 / static_cast<double>(done) : 0.0;
    return point;
}

// Two-thread bookkeeping check for both barrier types (no timing).
bool barrier_round_check(bool hierarchical) {
    constexpr int nthreads = 2;
    constexpr long rounds = 200;
    std::vector<int> node_of_tid = {0, 1};  // two groups of one: exercises the root path
    FlatBarrier flat(nthreads);
    HierBarrier hier(node_of_tid, 2, 1);
    std::vector<std::atomic<int>> counters(nthreads);
    for (auto & c : counters) {
        c.store(0, std::memory_order_relaxed);
    }
    std::atomic<int> errors{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    for (int tid = 0; tid < nthreads; ++tid) {
        threads.emplace_back([&, tid]() {
            ready.fetch_add(1, std::memory_order_relaxed);
            while (!go.load(std::memory_order_acquire)) {
                platform::relax_cpu();
            }
            for (long r = 0; r < rounds; ++r) {
                counters[static_cast<std::size_t>(tid)].store(static_cast<int>(r + 1), std::memory_order_relaxed);
                if (hierarchical) {
                    hier.wait(tid);
                } else {
                    flat.wait(tid);
                }
            }
            // After the last release every counter must show the full round
            // count: a premature release would be caught here.
            for (int t = 0; t < nthreads; ++t) {
                if (counters[static_cast<std::size_t>(t)].load(std::memory_order_relaxed) != rounds) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    while (ready.load(std::memory_order_acquire) != nthreads) {
        platform::relax_cpu();
    }
    go.store(true, std::memory_order_release);
    for (std::thread & t : threads) {
        t.join();
    }
    return errors.load() == 0;
}

std::string mbind_status(int ok, int failed, int unavailable) {
    if (ok > 0 && failed == 0 && unavailable == 0) {
        return "ok";
    }
    if (ok > 0) {
        return "partial";
    }
    if (failed > 0) {
        return "failed";
    }
    return "unavailable";
}

}  // namespace

// ---------------------------------------------------------------------------
// public entry points
// ---------------------------------------------------------------------------

SelfTest run_selftest(const Topology & topo, const BenchParams & params, std::vector<std::string> & warnings) {
    SelfTest st;

    const std::size_t n = 1u << 16;
    float * buf = static_cast<float *>(alloc_bytes(n * sizeof(float)));
    if (buf != nullptr) {
        fill_buffer(buf, n, params.seed);
        const double ref = reduce_scalar(buf, n);
        const double got = reduce8_avx(buf, n);
        st.read_reduce = std::fabs(ref - got) <= 1e-5 * static_cast<double>(n) + 1e-3;
        free_bytes(buf);
    }
    if (!st.read_reduce) {
        warnings.push_back("selftest: AVX read-reduce does not match the scalar reference");
    }

    st.barrier_rounds = barrier_round_check(false) && barrier_round_check(true);
    if (!st.barrier_rounds) {
        warnings.push_back("selftest: barrier released a thread early (round bookkeeping mismatch)");
    }
    (void) topo;
    return st;
}

BenchResults run_benchmarks(const Topology & topo, const BenchParams & params, std::vector<std::string> & warnings) {
    BenchResults res;
    const double t_start = platform::now_seconds();
    const double deadline = t_start + (params.max_seconds > 0.0 ? params.max_seconds : 1e9);
    const int max_threads = params.max_threads > 0 ? params.max_threads : 1 << 20;

    auto out_of_time = [&deadline]() { return platform::now_seconds() > deadline; };

    // --- buffers, one per node, bound to that node ------------------------
    std::vector<float *> node_bufs(topo.nodes.size(), nullptr);
    std::size_t buffer_bytes = (params.buffer_bytes / 64) * 64;
    if (buffer_bytes == 0) {
        buffer_bytes = 1ull << 20;
    }
    int bind_ok = 0;
    int bind_failed = 0;
    int bind_unavailable = 0;
    for (std::size_t i = 0; i < topo.nodes.size(); ++i) {
        const NumaNode & node = topo.nodes[i];
        void * raw = alloc_bytes(buffer_bytes);
        if (raw == nullptr) {
            warnings.push_back("cannot allocate a " + std::to_string(buffer_bytes >> 20) +
                               " MB buffer for node " + std::to_string(node.id));
            break;
        }
        (void) platform::madvise_hugepage(raw, buffer_bytes);
        const int rc = platform::bind_memory_to_node(raw, buffer_bytes, node.id);
        if (rc == 0) {
            ++bind_ok;
        } else if (rc > 0) {
            ++bind_failed;
            if (bind_failed == 1) {
                warnings.push_back("mbind to node " + std::to_string(node.id) +
                                   " failed (errno " + std::to_string(rc) +
                                   "); bandwidth may be first-touch local only");
            }
        } else {
            ++bind_unavailable;
        }
        node_bufs[i] = static_cast<float *>(raw);
        // task 056: without a binding the first touch places the pages - do it from the node (like the TG
        // bench), else every "node" buffer lands on the main thread's node and the remote/local matrix
        // (the NUMA mode decision) measures nothing
        const bool touch_pinned = rc != 0 && !node.cpus.empty() && platform::pin_current_thread(node.cpus.front());
        touch_buffer(node_bufs[i], buffer_bytes / sizeof(float));
        if (touch_pinned) {
            platform::unpin_current_thread();
        }
    }
    res.mbind = mbind_status(bind_ok, bind_failed, bind_unavailable);
    if (bind_unavailable > 0) {
        warnings.push_back("no memory binding on this platform (Windows dev fallback): "
                           "all buffers are node-local by first touch");
    }

    const std::size_t n_floats = buffer_bytes / sizeof(float);

    // --- local bandwidth ---------------------------------------------------
    if (params.run_bw && !out_of_time()) {
        bool complete = true;
        for (std::size_t i = 0; i < topo.nodes.size(); ++i) {
            if (node_bufs[i] == nullptr) {
                break;
            }
            const NumaNode & node = topo.nodes[i];
            const int cores = std::max(1, node_core_count(topo, node.id));
            // "all cores of that node" = one thread per physical core; HT is
            // characterised by the barrier section (1 vs 2 threads/core).
            const int cap = std::max(1, std::min(cores, max_threads));
            std::vector<int> counts = {1, std::max(1, std::min(cap, cores / 2)), cap};
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());

            NodeBw nb;
            nb.node = node.id;
            for (const int t : counts) {
                if (out_of_time()) {
                    complete = false;
                    break;
                }
                const std::vector<int> cpus = select_cpus(topo, {node.id}, t);
                BwPoint point;
                point.threads = static_cast<int>(cpus.size());
                if (point.threads < 1) {
                    continue;
                }
                const BwSample rd = bw_pass(node_bufs[i], n_floats, cpus, false, params.bw_reps_local,
                                            params.measure_max_seconds);
                point.read_gbs = rd.gbs;
                point.read_seconds = rd.seconds;
                point.read_bytes = rd.bytes;
                if (out_of_time()) {
                    complete = false;
                }
                const BwSample st = bw_pass(node_bufs[i], n_floats, cpus, true, params.bw_reps_local,
                                            params.measure_max_seconds);
                point.nt_store_gbs = st.gbs;
                point.store_seconds = st.seconds;
                point.store_bytes = st.bytes;
                nb.points.push_back(point);
                if (out_of_time()) {
                    complete = false;
                }
            }
            res.local.push_back(std::move(nb));
            res.bw_done = true;
        }
        res.bw_complete = complete;
    }
    if (params.run_bw && !res.bw_done) {
        warnings.push_back("bandwidth phase skipped: time budget exhausted");
    }

    // --- node-to-node bandwidth matrix ------------------------------------
    if (params.run_bw && !out_of_time() && node_bufs.size() == topo.nodes.size()) {
        const std::size_t nn = topo.nodes.size();
        res.matrix.read.assign(nn, std::vector<double>(nn, 0.0));
        res.matrix.read_1t.assign(nn, std::vector<double>(nn, 0.0));
        res.matrix.nt_store.assign(nn, std::vector<double>(nn, 0.0));
        res.matrix.threads.assign(nn, 0);
        bool complete = true;
        for (std::size_t i = 0; i < nn && !out_of_time(); ++i) {
            const int cores = std::max(1, node_core_count(topo, topo.nodes[i].id));
            const int cap = std::max(1, std::min(cores, max_threads));
            const std::vector<int> one = select_cpus(topo, {topo.nodes[i].id}, 1);
            const std::vector<int> all = select_cpus(topo, {topo.nodes[i].id}, cap);
            res.matrix.threads[i] = static_cast<int>(all.size());
            if (one.empty()) {
                complete = false;
                continue;
            }
            for (std::size_t j = 0; j < nn; ++j) {
                if (node_bufs[j] == nullptr) {
                    complete = false;
                    continue;
                }
                if (out_of_time()) {
                    complete = false;
                    break;
                }
                res.matrix.read_1t[i][j] =
                    bw_pass(node_bufs[j], n_floats, one, false, params.bw_reps_matrix, params.measure_max_seconds).gbs;
                if (!all.empty()) {
                    res.matrix.read[i][j] = bw_pass(node_bufs[j], n_floats, all, false, params.bw_reps_matrix,
                                                    params.measure_max_seconds).gbs;
                    res.matrix.nt_store[i][j] = bw_pass(node_bufs[j], n_floats, all, true, params.bw_reps_matrix,
                                                        params.measure_max_seconds).gbs;
                }
            }
        }
        if (!res.matrix.read.empty()) {
            res.bw_done = true;
        }
        res.bw_complete = res.bw_complete && complete;
    }

    // --- latency matrix ----------------------------------------------------
    if (params.run_latency && !out_of_time()) {
        bool complete = true;
        const std::size_t nn = topo.nodes.size();
        res.latency.ns.assign(nn, std::vector<double>(nn, 0.0));
        res.latency.thp.assign(nn, std::vector<int>(nn, -1));
        res.latency.region_bytes = params.latency_region_bytes;
        res.latency.stride_bytes = params.latency_stride_bytes;
        bool any_perm_ok = true;
        int any_thp = -1;
        bool any_advised = false;
        for (std::size_t j = 0; j < nn && !out_of_time(); ++j) {
            LatencyRegion region;
            std::vector<std::string> region_warnings;
            const bool bind = res.mbind == "ok" || res.mbind == "partial";
            // task 056: build (first-touch) the region on its node: measure_latency leaves the main thread
            // pinned to the previous node, so an unbound region would land there
            const std::vector<int> home = select_cpus(topo, {topo.nodes[j].id}, 1);
            const bool home_pinned = !home.empty() && platform::pin_current_thread(home.front());
            const bool built = build_latency_region(region, params.latency_region_bytes, params.latency_stride_bytes,
                                                    params.seed + 7919 * j, bind, topo.nodes[j].id, region_warnings);
            if (home_pinned) {
                platform::unpin_current_thread();
            }
            if (!built) {
                for (const std::string & w : region_warnings) {
                    warnings.push_back(w);
                }
                complete = false;
                continue;
            }
            for (const std::string & w : region_warnings) {
                warnings.push_back(w);
            }
            if (region.thp > any_thp) {
                any_thp = region.thp;
            }
            any_advised = any_advised || region.advised;
            res.latency.hops = region.lines;
            for (std::size_t i = 0; i < nn; ++i) {
                if (out_of_time()) {
                    complete = false;
                    break;
                }
                const std::vector<int> cpus = select_cpus(topo, {topo.nodes[i].id}, 1);
                if (cpus.empty()) {
                    complete = false;
                    continue;
                }
                bool cycle_ok = false;
                res.latency.ns[i][j] = measure_latency(region, cpus.front(), &cycle_ok);
                res.latency.thp[i][j] = region.thp;
                any_perm_ok = any_perm_ok && cycle_ok;
            }
            free_bytes(region.base);
            res.latency_done = true;
        }
        platform::unpin_current_thread(); // measure_latency pins the main thread
        res.latency.permutation_ok = any_perm_ok && res.latency_done;
        res.latency_complete = complete;
        res.thp_granted = any_thp;
        res.madvise_hugepage = any_advised;
        if (res.latency_done && !res.latency.permutation_ok) {
            warnings.push_back("latency: pointer permutation is not a single cycle (measurement invalid)");
        }
        if (any_thp == 0) {
            warnings.push_back("latency: MADV_HUGEPAGE did not produce THP-backed pages "
                               "(/sys/kernel/mm/transparent_hugepage/enabled?)");
        }
        if (!res.latency_done) {
            warnings.push_back("latency phase did not complete (no usable region)");
        }
    }
    if (params.run_latency && !res.latency_done) {
        warnings.push_back("latency phase skipped: time budget exhausted");
    }

    // --- barrier cost ------------------------------------------------------
    if (params.run_barrier && !out_of_time()) {
        bool complete = true;
        const long rounds = params.barrier_rounds;
        // per-node barrier: one node's cores, then its hardware threads
        for (const NumaNode & node : topo.nodes) {
            if (out_of_time()) {
                complete = false;
                break;
            }
            const int cores = std::max(1, node_core_count(topo, node.id));
            const int cap = std::max(1, std::min(node_thread_count(topo, node.id), max_threads));
            std::vector<int> counts = {std::min(cores, cap), std::min(2 * cores, cap)};
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
            for (const int t : counts) {
                if (t < 2) {
                    continue;
                }
                const std::vector<int> cpus = select_cpus(topo, {node.id}, t);
                if (cpus.size() < 2) {
                    continue;
                }
                BarrierPoint point = run_barrier(topo, cpus, false, rounds, params.measure_max_seconds);
                point.node = node.id;
                res.barrier.pernode.points.push_back(point);
                res.barrier_done = true;
            }
        }
        // flat and hierarchical across all nodes: physical cores, then all threads
        std::vector<int> all_nodes;
        for (const NumaNode & node : topo.nodes) {
            all_nodes.push_back(node.id);
        }
        const int primary = std::max(1, std::min(topo.cores, max_threads));
        const int logical = std::max(1, std::min(static_cast<int>(topo.cpus.size()), max_threads));
        std::vector<int> counts = {primary, logical};
        std::sort(counts.begin(), counts.end());
        counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
        for (const int t : counts) {
            if (out_of_time()) {
                complete = false;
                break;
            }
            if (t < 2) {
                continue;
            }
            const std::vector<int> cpus = select_cpus(topo, all_nodes, t);
            if (cpus.size() < 2) {
                continue;
            }
            BarrierPoint flat = run_barrier(topo, cpus, false, rounds, params.measure_max_seconds);
            flat.node = -1;
            res.barrier.flat.points.push_back(flat);
            BarrierPoint hier = run_barrier(topo, cpus, true, rounds, params.measure_max_seconds);
            hier.node = -1;
            res.barrier.hier.points.push_back(hier);
            res.barrier_done = true;
        }
        res.barrier_complete = complete;
        if (!res.barrier_done) {
            warnings.push_back("barrier phase skipped: fewer than 2 usable CPUs per group");
        }
    }
    if (params.run_barrier && !res.barrier_done) {
        warnings.push_back("barrier phase skipped: time budget exhausted");
    }

    for (float * buf : node_bufs) {
        free_bytes(buf);
    }
    return res;
}

}  // namespace snbtune
