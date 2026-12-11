// Tuning decisions for the profile's `tuning` section (task 033): see tuning.h.
#include "tuning.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>

namespace snbtune {
namespace {

std::string fmt(const char * f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return std::string(buf);
}

// Best (lowest) ns_per_round in a barrier group at exactly `threads` participants.
double group_ns_at(const BarrierGroup & g, int threads) {
    double best = 0.0;
    for (const BarrierPoint & p : g.points) {
        if (p.threads != threads || p.ns_per_round <= 0.0) {
            continue;
        }
        if (best == 0.0 || p.ns_per_round < best) {
            best = p.ns_per_round;
        }
    }
    return best;
}

// Thread counts that both barrier groups measured.
std::vector<int> barrier_threads(const BenchResults & bench) {
    std::vector<int> t;
    for (const BarrierPoint & p : bench.barrier.flat.points) {
        if (p.threads >= 2) {
            t.push_back(p.threads);
        }
    }
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

}  // namespace

bool barrier_choice(const BenchResults & bench, int threads, BarrierChoice & out) {
    const std::vector<int> counts = barrier_threads(bench);
    if (counts.empty()) {
        return false;
    }
    // closest measured thread count, preferring the one not above the engine's
    int best = counts.front();
    int best_dist = std::abs(best - threads);
    for (const int t : counts) {
        const int d = std::abs(t - threads);
        if (d < best_dist || (d == best_dist && t <= threads && best > threads)) {
            best = t;
            best_dist = d;
        }
    }
    out.threads = best;
    out.flat_ns = group_ns_at(bench.barrier.flat, best);
    out.hier_ns = group_ns_at(bench.barrier.hier, best);
    return out.flat_ns > 0.0 || out.hier_ns > 0.0;
}

TuningDecision decide_tuning(const Topology & topo, const BenchResults & bench, const TgResults & tg) {
    TuningDecision d;
    const int n_nodes = (int) topo.nodes.size();
    const int cores_per_node = n_nodes > 0 ? std::max(1, topo.cores / n_nodes) : 0;

    // --- threads per node / hyperthreading --------------------------------------------------
    d.threads_per_node = tg.chosen_threads_per_node;
    d.ht_tg            = tg.chosen_threads_per_node > 0 ? (tg.chosen_ht ? 1 : 0) : -1;
    d.ht_pp            = tg.chosen_ht_pp;
    d.pp_threads_per_node = tg.chosen_pp_threads_per_node;
    if (d.threads_per_node > 0) {
        d.why.push_back(fmt("TG: %d thread(s)/node, %s (measured over %zu point(s), %.0f MB of synthetic "
                            "MXFP4 R4 weights per node)",
                            d.threads_per_node, d.ht_tg > 0 ? "hyperthreading on" : "one thread per core",
                            tg.points.size(), (double) (tg.weights_bytes >> 20)));
    } else {
        d.why.push_back("TG: no thread measurement, the engine keeps its default");
    }
    if (d.ht_pp >= 0) {
        d.why.push_back(fmt("PP: %d thread(s)/node for prompt processing, hyperthreading %s "
                            "(4-column GEMV proxy)",
                            d.pp_threads_per_node, d.ht_pp > 0 ? "on" : "off"));
    }

    // --- NUMA mode --------------------------------------------------------------------------
    if (n_nodes <= 1) {
        d.why.push_back("single NUMA node: nothing NUMA-specific to apply");
    } else {
        double local = 0.0;
        int    local_n = 0;
        for (const NodeBw & nb : bench.local) {
            double best = 0.0;
            for (const BwPoint & p : nb.points) {
                best = std::max(best, p.read_gbs);
            }
            if (best > 0.0) {
                local += best;
                ++local_n;
            }
        }
        if (local_n > 0) {
            local /= local_n;
        }
        double remote = 0.0;
        int    remote_n = 0;
        const auto & m = bench.matrix.read;
        for (std::size_t i = 0; i < m.size(); ++i) {
            for (std::size_t j = 0; j < m[i].size(); ++j) {
                if (i == j || m[i][j] <= 0.0) {
                    continue;
                }
                remote += m[i][j];
                ++remote_n;
            }
        }
        if (remote_n > 0) {
            remote /= remote_n;
        }
        // Remote reads below half of the local bandwidth: replicate the dense weights per node
        // (design B, `--numa replicate`); otherwise distribution is enough.
        const double ratio = local > 0.0 ? remote / local : 0.0;
        d.numa_mode = (ratio > 0.0 && ratio < 0.5) ? "replicate" : "distribute";
        if (ratio > 0.0) {
            d.why.push_back(fmt("NUMA: %s, remote/local read bandwidth %.2f (%.1f vs %.1f GB/s)",
                                d.numa_mode.c_str(), ratio, remote, local));
        } else {
            d.why.push_back(fmt("NUMA: %s (no bandwidth matrix measured)", d.numa_mode.c_str()));
        }
    }

    // --- barrier ----------------------------------------------------------------------------
    const int threads = d.threads_per_node > 0 ? d.threads_per_node * n_nodes : 0;
    BarrierChoice bc;
    if (threads > 0 && barrier_choice(bench, threads, bc)) {
        d.barrier_at = bc;
        const bool hier_wins = bc.hier_ns > 0.0 && (bc.flat_ns <= 0.0 || bc.hier_ns < bc.flat_ns * 0.98);
        d.barrier = hier_wins ? "hier" : "flat";
        if (n_nodes <= 1) {
            d.barrier.clear();  // one node: the default flat barrier is already what we measured
            d.why.push_back(fmt("barrier: single node, flat %.2f us / hier %.2f us -> keep the default",
                                bc.flat_ns / 1000.0, bc.hier_ns / 1000.0));
        } else {
            d.why.push_back(fmt("barrier: %s at %d threads (flat %.2f us, hier %.2f us)",
                                d.barrier.c_str(), bc.threads, bc.flat_ns / 1000.0, bc.hier_ns / 1000.0));
        }
    } else {
        d.why.push_back("barrier: not measured, the engine default stays");
    }

    // --- prefetch ---------------------------------------------------------------------------
    d.prefetch_bytes = tg.best_prefetch_bytes;
    if (d.prefetch_bytes >= 0 && !tg.prefetch.empty()) {
        d.why.push_back(fmt("MXFP4 GEMV prefetch: %d B ahead (swept over %zu distance(s))",
                            d.prefetch_bytes, tg.prefetch.size()));
    } else {
        d.why.push_back("MXFP4 GEMV prefetch: not swept, the kernel default stays");
    }

    (void) cores_per_node;
    return d;
}

}  // namespace snbtune
