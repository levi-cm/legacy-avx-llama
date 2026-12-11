// Tuning decisions for the profile's `tuning` section (task 033).
//
// Turns the TG / barrier / prefetch measurements into the settings the engine can apply, and says
// why (the `why` lines also end up in the engine's log through the profile). Pure decision logic:
// it only reads measurement results.
#pragma once

#include "bench.h"
#include "snb_tune.h"
#include "tgbench.h"

#include <string>
#include <vector>

namespace snbtune {

struct BarrierChoice {
    int    threads  = 0;
    double flat_ns  = 0.0;
    double hier_ns  = 0.0;
};

struct TuningDecision {
    int           threads_per_node = 0;   // 0 = not measured
    int           ht_tg            = -1;  // 1 on, 0 off, -1 unknown
    int           ht_pp            = -1;
    int           pp_threads_per_node = 0; // the measured 4-column winner per node (0 = unknown)
    std::string   numa_mode;              // "" for a single node
    std::string   barrier;                // "" when no barrier point was measured
    int           prefetch_bytes   = -1;  // -1 not swept, 0 off, > 0 bytes ahead
    BarrierChoice barrier_at;             // the comparison the choice was made from
    std::vector<std::string> why;
};

// `threads` = the thread count the engine will run with (threads_per_node x nodes); the closest
// measured point is used. False when the profile has no barrier points at all.
bool barrier_choice(const BenchResults & bench, int threads, BarrierChoice & out);

TuningDecision decide_tuning(const Topology & topo, const BenchResults & bench, const TgResults & tg);

}  // namespace snbtune
