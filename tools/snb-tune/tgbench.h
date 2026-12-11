// TG (token generation) micro-benchmark for snb-tune (task 033).
//
// Measures the choice the engine actually has to make on the target: how many threads per NUMA
// node, hyperthreading for TG and for PP, the flat/hierarchical barrier and the MXFP4 GEMV
// prefetch distance. It streams synthetic weights in the *repacked R4 layout of the engine's
// MXFP4 TG kernel* (task 008, docs/research/kernel-mxfp4-tg.md) so the DRAM traffic (4.25 bpw,
// 68 B per 32 weights x 4 rows) and the instruction mix per weight are the real ones. Read
// costs dominate TG, so a faithful stream is what the thread/HT decision needs; the kernel here
// is a model of the #8 kernel, not a second copy of it.
//
// Sandy Bridge only: AVX1 256-bit float, SSSE3/SSE4 128-bit integer. No AVX2, no FMA.
#pragma once

#include "snb_tune.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace snbtune {

// One per-node TG measurement point.
struct TgPoint {
    int    node        = 0;
    int    threads     = 0;     // threads used
    int    cores       = 0;     // physical cores touched (threads / threads_per_core)
    bool   ht          = false; // the thread set used both siblings of some core
    int    columns     = 1;     // activation columns: 1 = TG, 4 = PP proxy
    long   reps        = 0;
    double weights_per_s = 0.0;
    double gbs         = 0.0;
    double seconds     = 0.0;
    std::uint64_t weights = 0;  // weights streamed by all threads (4.25 bpw => bytes * 32/17)
    std::uint64_t bytes   = 0;
};

// All nodes at once, at the chosen thread count: the number the profile's decision rests on.
struct TgAllNodesPoint {
    int    threads        = 0;
    bool   ht             = false;
    int    columns        = 1;
    int    threads_per_node = 0;
    double weights_per_s  = 0.0;
    double gbs            = 0.0;
    double seconds        = 0.0;
    std::uint64_t weights = 0;
    std::uint64_t bytes   = 0;
};

struct TgPrefetchPoint {
    int    bytes          = 0;
    double weights_per_s  = 0.0;
    double gbs            = 0.0;
};

struct TgResults {
    bool   done            = false;
    bool   complete        = true;
    bool   kernel_ok       = false;   // model kernel matches its scalar reference
    std::uint64_t weights_bytes = 0;  // synthetic weights per node
    int    nb_blocks       = 0;       // K/32 of the synthetic rows
    std::vector<int> thread_counts;   // per-node sweep set, clipped to the node and --max-threads
    std::vector<int> columns;         // {1, 4}
    std::vector<TgPoint> points;
    TgAllNodesPoint all_nodes;
    bool   all_nodes_done  = false;
    std::vector<TgPrefetchPoint> prefetch;
    bool   prefetch_done   = false;
    // decisions taken from the measurements above
    int    chosen_threads_per_node = 0;   // 0 = not measured
    bool   chosen_ht               = false;
    int    chosen_ht_pp            = -1;  // 1 on, 0 off, -1 undecided (no 4-column point)
    int    chosen_pp_threads_per_node = 0; // the 4-column winner per node (0 = undecided)
    int    best_prefetch_bytes     = -1;  // -1 = not swept
};

struct TgParams {
    std::size_t weights_bytes = 64ull << 20;  // per node, > 2x the node L3 in --quick
    long   reps               = 1;            // minimum passes per point
    double min_seconds         = 0.5;         // keep measuring until a point took at least this long
    double measure_max_seconds = 3.0;         // per point
    int    max_threads         = 0;           // <=0: all logical CPUs
    std::vector<int> columns   = {1, 4};
    std::vector<int> prefetch_sweep = {0, 512, 1024, 2048, 4096};
    double budget_seconds      = 0.0;         // whole TG phase, 0 = no limit
    std::uint64_t seed         = 0x5EED1234ull;
};

// Kernel self-test: the R4 GEMV model against a scalar reference (never a plausible wrong number).
bool tg_kernel_selftest(std::vector<std::string> & warnings);

// Runs the sweep and fills in the decisions (chosen_threads_per_node / chosen_ht / chosen_ht_pp /
// best_prefetch_bytes).
TgResults run_tg_benchmarks(const Topology & topo, const TgParams & params,
                            std::vector<std::string> & warnings);

}  // namespace snbtune
