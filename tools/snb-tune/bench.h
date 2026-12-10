// Bandwidth / latency / barrier microbenchmarks for snb-tune.
#pragma once

#include "snb_tune.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace snbtune {

struct BenchParams {
    std::size_t buffer_bytes = 256ull << 20;          // per node, > 4x node L3 in --quick
    std::size_t latency_region_bytes = 32ull << 20;   // multiple 2 MB pages
    std::size_t latency_stride_bytes = 64;            // one pointer per cache line
    long barrier_rounds = 2000;
    long bw_reps_local = 4;                           // passes over the node buffer
    long bw_reps_matrix = 2;
    int max_threads = 0;                              // <=0: all logical CPUs
    double max_seconds = 240.0;                       // whole run
    double measure_max_seconds = 3.0;                 // per measurement
    std::uint64_t seed = 0x5EED1234ull;
    bool run_bw = true;
    bool run_latency = true;
    bool run_barrier = true;
};

struct BwPoint {
    int threads = 0;
    double read_gbs = 0.0;
    double nt_store_gbs = 0.0;
    double read_seconds = 0.0;
    double store_seconds = 0.0;
    std::uint64_t read_bytes = 0;
    std::uint64_t store_bytes = 0;
};

struct NodeBw {
    int node = 0;
    std::vector<BwPoint> points;
};

struct BwMatrix {
    std::vector<std::vector<double>> read;      // [src node][dst node], all cores of src
    std::vector<std::vector<double>> read_1t;   // same, one core of src
    std::vector<std::vector<double>> nt_store;  // all cores of src, non-temporal stores
    std::vector<int> threads;                   // all-cores thread count per source node
};

struct LatencyMatrix {
    std::vector<std::vector<double>> ns;        // [src node][dst node]
    std::vector<std::vector<int>> thp;          // 1 granted, 0 not granted, -1 unknown
    bool permutation_ok = false;
    std::size_t region_bytes = 0;
    std::size_t stride_bytes = 0;
    long hops = 0;
};

struct BarrierPoint {
    int node = -1;
    int threads = 0;
    int nodes = 1;
    int threads_per_core = 1;
    double ns_per_round = 0.0;
    long rounds = 0;
};

struct BarrierGroup {
    std::vector<BarrierPoint> points;
};

struct BarrierResults {
    BarrierGroup flat;
    BarrierGroup hier;
    BarrierGroup pernode;
};

struct SelfTest {
    bool read_reduce = false;
    bool barrier_rounds = false;
};

struct BenchResults {
    std::vector<NodeBw> local;
    BwMatrix matrix;
    LatencyMatrix latency;
    BarrierResults barrier;
    bool bw_done = false;
    bool latency_done = false;
    bool barrier_done = false;
    bool bw_complete = true;
    bool latency_complete = true;
    bool barrier_complete = true;
    std::string mbind = "unavailable";  // ok | partial | failed | unavailable
    bool madvise_hugepage = false;
    int thp_granted = -1;               // -1 unknown, 0 no, 1 yes (any latency region)
};

// Checks the AVX read-reduce against the scalar reference and the 2-thread
// flat/hierarchical barrier bookkeeping. Cheap, always run.
SelfTest run_selftest(const Topology & topo, const BenchParams & params, std::vector<std::string> & warnings);

BenchResults run_benchmarks(const Topology & topo, const BenchParams & params, std::vector<std::string> & warnings);

}  // namespace snbtune
