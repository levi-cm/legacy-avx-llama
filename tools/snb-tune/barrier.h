// Sense-reversing spin barriers for the microbenchmark (and reusable by the
// engine's threadpool task in Wave B). 128 B padded control words: adjacent
// line prefetch pulls 128 B pairs on SNB (docs/research/target-hardware.md).
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace snbtune {

// One contended atomic word per 128 B line.
struct alignas(128) PaddedInt {
    std::atomic<int> v{0};
    char pad[128 - sizeof(std::atomic<int>)];
};

// Per-thread scratch word, also padded so a thread's local sense never shares
// a line with another thread's (that would add false sharing to the barrier).
struct alignas(128) PaddedPlainInt {
    int v = 0;
    char pad[128 - sizeof(int)];
};

class FlatBarrier {
public:
    explicit FlatBarrier(int nthreads);

    // Blocks until all nthreads participants called wait() for this round.
    void wait(int tid);

private:
    int nthreads_;
    PaddedInt count_;
    PaddedInt sense_;
    std::unique_ptr<PaddedPlainInt[]> local_sense_;
};

// Two-level barrier: per-node (or per-socket) groups, one root counter across
// the group leaders. node_of_tid[tid] must be in [0, n_nodes).
class HierBarrier {
public:
    HierBarrier(std::vector<int> node_of_tid, int n_nodes, int n_per_node);

    void wait(int tid);

private:
    struct NodeCtl {
        PaddedInt count;
        PaddedInt sense;
    };

    int n_nodes_;
    int n_per_node_;
    std::unique_ptr<NodeCtl[]> node_;
    PaddedInt root_count_;
    PaddedInt root_sense_;
    std::unique_ptr<PaddedPlainInt[]> leader_sense_;
    std::unique_ptr<PaddedPlainInt[]> local_sense_;
    std::vector<int> node_of_tid_;
};

}  // namespace snbtune
