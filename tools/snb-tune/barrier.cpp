#include "barrier.h"

#include "platform.h"

#include <utility>

namespace snbtune {

FlatBarrier::FlatBarrier(int nthreads)
    : nthreads_(nthreads > 0 ? nthreads : 1),
      local_sense_(new PaddedPlainInt[static_cast<std::size_t>(nthreads > 0 ? nthreads : 1)]) {
}

void FlatBarrier::wait(int tid) {
    int & ls = local_sense_[static_cast<std::size_t>(tid)].v;
    ls ^= 1;
    // acq_rel: everything before the barrier is visible to the last arriver,
    // and the release store of `sense` publishes the round to everyone else.
    if (count_.v.fetch_add(1, std::memory_order_acq_rel) == nthreads_ - 1) {
        count_.v.store(0, std::memory_order_relaxed);
        sense_.v.store(ls, std::memory_order_release);
    } else {
        while (sense_.v.load(std::memory_order_acquire) != ls) {
            platform::relax_cpu();
        }
    }
}

HierBarrier::HierBarrier(std::vector<int> node_of_tid, int n_nodes, int n_per_node)
    : n_nodes_(n_nodes > 0 ? n_nodes : 1),
      n_per_node_(n_per_node > 0 ? n_per_node : 1),
      node_(new NodeCtl[static_cast<std::size_t>(n_nodes > 0 ? n_nodes : 1)]),
      leader_sense_(new PaddedPlainInt[static_cast<std::size_t>(n_nodes > 0 ? n_nodes : 1)]),
      local_sense_(new PaddedPlainInt[static_cast<std::size_t>(node_of_tid.size() > 0 ? node_of_tid.size() : 1)]),
      node_of_tid_(std::move(node_of_tid)) {
}

void HierBarrier::wait(int tid) {
    const int n = node_of_tid_[static_cast<std::size_t>(tid)];
    NodeCtl & nc = node_[static_cast<std::size_t>(n)];
    int & ls = local_sense_[static_cast<std::size_t>(tid)].v;
    ls ^= 1;
    if (nc.count.v.fetch_add(1, std::memory_order_acq_rel) == n_per_node_ - 1) {
        // Last thread of this node: run the root barrier with the other leaders.
        nc.count.v.store(0, std::memory_order_relaxed);
        int & rs = leader_sense_[static_cast<std::size_t>(n)].v;
        rs ^= 1;
        if (root_count_.v.fetch_add(1, std::memory_order_acq_rel) == n_nodes_ - 1) {
            root_count_.v.store(0, std::memory_order_relaxed);
            root_sense_.v.store(rs, std::memory_order_release);
        } else {
            while (root_sense_.v.load(std::memory_order_acquire) != rs) {
                platform::relax_cpu();
            }
        }
        // Release this node's group.
        nc.sense.v.store(ls, std::memory_order_release);
    } else {
        while (nc.sense.v.load(std::memory_order_acquire) != ls) {
            platform::relax_cpu();
        }
    }
}

}  // namespace snbtune
