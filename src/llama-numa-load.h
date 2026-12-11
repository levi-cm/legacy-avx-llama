#pragma once

#include "ggml-cpu.h"
#include "llama-impl.h"
#include "llama-memory.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__linux__)
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

// CPU_NUMA_KV reports the size of one replica. Charge x1 KV buffers in full as well.
inline uint64_t numa_kv_bytes_per_node(const llama_memory_i * memory) {
    uint64_t bytes = 0;
    if (memory) {
        for (const auto & entry : memory->memory_breakdown()) {
            bytes += entry.second;
        }
    }
    return bytes;
}

// Single-copy weights and KV/state use interleaved first-touch for ordinary CPU and x1 repack buffers.
// The existing replica/shard buffers override this task policy with their explicit mbind ranges.
// Restore the caller's policy even on a failed load. Fake nodes never request OS binding.
class numa_load_interleave {
public:
    explicit numa_load_interleave(int n) {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
        if (n > 1 && !ggml_backend_cpu_numa_is_fake()) {
            // executor node k is sysfs node ggml_backend_cpu_numa_node_id(k) (not k under numactl/taskset/cgroups)
            unsigned long mask = 0;
            for (int k = 0; k < n; ++k) {
                const int id = ggml_backend_cpu_numa_node_id(k);
                if (id >= 0 && id < (int) (8 * sizeof(mask))) {
                    mask |= 1UL << id;
                }
            }
            if (syscall(SYS_get_mempolicy, &old_mode, &old_mask, bits, nullptr, 0UL) != 0 ||
                syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, &mask, bits) != 0) {
                throw std::runtime_error("NUMA plan: cannot establish interleaved single-copy allocation: " +
                        std::string(std::strerror(errno)));
            }
            active = true;
        }
#else
        GGML_UNUSED(n);
#endif
    }
    ~numa_load_interleave() {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
        if (active && syscall(SYS_set_mempolicy, old_mode, old_mask ? &old_mask : nullptr,
                              bits) != 0) {
            LLAMA_LOG_WARN("%s: restoring memory policy failed: %s\n", __func__, std::strerror(errno));
        }
#endif
    }
    numa_load_interleave(const numa_load_interleave &) = delete;
    numa_load_interleave & operator=(const numa_load_interleave &) = delete;
private:
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
    // Linux's maxnode argument is one more than the number of bits read.
    static constexpr unsigned long bits = sizeof(unsigned long) * 8 + 1;
    unsigned long old_mask = 0;
    int old_mode = MPOL_DEFAULT;
    bool active = false;
#endif
};
