// NUMA weight replicas for the CPU backend (task 015, design B in docs/research/numa-exec-design.md).
//
// Opt-in only: active after ggml_numa_init(GGML_NUMA_STRATEGY_REPLICATE) (llama: `--numa replicate`).
// When active, an extra CPU buffer type "CPU_NUMA_REPL" is registered after the other extra buffer
// types (so repacked weights keep their repacked layout, x1). A buffer of this type holds one byte-identical copy (replica) of its tensors per
// NUMA node; tensor->data points into replica 0. Every write (set/memset/cpy/clear) goes to all
// replicas. Compute threads read src0 of MUL_MAT / MUL_MAT_ID / GET_ROWS from the replica of their
// node (ggml_cpu_src_data in ggml-cpu-impl.h), every other read sees replica 0. Since the replicas
// are byte-identical and only the read address changes, results are bit-identical to the default
// path; the graph, the threadpool and the barrier count are unchanged.
//
// Node of a compute thread = ith % n_replicas, the same mapping set_numa_thread_affinity() uses to
// pin threads for GGML_NUMA_STRATEGY_DISTRIBUTE / REPLICATE on Linux.
//
// Modes:
//   real (Linux, default): one replica per node in /sys/devices/system/node, each an anonymous
//        mapping with MADV_HUGEPAGE and mbind(MPOL_BIND, node k); threads are pinned per node.
//   fake (GGML_NUMA_FAKE_NODES=N, any OS): N replicas from the normal aligned allocator, no mbind,
//        no pinning; used to test the replica routing on single-node / Windows dev hosts.
//
// Placement policy (what llama's weight placement probe sees): MUL_MAT and GET_ROWS weights are
// replicated, MUL_MAT_ID weights (routed experts) only with GGML_NUMA_REPL_EXPERTS=1 (DSV4.1 at the
// D26 profile does not fit x4 with experts, PLAN 2.1); weights above GGML_NUMA_REPL_MAX_MIB (default
// 4096, keeps the ~200 GB DSV4.1 Engram table x1) are never replicated. Everything else stays in the
// plain CPU buffer. Task 010's per-tensor plan replaces this policy when it lands.

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "traits.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <unistd.h>
#endif

#define GGML_NUMA_REPL_MAX_NODES 8

// declared in ggml-cpu-impl.h (C linkage); 0 = replication off
int ggml_cpu_numa_repl_n = 0;

static bool g_repl_fake    = false; // GGML_NUMA_FAKE_NODES: no mbind, no pinning
static bool g_repl_mbind   = false; // real Linux mode: bind replica k to node k
static bool g_repl_experts = false; // GGML_NUMA_REPL_EXPERTS=1: replicate MUL_MAT_ID weights too
static size_t g_repl_max_bytes = (size_t) 4096 << 20; // GGML_NUMA_REPL_MAX_MIB: larger weights stay x1

struct numa_repl_buffer_context {
    size_t size;                              // bytes per replica
    int    n;                                 // number of replicas
    void * base[GGML_NUMA_REPL_MAX_NODES];    // replica k base
    size_t map_size[GGML_NUMA_REPL_MAX_NODES]; // != 0: replica is an mmap of this size, else aligned_malloc
};

static ggml_backend_buffer_type_t numa_repl_buft(void);

static inline char * numa_repl_ptr(const numa_repl_buffer_context * ctx, const ggml_tensor * t, int k) {
    return (char *) ctx->base[k] + ((const char *) t->data - (const char *) ctx->base[0]);
}

// --- allocation --------------------------------------------------------------------------------

#if defined(__linux__)
#    ifndef MPOL_BIND
#        define MPOL_BIND 2
#    endif
static void * numa_repl_alloc_bound(size_t size, int node, size_t * map_size) {
    const size_t huge = 2u * 1024 * 1024;
    const size_t sz   = (size + huge - 1) / huge * huge;
    void * p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        GGML_LOG_ERROR("%s: mmap(%zu) failed: %s\n", __func__, sz, strerror(errno));
        return nullptr;
    }
#    ifdef MADV_HUGEPAGE
    madvise(p, sz, MADV_HUGEPAGE);
#    endif
#    if defined(SYS_mbind)
    unsigned long mask[2] = { 0, 0 };
    mask[node / (8 * sizeof(unsigned long))] |= 1UL << (node % (8 * sizeof(unsigned long)));
    // maxnode is the number of bits the kernel reads (+1 like libnuma)
    const long rc = syscall(SYS_mbind, p, sz, MPOL_BIND, mask, (unsigned long) (8 * sizeof(mask) + 1), 0UL);
    if (rc != 0) {
        GGML_LOG_WARN("%s: mbind(node %d) failed: %s - replica falls back to first-touch placement\n",
            __func__, node, strerror(errno));
    }
#    else
    GGML_LOG_WARN("%s: SYS_mbind not available - replica %d uses first-touch placement\n", __func__, node);
#    endif
    *map_size = sz;
    return p;
}
#endif

static void * numa_repl_alloc_one(size_t size, int node, size_t * map_size) {
    *map_size = 0;
#if defined(__linux__)
    if (g_repl_mbind) {
        return numa_repl_alloc_bound(size, node, map_size);
    }
#endif
    GGML_UNUSED(node);
    return ggml_aligned_malloc(size);
}

static void numa_repl_free_one(void * p, size_t size, size_t map_size) {
    if (p == nullptr) {
        return;
    }
#if defined(__linux__)
    if (map_size != 0) {
        munmap(p, map_size);
        return;
    }
#endif
    GGML_UNUSED(map_size);
    ggml_aligned_free(p, size);
}

// --- buffer interface ----------------------------------------------------------------------------

static void numa_repl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (numa_repl_buffer_context *) buffer->context;
    for (int k = 0; k < ctx->n; ++k) {
        numa_repl_free_one(ctx->base[k], ctx->size, ctx->map_size[k]);
    }
    delete ctx;
}

static void * numa_repl_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((numa_repl_buffer_context *) buffer->context)->base[0];
}

static void numa_repl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * ctx = (numa_repl_buffer_context *) buffer->context;
    for (int k = 0; k < ctx->n; ++k) {
        memset(numa_repl_ptr(ctx, tensor, k) + offset, value, size);
    }
}

static void numa_repl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (numa_repl_buffer_context *) buffer->context;
    for (int k = 0; k < ctx->n; ++k) {
        memcpy(numa_repl_ptr(ctx, tensor, k) + offset, data, size);
    }
}

static void numa_repl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool numa_repl_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (src->buffer == nullptr || !ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    numa_repl_buffer_set_tensor(buffer, dst, src->data, 0, ggml_nbytes(src));
    return true;
}

static void numa_repl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (numa_repl_buffer_context *) buffer->context;
    for (int k = 0; k < ctx->n; ++k) {
        memset(ctx->base[k], value, ctx->size);
    }
}

static const ggml_backend_buffer_i numa_repl_buffer_iface = {
    /* .free_buffer     = */ numa_repl_buffer_free_buffer,
    /* .get_base        = */ numa_repl_buffer_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ numa_repl_buffer_memset_tensor,
    /* .set_tensor      = */ numa_repl_buffer_set_tensor,
    /* .get_tensor      = */ numa_repl_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ numa_repl_buffer_cpy_tensor,
    /* .clear           = */ numa_repl_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

// --- buffer type -----------------------------------------------------------------------------------

static const char * numa_repl_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "CPU_NUMA_REPL";
}

static ggml_backend_buffer_t numa_repl_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const int n = std::max(1, ggml_cpu_numa_repl_n);
    auto * ctx = new numa_repl_buffer_context();
    ctx->size = size;
    ctx->n    = n;
    for (int k = 0; k < n; ++k) {
        ctx->base[k] = numa_repl_alloc_one(size, k, &ctx->map_size[k]);
        if (ctx->base[k] == nullptr) {
            GGML_LOG_ERROR("%s: failed to allocate replica %d of %zu bytes\n", __func__, k, size);
            for (int j = 0; j < k; ++j) {
                numa_repl_free_one(ctx->base[j], size, ctx->map_size[j]);
            }
            delete ctx;
            return nullptr;
        }
    }
    GGML_LOG_INFO("%s: %d replica(s) x %.2f MiB (%s)\n", __func__, n, size / 1024.0 / 1024.0,
        g_repl_mbind ? "mbind per node" : (g_repl_fake ? "fake nodes, no mbind" : "no mbind"));
    return ggml_backend_buffer_init(buft, numa_repl_buffer_iface, ctx, size);
}

static size_t numa_repl_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return TENSOR_ALIGNMENT;
}

namespace ggml::cpu::numa_repl {

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
    // Two callers: llama's weight placement probe (src buffer is a context-less dummy, see
    // weight_buft_supported in llama-model-loader.cpp) -> apply the placement policy; and the
    // scheduler for real ops on a real replica buffer -> the data has the plain CPU layout, so
    // ggml_backend_cpu_device_supports_op falls through to its normal checks.
    bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) override {
        GGML_UNUSED(dev);
        for (int i = 0; i < 4; ++i) {
            const ggml_tensor * s = op->src[i];
            if (s == nullptr || s->buffer == nullptr || s->buffer->buft != numa_repl_buft()) {
                continue;
            }
            if (s->buffer->context != nullptr) {
                return true;
            }
            if (i != 0 || ggml_nbytes(s) > g_repl_max_bytes) {
                return false;
            }
            switch (op->op) {
                case GGML_OP_MUL_MAT:
                case GGML_OP_GET_ROWS:
                    return true;
                case GGML_OP_MUL_MAT_ID:
                    return g_repl_experts;
                default:
                    return false;
            }
        }
        return true;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        GGML_UNUSED(op);
        return nullptr;
    }
};

} // namespace ggml::cpu::numa_repl

static ggml_backend_buffer_type_t numa_repl_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ numa_repl_buft_get_name,
            /* .alloc_buffer     = */ numa_repl_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ numa_repl_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr, // not host: the loader must write through set_tensor (all replicas)
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::numa_repl::extra_buffer_type(),
    };
    return &buft;
}

// --- C entry points ---------------------------------------------------------------------------------

static int numa_repl_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return (v && *v) ? atoi(v) : def;
}

void ggml_cpu_numa_repl_init(int n_real_nodes) {
    if (ggml_cpu_numa_repl_n != 0) {
        return;
    }
    const int n_fake = numa_repl_env_int("GGML_NUMA_FAKE_NODES", 0);
    g_repl_experts   = numa_repl_env_int("GGML_NUMA_REPL_EXPERTS", 0) != 0;
    g_repl_max_bytes = (size_t) std::max(0, numa_repl_env_int("GGML_NUMA_REPL_MAX_MIB", 4096)) << 20;

    int n;
    if (n_fake > 0) {
        n            = std::min(n_fake, GGML_NUMA_REPL_MAX_NODES);
        g_repl_fake  = true;
        g_repl_mbind = false;
    } else {
        n            = std::min(std::max(n_real_nodes, 1), GGML_NUMA_REPL_MAX_NODES);
        g_repl_fake  = false;
#if defined(__linux__)
        g_repl_mbind = n_real_nodes >= 1;
#else
        g_repl_mbind = false;
        GGML_LOG_WARN("%s: no NUMA support on this OS - one replica, no binding (set GGML_NUMA_FAKE_NODES=N to test)\n", __func__);
#endif
    }
    ggml_cpu_numa_repl_n = n;

    // after the other extra buffer types: a weight that repack (task 008, MXFP4 R4 on SNB) or another
    // layout-changing buffer takes stays x1 in that layout; replicas only hold plain-layout weights
    auto & extra = ggml_backend_cpu_get_extra_buffer_types();
    if (std::find(extra.begin(), extra.end(), numa_repl_buft()) == extra.end()) {
        extra.push_back(numa_repl_buft());
    }

    GGML_LOG_INFO("%s: NUMA weight replication on: %d replica(s), %s, experts %s, max %zu MiB per tensor\n", __func__, n,
        g_repl_fake ? "fake nodes (no mbind, no pinning)" : (g_repl_mbind ? "mbind + per-node pinning" : "no binding"),
        g_repl_experts ? "replicated" : "x1 (plain CPU buffer)", g_repl_max_bytes >> 20);
}

bool ggml_cpu_numa_repl_is_fake(void) {
    return g_repl_fake;
}

const void * ggml_cpu_numa_repl_data(const struct ggml_tensor * t, int ith) {
    const ggml_backend_buffer * b = t->buffer;
    if (b == nullptr || b->buft != numa_repl_buft() || b->context == nullptr) {
        return t->data;
    }
    const auto * ctx = (const numa_repl_buffer_context *) b->context;
    return numa_repl_ptr(ctx, t, ith % ctx->n);
}

// --- public API (ggml-cpu.h) -------------------------------------------------------------------------

ggml_backend_buffer_type_t ggml_backend_cpu_numa_repl_buffer_type(void) {
    return ggml_cpu_numa_repl_n > 0 ? numa_repl_buft() : nullptr;
}

int ggml_backend_cpu_numa_repl_n_replicas(void) {
    return ggml_cpu_numa_repl_n;
}

void * ggml_backend_cpu_numa_repl_replica_data(const struct ggml_tensor * tensor, int node) {
    const ggml_backend_buffer * b = tensor->buffer;
    if (b == nullptr || b->buft != numa_repl_buft() || b->context == nullptr) {
        return nullptr;
    }
    const auto * ctx = (const numa_repl_buffer_context *) b->context;
    if (node < 0 || node >= ctx->n) {
        return nullptr;
    }
    return numa_repl_ptr(ctx, tensor, node);
}
