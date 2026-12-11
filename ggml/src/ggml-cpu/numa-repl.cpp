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
// Placement compatibility (what llama's weight placement probe sees): MUL_MAT and GET_ROWS can
// replicate, MUL_MAT_ID (routed experts) only with GGML_NUMA_REPL_EXPERTS=1. An explicit
// GGML_NUMA_REPL_MAX_MIB caps the size of replicas. Task 067's load-time planner decides which
// compatible placements to use (Engram row-sharded, embeddings and output x1; task 076) and checks
// the RAM budget.
//
// Task 032 (M2): with REPLICATE, routed experts (MUL_MAT_ID weights) are row-sharded by node instead of
// staying x1 in the plain buffer: buffer type CPU_NUMA_SHARD (registered first, so it is offered before
// CPU_REPACK), node k holds rows R_k of every expert, node-major, mbind-ed per node part; the MUL_MAT_ID
// kernels split rows with ggml_cpu_mmid_work_init so node k's threads compute exactly R_k (see the
// "routed experts row-sharded by node" section below and ggml-cpu-impl.h). GGML_NUMA_SHARD_EXPERTS=0
// restores the task-015 behaviour (experts x1 plain); GGML_NUMA_REPL_EXPERTS=1 replicates them instead.
//
// Task 040: repacked layouts and NUMA placement compose (docs/research/numa-repack-design.md). A weight's *layout* is
// the repack traits the layout buffer types (CPU_REPACK, CPU_SNB_Q8_0, ...) would install for it
// (extra_buffer_type::layout_traits, first match = ggml_cpu_layout_traits); its *placement* is one of the buffer types
// here. CPU_NUMA_REPL_PACKED (registered before the layout buffer types) holds per-node replicas of the repacked bytes
// for traits with numa_repl_ok(); CPU_NUMA_SHARD holds node row ranges of the repacked experts for traits with
// numa_shard_ok(). Both repack in set_tensor with the traits' repack() and run the traits' kernels, which read the
// node-local copy through ggml_cpu_src_data / ggml_cpu_mmid_expert_data. Plain CPU_NUMA_REPL stays after the layout
// buffer types for standard-layout weights. GGML_NUMA_REPACK=0: the placement buffer types ignore layouts (standard
// layout everywhere, placement wins over repack). GGML_NUMA_TRACE=1: one log line per placed weight (buffer type,
// layout) and, at exit, how often each extra buffer type / layout ran each op.
//
// Task 055: KV caches and single-copy tables (docs/research/kv-placement.md).
//   CPU_NUMA_KV   - the KV caches (and DSV4 compressor state) that llama allocates while REPLICATE is on: the
//                   same per-node replicas as CPU_NUMA_REPL, but written by the graph. SET_ROWS writes every
//                   replica; any other op writing into a replica buffer is mirrored after it ran. Reads go
//                   through ggml_cpu_src_data (node replica), so any FA/indexer work split reads locally.
//                   GGML_NUMA_REPL_KV=0: KV stays in the plain CPU buffer (task-032 behaviour).
//   CPU_NUMA_ROWS - single-copy GET_ROWS tables (the DSV4.1 Engram table) row-sharded: standard layout, node k's
//                   contiguous row range mbind-ed to node k, GET_ROWS fetches each row on a thread of the node that
//                   holds it. Which tables: llama's load planner (task 076: the Engram/PLE table); with an explicit
//                   GGML_NUMA_REPL_MAX_MIB cap, every GET_ROWS table above the cap. GGML_NUMA_ROWS=0: x1 plain buffer.

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "traits.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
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
static size_t g_repl_max_bytes = SIZE_MAX; // GGML_NUMA_REPL_MAX_MIB: explicit cap override

// task 032: routed experts row-sharded by node (CPU_NUMA_SHARD); declared in ggml-cpu-impl.h, 0 = off
int ggml_cpu_numa_shard_n = 0;

// task 040: GGML_NUMA_REPACK=0 -> the placement buffer types hold the standard layout only
static bool g_numa_repack = true;
// GGML_NUMA_TRACE=1 (declared in traits.h)
int ggml_cpu_kernel_trace_on = 0;

struct numa_repl_buffer_context {
    size_t size;                              // bytes per replica
    int    n;                                 // number of replicas
    void * base[GGML_NUMA_REPL_MAX_NODES];    // replica k base
    size_t map_size[GGML_NUMA_REPL_MAX_NODES]; // != 0: replica is an mmap of this size, else aligned_malloc
};

static ggml_backend_buffer_type_t numa_repl_buft(void);
static ggml_backend_buffer_type_t numa_kv_buft(void);
static ggml_backend_buffer_type_t numa_repl_packed_buft(void);
static ggml_backend_buffer_type_t numa_shard_buft(void);

// task 055: CPU_NUMA_KV (KV replicas, written by the graph) and CPU_NUMA_ROWS (row-sharded tables), set at init
static ggml_backend_buffer_type_t g_buft_kv   = nullptr;
static ggml_backend_buffer_type_t g_buft_rows_packed = nullptr;
static ggml_backend_buffer_type_t g_buft_rows = nullptr;

// replica buffer types: one byte-identical copy per node (CPU_NUMA_REPL, CPU_NUMA_REPL_PACKED, CPU_NUMA_KV)
static bool numa_repl_is_buft(ggml_backend_buffer_type_t buft) {
    return buft == numa_repl_buft() || buft == numa_repl_packed_buft() || (g_buft_kv != nullptr && buft == g_buft_kv);
}

bool ggml_cpu_is_numa_buft(ggml_backend_buffer_type_t buft) {
    if (ggml_cpu_numa_repl_n == 0 || buft == nullptr) {
        return false; // NUMA placement off: never touch the buffer type objects
    }
    return numa_repl_is_buft(buft) || buft == numa_shard_buft() || buft == g_buft_rows || buft == g_buft_rows_packed;
}

ggml::cpu::tensor_traits * ggml_cpu_layout_traits(const struct ggml_tensor * t) {
    for (ggml_backend_buffer_type_t buft : ggml_backend_cpu_get_extra_buffer_types()) {
        if (buft == nullptr || buft->context == nullptr || ggml_cpu_is_numa_buft(buft)) {
            continue;
        }
        ggml::cpu::tensor_traits * tr = ((ggml::cpu::extra_buffer_type *) buft->context)->layout_traits(t);
        if (tr != nullptr) {
            return tr;
        }
    }
    return nullptr;
}

// the repacked layout a CPU_NUMA_REPL_PACKED tensor is stored in (nullptr: standard layout)
static ggml::cpu::tensor_traits * numa_repl_layout(const ggml_tensor * t) {
    if (!g_numa_repack) {
        return nullptr;
    }
    ggml::cpu::tensor_traits * tr = ggml_cpu_layout_traits(t);
    return (tr != nullptr && tr->numa_repl_ok()) ? tr : nullptr;
}

// the repacked layout a CPU_NUMA_SHARD tensor is stored in (nullptr: standard layout)
static ggml::cpu::tensor_traits * numa_shard_layout(const ggml_tensor * t) {
    if (!g_numa_repack) {
        return nullptr;
    }
    ggml::cpu::tensor_traits * tr = ggml_cpu_layout_traits(t);
    return (tr != nullptr && tr->numa_shard_ok()) ? tr : nullptr;
}

static const char * numa_layout_name(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->extra ? ((const ggml::cpu::tensor_traits *) base->extra)->layout_name() : "standard";
}

static void numa_trace_tensor(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
    if (ggml_cpu_kernel_trace_on) {
        GGML_LOG_INFO("numa-trace: %-20s %-40s %-8s layout=%s\n", ggml_backend_buft_name(buft), t->name,
            ggml_type_name(t->type), numa_layout_name(t));
    }
}

static inline bool numa_is_repl_buft(ggml_backend_buffer_type_t b) {
    return b != nullptr && numa_repl_is_buft(b);
}

// the buffer a tensor's bytes live in (a view that was not initialised by an allocator has only view_src's)
static inline const ggml_backend_buffer * numa_buf_of(const ggml_tensor * t) {
    return t->buffer != nullptr ? t->buffer : (t->view_src != nullptr ? t->view_src->buffer : nullptr);
}

static inline char * numa_repl_ptr(const numa_repl_buffer_context * ctx, const ggml_tensor * t, int k) {
    return (char *) ctx->base[k] + ((const char *) t->data - (const char *) ctx->base[0]);
}

// --- allocation --------------------------------------------------------------------------------

#if defined(__linux__)
#    ifndef MPOL_BIND
#        define MPOL_BIND 2
#    endif

// --- placement self-check (task 056) ---------------------------------------------------------------
// Every region numa_mbind_range binds (or fails to bind) is recorded with the node it is meant for;
// ggml_cpu_numa_placement_check (called after a graph, see ggml_numa_selfcheck in ggml-cpu.c) samples
// up to 8 pages of each new region with move_pages(2) in query mode and reports where they really are.
// That catches every silent fallback (mbind refused, cgroup mems, first touch on the loader's node).
struct numa_bound_region {
    char * p;
    size_t len;     // bytes that hold data (the mbind range may be longer: 2 MiB rounding)
    int    node;    // sysfs node it is meant for
    char   kind;    // 'r' replica, 's' expert part
    bool   bound;   // mbind succeeded
    bool   checked;
};
static std::mutex                     g_bound_mtx;
static std::vector<numa_bound_region> g_bound;
static std::atomic<bool>              g_bound_new{false}; // set under g_bound_mtx, read as a cheap hint
static int                            g_mbind_failed = 0;

static void numa_bound_add(void * p, size_t len, int node, char kind, bool bound) {
    std::lock_guard<std::mutex> lock(g_bound_mtx);
    g_bound.push_back({ (char *) p, len, node, kind, bound, false });
    g_bound_new = true;
    g_mbind_failed += bound ? 0 : 1;
}

static void numa_bound_remove(void * p, size_t len) {
    std::lock_guard<std::mutex> lock(g_bound_mtx);
    const char * lo = (const char *) p;
    g_bound.erase(std::remove_if(g_bound.begin(), g_bound.end(),
                                 [&](const numa_bound_region & r) { return r.p >= lo && r.p < lo + len; }),
                  g_bound.end());
}

// bytes node `sys_node` can still give without swapping: MemFree + file pages (clean page cache, e.g. the GGUF
// mmap, is reclaimed for a bound allocation); -1 = unknown
static double numa_node_avail_bytes(int sys_node) {
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", sys_node);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return -1.0;
    }
    char   line[256];
    double kb = 0;
    bool   any = false;
    while (fgets(line, sizeof(line), f)) {
        int    id = 0;
        char   key[64];
        double v = 0;
        if (sscanf(line, "Node %d %63[^:]: %lf", &id, key, &v) == 3 &&
            (strcmp(key, "MemFree") == 0 || strcmp(key, "Active(file)") == 0 || strcmp(key, "Inactive(file)") == 0)) {
            kb += v;
            any = true;
        }
    }
    fclose(f);
    return any ? kb * 1024.0 : -1.0;
}

// bind [p, p + sz) (page-aligned start) to engine node `node` (sysfs node ggml_cpu_numa_node_id(node));
// `used` bytes from p hold data (self-check range). false + warning (first few) if the kernel refuses.
static bool numa_mbind_range(void * p, size_t sz, int node, size_t used, char kind) {
    const int sys_node = ggml_cpu_numa_node_id(node);
    {
        // task 056: MPOL_BIND never spills to another node: when the node runs out, the kernel OOM-kills the
        // process (no error from mbind, no message from us). Warn once per node before that can happen.
        // The sum bound to the node is compared with what the node had at its first binding (regions are bound
        // before the loader writes them, so the current free memory would not count the earlier ones).
        static bool   warned[128] = {};
        static double avail0[128] = {};
        static double sum[128]    = {};
        if (sys_node >= 0 && sys_node < 128) {
            if (avail0[sys_node] == 0) {
                const double a = numa_node_avail_bytes(sys_node);
                avail0[sys_node] = a > 0 ? a : -1.0;
            }
            sum[sys_node] += (double) used;
            if (avail0[sys_node] > 0 && sum[sys_node] > avail0[sys_node] && !warned[sys_node]) {
                warned[sys_node] = true;
                fprintf(stderr, "NUMA-CHECK WARN memory: %.2f GiB bound to node %d, which had %.2f GiB free + page "
                        "cache: MPOL_BIND does not spill to other nodes - the kernel OOM-kills the process when the "
                        "node is full (fewer replicas: GGML_NUMA_REPL_MAX_MIB, or free memory on that node)\n",
                        sum[sys_node] / 1073741824.0, sys_node, avail0[sys_node] / 1073741824.0);
            }
        }
    }
#    if defined(SYS_mbind)
    unsigned long mask[2] = { 0, 0 };
    GGML_ASSERT(sys_node >= 0 && sys_node < (int) (8 * sizeof(mask)));
    mask[sys_node / (8 * sizeof(unsigned long))] |= 1UL << (sys_node % (8 * sizeof(unsigned long)));
    // maxnode is the number of bits the kernel reads (+1 like libnuma)
    const long rc = syscall(SYS_mbind, p, sz, MPOL_BIND, mask, (unsigned long) (8 * sizeof(mask) + 1), 0UL);
    const int err = errno;
    numa_bound_add(p, used, sys_node, kind, rc == 0);
    if (rc != 0) {
        static int n_warned = 0;
        if (n_warned++ < 4) {
            GGML_LOG_WARN("%s: mbind(node %d, %zu bytes) failed: %s%s\n",
                __func__, sys_node, sz, strerror(err), n_warned == 4 ? " (further failures: see NUMA-CHECK placement)" : "");
        }
        return false;
    }
    return true;
#    else
    GGML_UNUSED(sz);
    numa_bound_add(p, used, sys_node, kind, false);
    GGML_LOG_WARN("%s: SYS_mbind not available for node %d\n", __func__, sys_node);
    return false;
#    endif
}

// anonymous mapping rounded up to 2 MiB with MADV_HUGEPAGE; node >= 0: bound to that node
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
    if (node >= 0 && !numa_mbind_range(p, sz, node, size, 'r') && ggml_cpu_numa_repl_n > 1) {
        // The load planner's per-node budget only holds with the requested binding.
        numa_bound_remove(p, sz);
        munmap(p, sz);
        return nullptr;
    }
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
        numa_bound_remove(p, map_size);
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

static enum ggml_status numa_repl_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS; // views read the base tensor's layout (view_src->extra)
    }
    // task 040: CPU_NUMA_REPL_PACKED stores the weight in its repacked layout (same rule as the probe and get_alloc_size)
    tensor->extra = buffer->buft == numa_repl_packed_buft() ? (void *) numa_repl_layout(tensor) : nullptr;
    numa_trace_tensor(buffer->buft, tensor);
    return GGML_STATUS_SUCCESS;
}

static void numa_repl_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (numa_repl_buffer_context *) buffer->context;
    if (tensor->extra != nullptr) {
        // repacked layout (task 040): like the layout's own buffer type, whole tensors only. Repack once into replica 0
        // (tensor->data), then copy the repacked bytes to the other replicas: byte-identical copies of what the layout's
        // buffer type would hold, each written (first-touched) on its own node.
        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));
        auto * tr = (ggml::cpu::tensor_traits *) tensor->extra;
        const int rc = tr->repack(tensor, data, size);
        GGML_ASSERT(rc == 0);
        const size_t sz = std::max(ggml_nbytes(tensor), tr->repacked_size(tensor));
        for (int k = 1; k < ctx->n; ++k) {
            memcpy(numa_repl_ptr(ctx, tensor, k), tensor->data, sz);
        }
        return;
    }
    for (int k = 0; k < ctx->n; ++k) {
        memcpy(numa_repl_ptr(ctx, tensor, k) + offset, data, size);
    }
}

static void numa_repl_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    // repacked tensors read back in the repacked layout (the raw memory, like a CPU_REPACK tensor)
    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool numa_repl_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    // a replica buffer is not "host", but its replica 0 is ordinary memory (e.g. KV stream copies, seq_cp)
    if (src->buffer == nullptr || (!ggml_backend_buffer_is_host(src->buffer) && !numa_is_repl_buft(src->buffer->buft))) {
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
    /* .init_tensor     = */ numa_repl_buffer_init_tensor,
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
    if (buft == numa_repl_packed_buft()) {
        return "CPU_NUMA_REPL_PACKED";
    }
    return g_buft_kv != nullptr && buft == g_buft_kv ? "CPU_NUMA_KV" : "CPU_NUMA_REPL";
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
    GGML_LOG_INFO("%s: %s %d replica(s) x %.2f MiB (%s)\n", __func__, numa_repl_buft_get_name(buft), n, size / 1024.0 / 1024.0,
        g_repl_mbind ? "mbind per node" : (g_repl_fake ? "fake nodes, no mbind" : "no mbind"));
#if defined(__linux__)
    if (const char * trace = std::getenv("GGML_NUMA_MAPS"); trace && strcmp(trace, "1") == 0) {
        for (int k = 0; k < n; ++k) {
            if (ctx->map_size[k] == 0) {
                continue;
            }
            auto * start = static_cast<char *>(ctx->base[k]);
            // Report the reserved VMA extent as well as the logical weight ranges (emitted by
            // llama-model). A resident THP may include some of the unused tail of the replica.
            if (buft == g_buft_kv) {
                fprintf(stderr, "NUMA-MAP-REGION %p %p kv %d\n", start, start + ctx->map_size[k], ggml_cpu_numa_node_id(k));
            } else {
                fprintf(stderr, "NUMA-MAP-RESERVATION %p %p\n", start, start + ctx->map_size[k]);
            }
        }
    }
#endif
    return ggml_backend_buffer_init(buft, numa_repl_buffer_iface, ctx, size);
}

static size_t numa_repl_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return TENSOR_ALIGNMENT;
}

static size_t numa_repl_packed_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    const ggml::cpu::tensor_traits * tr = numa_repl_layout(tensor);
    return tr ? std::max(ggml_nbytes(tensor), tr->repacked_size(tensor)) : ggml_nbytes(tensor);
}

// placement policy of the replica buffer types for src[i] of op (llama's weight probe)
static bool numa_repl_policy(const ggml_tensor * op, int i, const ggml_tensor * s) {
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

namespace ggml::cpu::numa_repl {

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
  public:
    explicit extra_buffer_type(bool packed) : packed(packed) {}

    // Two callers: llama's weight placement probe (src buffer is a context-less dummy, see weight_buft_supported in
    // llama-model-loader.cpp) -> apply the placement policy (+ for PACKED: the weight's layout must be NUMA-aware and
    // run this op, else the layout's own buffer type or plain CPU_NUMA_REPL gets it); and the scheduler for real ops on
    // a real replica buffer -> standard layout: ggml_backend_cpu_device_supports_op falls through to its normal checks;
    // repacked layout: the layout's traits decide.
    bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) override {
        GGML_UNUSED(dev);
        ggml_backend_buffer_type_t mine = packed ? numa_repl_packed_buft() : numa_repl_buft();
        for (int i = 0; i < 4; ++i) {
            const ggml_tensor * s = op->src[i];
            if (s == nullptr || s->buffer == nullptr || s->buffer->buft != mine) {
                continue;
            }
            if (s->buffer->context != nullptr) {
                const ggml_tensor * base = s->view_src ? s->view_src : s;
                const auto * tr = (const ggml::cpu::tensor_traits *) base->extra;
                return tr == nullptr || tr->layout_supports_op(op);
            }
            if (!numa_repl_policy(op, i, s)) {
                return false;
            }
            if (!packed || !g_numa_repack) {
                return true; // standard layout (GGML_NUMA_REPACK=0: PACKED, offered first, takes it unrepacked)
            }
            const ggml::cpu::tensor_traits * tr = ggml_cpu_layout_traits(s);
            return tr != nullptr && tr->numa_repl_ok() && tr->layout_supports_op(op);
        }
        return true;
    }

    // repacked replicas run their layout's kernels (which read the node's copy via ggml_cpu_src_data)
    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        const ggml_tensor * s = op->src[0];
        if (!packed || s == nullptr || s->buffer == nullptr || s->buffer->buft != numa_repl_packed_buft()) {
            return nullptr;
        }
        const ggml_tensor * base = s->view_src ? s->view_src : s;
        return (ggml::cpu::tensor_traits *) base->extra;
    }

  private:
    const bool packed;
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
        /* .context = */ new ggml::cpu::numa_repl::extra_buffer_type(false),
    };
    return &buft;
}

// task 040: replicas in the weight's repacked layout; offered before the layout buffer types
static ggml_backend_buffer_type_t numa_repl_packed_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ numa_repl_buft_get_name,
            /* .alloc_buffer     = */ numa_repl_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ numa_repl_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ numa_repl_packed_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr, // not host: every write goes through set_tensor (repack + all replicas)
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::numa_repl::extra_buffer_type(true),
    };
    return &buft;
}

// --- KV cache replicas (task 055) ---------------------------------------------------------------------
//
// Same buffer implementation as CPU_NUMA_REPL (one byte-identical replica per node, tensor->data in replica
// 0, host writes go to all replicas), a separate buffer type so that (a) llama's weight placement never sees it
// (it is not in the extra buffer list the loader probes; the CPU device accepts it in supports_buft and its
// plain layout gets the normal op checks) and (b) logs / memory breakdowns show the KV bytes separately.
// Graph writes: see ggml_cpu_numa_repl_ptrs / ggml_cpu_numa_repl_after_node.

static bool g_repl_kv = false; // GGML_NUMA_REPL_KV (default on with REPLICATE)


static ggml_backend_buffer_type_t numa_kv_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ numa_repl_buft_get_name,
            /* .alloc_buffer     = */ numa_repl_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ numa_repl_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr, // not host: every host write must reach all replicas
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ nullptr, // not an extra buffer type (see ggml_backend_cpu_device_supports_buft)
    };
    return &buft;
}

bool ggml_cpu_numa_is_replicated(const struct ggml_tensor * t) {
    const ggml_backend_buffer * b = numa_buf_of(t);
    return b != nullptr && numa_is_repl_buft(b->buft) && b->context != nullptr;
}

int ggml_cpu_numa_repl_ptrs(const struct ggml_tensor * t, char ** ptrs) {
    if (!ggml_cpu_numa_is_replicated(t)) {
        return 0;
    }
    const auto * ctx = (const numa_repl_buffer_context *) numa_buf_of(t)->context;
    for (int k = 0; k < ctx->n; ++k) {
        ptrs[k] = numa_repl_ptr(ctx, t, k);
    }
    return ctx->n;
}

static bool g_kv_debug = false; // GGML_NUMA_KV_DEBUG=1: log the ops that read / write replica buffers

// Copy dst's bytes (a possibly strided view) from replica 0 to the other replicas; rows split over threads.
static void numa_repl_mirror(const ggml_compute_params * params, const ggml_tensor * dst) {
    char * p[GGML_NUMA_SHARD_MAX_NODES];
    const int n = ggml_cpu_numa_repl_ptrs(dst, p);
    if (n < 2) {
        return;
    }
    const size_t  ts  = ggml_type_size(dst->type);
    const int64_t bs  = ggml_blck_size(dst->type);
    const int64_t nr  = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t ir0 = nr * params->ith / params->nth;
    const int64_t ir1 = nr * (params->ith + 1) / params->nth;
    const bool    row_contig = dst->nb[0] == ts;
    const size_t  row_bytes  = ggml_row_size(dst->type, dst->ne[0]);
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir / (dst->ne[1] * dst->ne[2]);
        const int64_t i2 = (ir / dst->ne[1]) % dst->ne[2];
        const int64_t i1 = ir % dst->ne[1];
        const size_t  off = i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
        for (int k = 1; k < n; ++k) {
            if (row_contig) {
                memcpy(p[k] + off, p[0] + off, row_bytes);
            } else {
                GGML_ASSERT(bs == 1);
                for (int64_t i0 = 0; i0 < dst->ne[0]; ++i0) {
                    memcpy(p[k] + off + i0 * dst->nb[0], p[0] + off + i0 * dst->nb[0], ts);
                }
            }
        }
    }
}

void ggml_cpu_numa_repl_after_node(const struct ggml_compute_params * params, const struct ggml_tensor * node) {
    if (g_kv_debug && params->ith == 0) {
        static bool seen_r[GGML_OP_COUNT];
        static bool seen_w[GGML_OP_COUNT];
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * s = node->src[i];
            if (s && s->buffer && s->buffer->buft == g_buft_kv && !seen_r[node->op]) {
                seen_r[node->op] = true;
                GGML_LOG_INFO("numa-kv: %s reads KV replica tensor %s (src%d, e.g. node %s)\n", ggml_op_desc(node), s->name, i, node->name);
            }
        }
        const ggml_backend_buffer * nb = numa_buf_of(node);
        if (nb && nb->buft == g_buft_kv && !seen_w[node->op]) {
            seen_w[node->op] = true;
            GGML_LOG_INFO("numa-kv: %s writes KV replica tensor %s (%s)\n", ggml_op_desc(node), node->name,
                node->op == GGML_OP_SET_ROWS ? "write-through" : "mirrored");
        }
    }
    if (!ggml_cpu_numa_is_replicated(node)) {
        return;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_SET_ROWS: // writes every replica itself
            return;
        default:
            break;
    }
    // the op wrote replica 0 (all threads): wait for it, then copy; the caller's barrier ends the copy
    ggml_barrier(params->threadpool);
    numa_repl_mirror(params, node);
}

// --- single-copy tables row-sharded by node (task 055) ------------------------------------------------
//
// CPU_NUMA_ROWS holds lookup tables and float output heads. CPU_NUMA_ROWS_PACKED holds R4 heads.
// In either buffer, node k's rows [r0_k, r1_k) (ggml_cpu_numa_rows_part: page-aligned byte boundaries) are one
// contiguous byte range, mbind-ed to node k in init_tensor before the loader touches the pages. GET_ROWS
// fetches each row on a thread of the node that holds it (ggml_cpu_rows_work, ggml-cpu-impl.h).

int ggml_cpu_numa_rows_n = 0;
ggml_cpu_numa_rows_trace_t ggml_cpu_numa_rows_trace = nullptr;

static ggml_backend_buffer_type_t numa_rows_buft(void);
static ggml_backend_buffer_type_t numa_rows_packed_buft(void);

bool ggml_cpu_numa_is_rows(const struct ggml_tensor * t) {
    return t->buffer != nullptr && t->buffer->context != nullptr &&
        (t->buffer->buft == g_buft_rows || t->buffer->buft == g_buft_rows_packed);
}

static ggml::cpu::tensor_traits * numa_rows_packed_layout(const ggml_tensor * t) {
    if (!g_numa_repack || (t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q6_K)) {
        return nullptr;
    }
    auto * tr = ggml_cpu_layout_traits(t);
    return tr != nullptr && tr->numa_rows_ok() ? tr : nullptr;
}

static size_t numa_rows_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const auto * traits = buft == g_buft_rows_packed ? numa_rows_packed_layout(tensor) : nullptr;
    const size_t size = traits ? traits->repacked_size(tensor) : ggml_nbytes(tensor);
    return GGML_PAD(size, GGML_NUMA_SHARD_PART_ALIGN);
}

struct numa_rows_buffer_context {
    void * base;     // page-aligned start (get_base)
    void * raw;      // what was allocated
    size_t raw_size;
    size_t size;
    size_t map_size; // != 0: anonymous mmap of this size, else aligned_malloc
};

// byte range [*o0, *o1) of node k's rows from t->data
static void numa_rows_part_bytes(const ggml_tensor * t, int n, int k, size_t * o0, size_t * o1) {
    int64_t r0, r1;
    ggml_cpu_numa_rows_part(t, n, k, &r0, &r1);
    *o0 = (size_t) r0 * t->nb[1];
    *o1 = (size_t) r1 * t->nb[1];
}

static void numa_rows_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (numa_rows_buffer_context *) buffer->context;
    numa_repl_free_one(ctx->raw, ctx->raw_size, ctx->map_size);
    delete ctx;
}

static void * numa_rows_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((numa_rows_buffer_context *) buffer->context)->base;
}

static enum ggml_status numa_rows_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    if (buffer->buft == g_buft_rows_packed) {
        tensor->extra = numa_rows_packed_layout(tensor);
        GGML_ASSERT(tensor->extra != nullptr);
    }
    numa_trace_tensor(buffer->buft, tensor);
#if defined(__linux__)
    const auto * ctx = (const numa_rows_buffer_context *) buffer->context;
    if (g_repl_mbind && ctx->map_size != 0) {
        const int n = ggml_cpu_numa_rows_n;
        for (int k = 0; k < n; ++k) {
            size_t o0, o1;
            numa_rows_part_bytes(tensor, n, k, &o0, &o1);
            if (k == n - 1) {
                o1 = numa_rows_buft_get_alloc_size(buffer->buft, tensor); // packed tail group and final page
            }
            // task 076: the load planner charged node k with these rows; like the replicas and expert shards (#53),
            // a failed binding on a real multi-node box is a load error, not silent first-touch placement
            if (o1 > o0 && !numa_mbind_range((char *) tensor->data + o0, o1 - o0, k, o1 - o0, 's') && n > 1) {
                return GGML_STATUS_ALLOC_FAILED;
            }
        }
    }
#else
    GGML_UNUSED(buffer);
#endif
    return GGML_STATUS_SUCCESS;
}

static void numa_rows_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memset((char *) tensor->data + offset, value, size);
}

static void numa_rows_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (tensor->extra != nullptr) {
        GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));
        const int rc = static_cast<ggml::cpu::tensor_traits *>(tensor->extra)->repack(tensor, data, size);
        GGML_ASSERT(rc == 0);
        return;
    }
    memcpy((char *) tensor->data + offset, data, size);
}

static void numa_rows_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, (const char *) tensor->data + offset, size);
}

static bool numa_rows_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    if (dst->extra != nullptr || src->buffer == nullptr || !ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}

static void numa_rows_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (numa_rows_buffer_context *) buffer->context;
    memset(ctx->base, value, ctx->size);
}

static const ggml_backend_buffer_i numa_rows_buffer_iface = {
    /* .free_buffer     = */ numa_rows_buffer_free_buffer,
    /* .get_base        = */ numa_rows_buffer_get_base,
    /* .init_tensor     = */ numa_rows_buffer_init_tensor,
    /* .memset_tensor   = */ numa_rows_buffer_memset_tensor,
    /* .set_tensor      = */ numa_rows_buffer_set_tensor,
    /* .get_tensor      = */ numa_rows_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ numa_rows_buffer_cpy_tensor,
    /* .clear           = */ numa_rows_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static const char * numa_rows_buft_get_name(ggml_backend_buffer_type_t buft) {
    return buft == g_buft_rows_packed ? "CPU_NUMA_ROWS_PACKED" : "CPU_NUMA_ROWS";
}

static ggml_backend_buffer_t numa_rows_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new numa_rows_buffer_context();
    ctx->size = size;
#if defined(__linux__)
    // real mode: unbound anonymous mapping, init_tensor binds each tensor's node ranges before first touch
    if (g_repl_mbind) {
        ctx->raw      = numa_repl_alloc_bound(size, -1, &ctx->map_size);
        ctx->raw_size = size;
        ctx->base     = ctx->raw;
        if (ctx->raw == nullptr && ggml_cpu_numa_rows_n > 1) {
            delete ctx; // no silent unbound fallback (task 076, same rule as CPU_NUMA_SHARD)
            return nullptr;
        }
    }
#endif
    if (ctx->raw == nullptr) {
        ctx->map_size = 0;
        ctx->raw_size = size + GGML_NUMA_SHARD_PART_ALIGN;
        ctx->raw      = ggml_aligned_malloc(ctx->raw_size);
        ctx->base     = ctx->raw ? (void *) GGML_PAD((uintptr_t) ctx->raw, GGML_NUMA_SHARD_PART_ALIGN) : nullptr;
    }
    if (ctx->base == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, size);
        delete ctx;
        return nullptr;
    }
    GGML_LOG_INFO("%s: %.2f MiB, rows sharded over %d node(s) (%s)\n", __func__, size / 1024.0 / 1024.0,
        ggml_cpu_numa_rows_n, ctx->map_size ? "mbind per node range" : (g_repl_fake ? "fake nodes, no mbind" : "no mbind"));
    return ggml_backend_buffer_init(buft, numa_rows_buffer_iface, ctx, size);
}

static size_t numa_rows_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_NUMA_SHARD_PART_ALIGN; // tensors start on a page, so every node range does
}

static bool numa_rows_buft_is_host(ggml_backend_buffer_type_t buft) {
    return buft != g_buft_rows_packed;
}

namespace ggml::cpu::numa_rows {

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
public:
    explicit extra_buffer_type(bool packed) : packed(packed) {}
private:
    bool packed;

    bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) override {
        GGML_UNUSED(dev);
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * s = op->src[i];
            if (s == nullptr || s->buffer == nullptr ||
                s->buffer->buft != (packed ? g_buft_rows_packed : g_buft_rows)) {
                continue;
            }
            const ggml_tensor * base = s->view_src ? s->view_src : s;
            if (s->buffer->buft == g_buft_rows_packed) {
                const auto * tr = s->buffer->context == nullptr ? numa_rows_packed_layout(s) :
                    static_cast<ggml::cpu::tensor_traits *>(base->extra);
                return i == 0 && op->op == GGML_OP_MUL_MAT && s == base && ggml_n_dims(s) == 2 &&
                       ggml_is_contiguous(s) && tr && tr->layout_supports_op(op);
            }
            if (s->buffer->context == nullptr) {
                const bool table = op->op == GGML_OP_GET_ROWS &&
                    (g_repl_max_bytes == SIZE_MAX || ggml_nbytes(s) > g_repl_max_bytes);
                const bool head = op->op == GGML_OP_MUL_MAT && s->view_src == nullptr &&
                    (s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_F32);
                return i == 0 && (table || head) && s->ne[2] == 1 && s->ne[3] == 1 && ggml_is_contiguous(s);
            }
        }
        return true;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        const auto * s = op->src[0];
        if (packed && op->op == GGML_OP_MUL_MAT && s && s->buffer && s->buffer->buft == g_buft_rows_packed) {
            return static_cast<ggml::cpu::tensor_traits *>(s->extra);
        }
        return nullptr;
    }
};

} // namespace ggml::cpu::numa_rows

static ggml_backend_buffer_type_t make_numa_rows_buft(bool packed) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ numa_rows_buft_get_name,
            /* .alloc_buffer     = */ numa_rows_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ numa_rows_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ numa_rows_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ numa_rows_buft_is_host,
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::numa_rows::extra_buffer_type(false),
    };
    // Distinct buffer types keep repacked data out of direct host reads and writes.
    static struct ggml_backend_buffer_type packed_buft = {
        buft.iface, buft.device, new ggml::cpu::numa_rows::extra_buffer_type(true),
    };
    return packed ? &packed_buft : &buft;
}

static ggml_backend_buffer_type_t numa_rows_buft(void) {
    return make_numa_rows_buft(false);
}

static ggml_backend_buffer_type_t numa_rows_packed_buft(void) {
    return make_numa_rows_buft(true);
}

// --- routed experts row-sharded by node (task 032) -------------------------------------------------
//
// CPU_NUMA_SHARD holds MUL_MAT_ID weights (routed experts). Layout of one tensor (see ggml-cpu-impl.h):
// part k (k < n) at t->data + ggml_cpu_numa_shard_part_offset(t, n, k) = rows R_k of expert 0, expert 1, ...
// (standard row bytes; for a repacked weight the repacked bytes, which keep rows [r0, r1) at [r0, r1) * nb01
// when r0, r1 are multiples of the repack's row interleave, see tensor_traits::numa_shard_ok). Parts are
// padded to pages and, in real mode, mbind-ed to their node in init_tensor (before the loader touches them).
// Reads go through set/get_tensor, which permute between the standard layout and the parts; compute reads
// the parts through ggml_cpu_mmid_expert_data. Only MUL_MAT_ID may read these tensors.

static bool g_shard_off = false; // GGML_NUMA_SHARD_EXPERTS=0

struct numa_shard_buffer_context {
    void * base;     // page-aligned start of the buffer (get_base)
    void * raw;      // what was allocated
    size_t raw_size;
    size_t size;
    size_t map_size; // != 0: anonymous mmap of this size, else aligned_malloc
};

bool ggml_cpu_numa_is_sharded(const struct ggml_tensor * t) {
    return t->buffer != nullptr && t->buffer->buft == numa_shard_buft() && t->buffer->context != nullptr;
}

static int numa_shard_node_of_row(int64_t nrows, int n, int64_t r, int64_t * r0, int64_t * r1) {
    for (int k = 0; k < n; ++k) {
        ggml_cpu_numa_shard_rows(nrows, n, k, r0, r1);
        if (r < *r1) {
            return k;
        }
    }
    GGML_ABORT("row %lld out of range", (long long) r);
}

// visit the standard-layout byte range [offset, offset + size) of t as runs that are contiguous in both layouts:
// f(sharded address, offset into the standard layout, length)
template <typename F>
static void numa_shard_map_range(const ggml_tensor * t, size_t offset, size_t size, F && f) {
    const int     n    = ggml_cpu_numa_shard_n;
    const size_t  nb1  = t->nb[1];
    const int64_t ne1  = t->ne[1];
    const size_t  eb   = nb1 * (size_t) ne1; // bytes of one expert (= nb[2], contiguous)
    const size_t  end  = offset + size;
    char *        data = (char *) t->data;
    size_t        o    = offset;
    while (o < end) {
        const int64_t a   = (int64_t) (o / eb);
        const size_t  ino = o - (size_t) a * eb;
        int64_t r0, r1;
        const int k = numa_shard_node_of_row(ne1, n, (int64_t) (ino / nb1), &r0, &r1);
        const size_t run_end = std::min(end, (size_t) a * eb + (size_t) r1 * nb1);
        char * dst = data + ggml_cpu_numa_shard_part_offset(t, n, k) + ((size_t) a * (size_t) (r1 - r0)) * nb1 +
                     (ino - (size_t) r0 * nb1);
        f(dst, o - offset, run_end - o);
        o = run_end;
    }
}

static void numa_shard_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (numa_shard_buffer_context *) buffer->context;
    numa_repl_free_one(ctx->raw, ctx->raw_size, ctx->map_size);
    delete ctx;
}

static void * numa_shard_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((numa_shard_buffer_context *) buffer->context)->base;
}

static enum ggml_status numa_shard_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    GGML_ASSERT(ggml_is_contiguous(tensor));
    // the weight's repacked layout if its kernels are node-aware (the probe only lets those layouts in, see supports_op);
    // numa_shard_ok() promises row r at r * nb01 of its expert, i.e. the same size as the standard layout
    ggml::cpu::tensor_traits * traits = numa_shard_layout(tensor);
    GGML_ASSERT(traits == nullptr || traits->repacked_size(tensor) == ggml_nbytes(tensor));
    tensor->extra = (void *) traits;
    numa_trace_tensor(buffer->buft, tensor);
#if defined(__linux__)
    const auto * ctx = (const numa_shard_buffer_context *) buffer->context;
    if (g_repl_mbind && ctx->map_size != 0) {
        const int n = ggml_cpu_numa_shard_n;
        for (int k = 0; k < n; ++k) {
            const size_t o0 = ggml_cpu_numa_shard_part_offset(tensor, n, k);
            const size_t o1 = ggml_cpu_numa_shard_part_offset(tensor, n, k + 1);
            if (o1 > o0 && !numa_mbind_range((char *) tensor->data + o0, o1 - o0, k, o1 - o0, 's') &&
                    ggml_cpu_numa_shard_n > 1) {
                return GGML_STATUS_ALLOC_FAILED;
            }
        }
    }
#else
    GGML_UNUSED(buffer);
#endif
    return GGML_STATUS_SUCCESS;
}

static void numa_shard_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    numa_shard_map_range(tensor, offset, size, [&](char * dst, size_t, size_t len) { memset(dst, value, len); });
}

static void numa_shard_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    if (tensor->extra == nullptr) {
        numa_shard_map_range(tensor, offset, size,
            [&](char * dst, size_t src_off, size_t len) { memcpy(dst, (const char *) data + src_off, len); });
        return;
    }
    // repacked layout: like CPU_REPACK, whole tensors only; repack one expert at a time into a scratch copy
    // (the layout of one expert is what the kernels see), then distribute its row ranges to the node parts
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(tensor));
    const size_t eb = tensor->nb[1] * (size_t) tensor->ne[1];
    std::vector<uint8_t> tmp(eb);
    ggml_tensor one = *tensor;
    one.ne[2] = one.ne[3] = 1;
    one.nb[3] = one.nb[2] = eb;
    one.data   = tmp.data();
    one.buffer = nullptr;
    const int64_t n_exp = ggml_cpu_numa_shard_n_experts(tensor);
    for (int64_t a = 0; a < n_exp; ++a) {
        const int rc = ((ggml::cpu::tensor_traits *) tensor->extra)->repack(&one, (const char *) data + a * eb, eb);
        GGML_ASSERT(rc == 0);
        numa_shard_map_range(tensor, (size_t) a * eb, eb,
            [&](char * dst, size_t src_off, size_t len) { memcpy(dst, tmp.data() + src_off, len); });
    }
}

static void numa_shard_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    // repacked tensors read back in the repacked layout (like the raw memory of a CPU_REPACK tensor)
    numa_shard_map_range(tensor, offset, size,
        [&](char * src, size_t dst_off, size_t len) { memcpy((char *) data + dst_off, src, len); });
}

static bool numa_shard_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (src->buffer == nullptr || !ggml_backend_buffer_is_host(src->buffer)) {
        return false;
    }
    numa_shard_buffer_set_tensor(buffer, dst, src->data, 0, ggml_nbytes(src));
    return true;
}

static void numa_shard_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (numa_shard_buffer_context *) buffer->context;
    memset(ctx->base, value, ctx->size);
}

static const ggml_backend_buffer_i numa_shard_buffer_iface = {
    /* .free_buffer     = */ numa_shard_buffer_free_buffer,
    /* .get_base        = */ numa_shard_buffer_get_base,
    /* .init_tensor     = */ numa_shard_buffer_init_tensor,
    /* .memset_tensor   = */ numa_shard_buffer_memset_tensor,
    /* .set_tensor      = */ numa_shard_buffer_set_tensor,
    /* .get_tensor      = */ numa_shard_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ numa_shard_buffer_cpy_tensor,
    /* .clear           = */ numa_shard_buffer_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static const char * numa_shard_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "CPU_NUMA_SHARD";
}

static ggml_backend_buffer_t numa_shard_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new numa_shard_buffer_context();
    ctx->size = size;
#if defined(__linux__)
    // real mode: unbound anonymous mapping (page-aligned), init_tensor binds each tensor's node parts before
    // first touch
    if (g_repl_mbind) {
        ctx->raw      = numa_repl_alloc_bound(size, -1, &ctx->map_size);
        ctx->raw_size = size;
        ctx->base     = ctx->raw;
        if (ctx->raw == nullptr && ggml_cpu_numa_shard_n > 1) {
            delete ctx;
            return nullptr;
        }
    }
#endif
    if (ctx->raw == nullptr) {
        // the tensors' node parts sit at GGML_NUMA_SHARD_PART_ALIGN offsets from a page-aligned base
        ctx->map_size = 0;
        ctx->raw_size = size + GGML_NUMA_SHARD_PART_ALIGN;
        ctx->raw      = ggml_aligned_malloc(ctx->raw_size);
        ctx->base     = ctx->raw ? (void *) GGML_PAD((uintptr_t) ctx->raw, GGML_NUMA_SHARD_PART_ALIGN) : nullptr;
    }
    if (ctx->base == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, size);
        delete ctx;
        return nullptr;
    }
    GGML_LOG_INFO("%s: %.2f MiB, experts row-sharded over %d node(s) (%s)\n", __func__, size / 1024.0 / 1024.0,
        ggml_cpu_numa_shard_n, ctx->map_size ? "mbind per node part" : (g_repl_fake ? "fake nodes, no mbind" : "no mbind"));
    return ggml_backend_buffer_init(buft, numa_shard_buffer_iface, ctx, size);
}

static size_t numa_shard_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_NUMA_SHARD_PART_ALIGN; // tensors start on a page, so every node part does
}

static size_t numa_shard_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (ggml_cpu_numa_shard_n <= 0) {
        return ggml_nbytes(tensor);
    }
    return std::max(ggml_nbytes(tensor), ggml_cpu_numa_shard_part_offset(tensor, ggml_cpu_numa_shard_n, ggml_cpu_numa_shard_n));
}

namespace ggml::cpu::numa_shard {

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
    // Placement probe (context-less dummy buffer, weight_buft_supported in llama-model-loader.cpp): take src0
    // of MUL_MAT_ID (routed experts) unless they are replicated (GGML_NUMA_REPL_EXPERTS=1) or their repacked
    // layout's kernel does not use the node-aware split (those stay x1 in CPU_REPACK). Real buffers: only
    // MUL_MAT_ID may read a sharded tensor (the layout is permuted); a repacked one runs its traits' kernel.
    bool supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) override {
        GGML_UNUSED(dev);
        for (int i = 0; i < 4; ++i) {
            const ggml_tensor * s = op->src[i];
            if (s == nullptr || s->buffer == nullptr || s->buffer->buft != numa_shard_buft()) {
                continue;
            }
            if (i != 0 || op->op != GGML_OP_MUL_MAT_ID || !ggml_is_contiguous(s)) {
                return false;
            }
            if (s->buffer->context == nullptr) {
                if (g_repl_experts || g_shard_off) {
                    return false;
                }
                if (!g_numa_repack) {
                    return true; // GGML_NUMA_REPACK=0: standard layout
                }
                // a layout whose kernels run this op but are not node-aware keeps the weight x1 in its own buffer
                // type; no layout -> standard-layout shards (task 032). A layout that does not run this op at all is
                // no layout for it (its own buffer type refuses the op too): standard-layout shards, which is what
                // init_tensor stores for a layout without numa_shard_ok (task 081: the Q8_0 R4 layout covers 3-D
                // tensors for DSV4.1's batched wo_a, but has no MUL_MAT_ID, so Q8_0 experts stay sharded)
                const ggml::cpu::tensor_traits * traits = ggml_cpu_layout_traits(s);
                if (traits == nullptr) {
                    return true;
                }
                if (!traits->layout_supports_op(op)) {
                    return !traits->numa_shard_ok();
                }
                return traits->numa_shard_ok();
            }
            if (s->extra != nullptr) {
                // repacked: the layout's conditions (e.g. CPU_REPACK's MUL_MAT_ID: F32 host src1)
                return ((const ggml::cpu::tensor_traits *) s->extra)->layout_supports_op(op);
            }
            return true;
        }
        return true;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_MUL_MAT_ID && op->src[0]->buffer && op->src[0]->buffer->buft == numa_shard_buft()) {
            return (ggml::cpu::tensor_traits *) op->src[0]->extra; // nullptr (plain): ggml-cpu's mul_mat_id
        }
        return nullptr;
    }
};

} // namespace ggml::cpu::numa_shard

static ggml_backend_buffer_type_t numa_shard_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface    = */ {
            /* .get_name         = */ numa_shard_buft_get_name,
            /* .alloc_buffer     = */ numa_shard_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ numa_shard_buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ numa_shard_buft_get_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr, // permuted layout: every write goes through set_tensor
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::numa_shard::extra_buffer_type(),
    };
    return &buft;
}

// --- GGML_NUMA_TRACE: which extra buffer type / layout ran which op (task 040 kernel-path proof) ----------------

struct numa_kernel_trace_entry {
    const char * buft;   // buffer type name (static string)
    const char * layout; // layout name (string literal; the traits object may be gone at exit)
    const char * op;     // ggml_op_desc
    uint64_t     n;
};
static std::mutex                           g_kt_mutex;
static std::vector<numa_kernel_trace_entry> g_kt;

void ggml_cpu_kernel_trace(ggml_backend_buffer_type_t buft, const ggml::cpu::tensor_traits * traits, const struct ggml_tensor * op) {
    const char * b = ggml_backend_buft_name(buft);
    const char * l = traits ? traits->layout_name() : "standard";
    const char * o = ggml_op_desc(op);
    std::lock_guard<std::mutex> lock(g_kt_mutex);
    for (auto & e : g_kt) {
        if (e.buft == b && e.layout == l && strcmp(e.op, o) == 0) {
            e.n++;
            return;
        }
    }
    g_kt.push_back({ b, l, o, 1 });
}

void ggml_cpu_numa_rows_trace_matmul(const ggml_compute_params * params, const ggml_tensor * op) {
    if (ggml_cpu_kernel_trace_on && params->ith == 0) {
        ggml_cpu_kernel_trace(op->src[0]->buffer->buft, nullptr, op);
    }
}

static void numa_kernel_trace_print(void) {
    std::lock_guard<std::mutex> lock(g_kt_mutex);
    fprintf(stderr, "numa-trace: extra-buffer kernels run (graph nodes, thread 0):\n");
    for (const auto & e : g_kt) {
        fprintf(stderr, "numa-trace:   %-20s %-14s %-12s %llu\n", e.buft, e.layout, e.op, (unsigned long long) e.n);
    }
    if (g_kt.empty()) {
        fprintf(stderr, "numa-trace:   (none)\n");
    }
}

// --- placement self-check (task 056) ---------------------------------------------------------------

void ggml_cpu_numa_placement_check(void) {
#if defined(__linux__) && defined(SYS_move_pages)
    static bool first = true;
    if (first && g_repl_mbind && ggml_cpu_numa_repl_n > 1) {
        first = false;
        std::lock_guard<std::mutex> lock(g_bound_mtx);
        if (g_bound.empty()) {
            // --numa replicate on a real multi-node box, yet the first graph ran without any weight in a NUMA buffer
            fprintf(stderr, "NUMA-CHECK WARN placement: --numa replicate is on (%d nodes) but no weight was placed in "
                    "CPU_NUMA_REPL / CPU_NUMA_SHARD (all weights x1: model not loaded yet, or every weight was taken by "
                    "another buffer type)\n", ggml_cpu_numa_repl_n);
        }
    }
    if (!g_bound_new) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_bound_mtx);
    g_bound_new = false;

    constexpr int    k_samples = 8;
    constexpr size_t k_page    = 4096;
    std::vector<void *>  pages;
    std::vector<int>     want;
    size_t n_regions = 0, n_repl = 0, n_part = 0;
    double bytes_repl = 0, bytes_part = 0;
    for (numa_bound_region & r : g_bound) {
        if (r.checked || r.len == 0) {
            continue;
        }
        r.checked = true;
        n_regions++;
        (r.kind == 'r' ? n_repl : n_part)++;
        (r.kind == 'r' ? bytes_repl : bytes_part) += (double) r.len;
        const size_t n_pages = (r.len + k_page - 1) / k_page;
        const size_t n_s     = std::min<size_t>(k_samples, n_pages);
        for (size_t i = 0; i < n_s; ++i) {
            const size_t pg = n_s > 1 ? i * (n_pages - 1) / (n_s - 1) : 0;
            pages.push_back(r.p + pg * k_page);
            want.push_back(r.node);
        }
    }
    if (pages.empty()) {
        return;
    }
    std::vector<int> status(pages.size(), INT32_MIN);
    const long rc = syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nullptr, status.data(), 0);
    if (rc != 0) {
        fprintf(stderr, "NUMA-CHECK WARN placement: move_pages query failed (%s): placement of %zu bound region(s) "
                "not verified, mbind failures %d\n", strerror(errno), n_regions, g_mbind_failed);
        return;
    }
    // where the sampled pages of each wanted node really are
    int    n_ok = 0, n_wrong = 0, n_absent = 0, n_err = 0;
    int    wrong_from[GGML_NUMA_REPL_MAX_NODES * 16] = {};
    int    wrong_to[GGML_NUMA_REPL_MAX_NODES * 16]   = {};
    size_t n_pairs = 0;
    for (size_t i = 0; i < pages.size(); ++i) {
        const int got = status[i];
        if (got == want[i]) {
            n_ok++;
        } else if (got == -ENOENT) {
            n_absent++; // never touched (no data written there yet)
        } else if (got < 0) {
            n_err++;
        } else {
            n_wrong++;
            size_t j = 0;
            while (j < n_pairs && !(wrong_from[j] == want[i] && wrong_to[j] == got)) {
                j++;
            }
            if (j == n_pairs && n_pairs < sizeof(wrong_from) / sizeof(wrong_from[0])) {
                wrong_from[n_pairs] = want[i];
                wrong_to[n_pairs]   = got;
                n_pairs++;
            }
        }
    }
    char where[256] = "";
    for (size_t j = 0; j < n_pairs; ++j) {
        snprintf(where + strlen(where), sizeof(where) - strlen(where), "%snode %d -> node %d", j ? ", " : " (", wrong_from[j], wrong_to[j]);
    }
    if (n_pairs > 0) {
        snprintf(where + strlen(where), sizeof(where) - strlen(where), ")");
    }
    const char * level = (n_wrong > 0 || g_mbind_failed > 0) ? "FAIL" : (n_ok == 0 ? "WARN" : "OK");
    // a model load binds once; programs that allocate weights repeatedly (tests, adapters) would print a clean
    // result per allocation: after two OK lines only problems are printed
    static int n_ok_printed = 0;
    if (strcmp(level, "OK") == 0 && n_ok_printed++ >= 2) {
        return;
    }
    fprintf(stderr, "NUMA-CHECK %s placement: %zu region(s) checked (%zu replica(s), %.2f GiB; %zu expert part(s), %.2f GiB), "
            "mbind failed %d; sampled %zu page(s): %d on their node, %d on another node%s, %d not resident, %d error(s)%s\n",
            level, n_regions, n_repl, bytes_repl / (1u << 30), n_part, bytes_part / (1u << 30), g_mbind_failed,
            pages.size(), n_ok, n_wrong, where, n_absent, n_err,
            n_wrong > 0 ? " - those weights are read across sockets (correct but slow)" : "");
#else
    // no mbind outside Linux: nothing was bound, nothing to verify
#endif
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
    g_numa_repack    = numa_repl_env_int("GGML_NUMA_REPACK", 1) != 0;
    ggml_cpu_kernel_trace_on = numa_repl_env_int("GGML_NUMA_TRACE", 0) != 0;
    g_repl_max_bytes = std::getenv("GGML_NUMA_REPL_MAX_MIB") ?
            (size_t) std::max(0, numa_repl_env_int("GGML_NUMA_REPL_MAX_MIB", 4096)) << 20 : SIZE_MAX;

    int n;
    if (n_fake > 0) {
        n            = std::min(n_fake, GGML_NUMA_REPL_MAX_NODES);
        g_repl_fake  = true;
        g_repl_mbind = false;
        if (n_real_nodes > 1) {
            // task 056: a test switch left on the real box would silently disable pinning and mbind
            fprintf(stderr, "NUMA-CHECK WARN replicas: GGML_NUMA_FAKE_NODES=%d on a machine with %d NUMA nodes: "
                    "no pinning, no mbind (test mode) - unset it for real runs\n", n_fake, n_real_nodes);
        }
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

    // plain replicas after the other extra buffer types: a standard-layout weight that no layout buffer type takes
    auto & extra = ggml_backend_cpu_get_extra_buffer_types();
    if (std::find(extra.begin(), extra.end(), numa_repl_buft()) == extra.end()) {
        extra.push_back(numa_repl_buft());
    }
    // task 040: replicas in the repacked layout *before* the layout buffer types (CPU_REPACK, CPU_SNB_Q8_0, ...), so a
    // weight whose layout is NUMA-aware gets its SNB kernel and a copy per node; the other layouts keep x1 (pre-040)
    if (std::find(extra.begin(), extra.end(), numa_repl_packed_buft()) == extra.end()) {
        extra.insert(extra.begin(), numa_repl_packed_buft());
    }
    if (ggml_cpu_kernel_trace_on) {
        atexit(numa_kernel_trace_print);
    }

    // task 055/076: single-copy GET_ROWS tables are row-sharded (after CPU_NUMA_REPL in the probe order)
    g_kv_debug = numa_repl_env_int("GGML_NUMA_KV_DEBUG", 0) != 0;
    if (numa_repl_env_int("GGML_NUMA_ROWS", 1) != 0) {
        ggml_cpu_numa_rows_n = n;
        g_buft_rows = numa_rows_buft();
        if (std::find(extra.begin(), extra.end(), numa_rows_buft()) == extra.end()) {
            extra.push_back(numa_rows_buft());
        }
        g_buft_rows_packed = numa_rows_packed_buft();
        if (std::find(extra.begin(), extra.end(), g_buft_rows_packed) == extra.end()) {
            extra.push_back(g_buft_rows_packed);
        }
    }
    g_repl_kv = numa_repl_env_int("GGML_NUMA_REPL_KV", 1) != 0;
    if (g_repl_kv) {
        g_buft_kv = numa_kv_buft(); // not an extra buffer type: llama allocates its caches in it explicitly
    }

    // task 032: routed experts row-sharded by node, on by default with REPLICATE. Registered *first*, so the
    // placement probe offers it before CPU_REPACK: MUL_MAT_ID weights whose repacked kernel is node-aware are
    // sharded in the repacked layout, the others plain; replicated experts (GGML_NUMA_REPL_EXPERTS=1) skip it.
    g_shard_off = numa_repl_env_int("GGML_NUMA_SHARD_EXPERTS", 1) == 0;
    if (!g_shard_off && !g_repl_experts) {
        ggml_cpu_numa_shard_n = n;
        if (std::find(extra.begin(), extra.end(), numa_shard_buft()) == extra.end()) {
            extra.insert(extra.begin(), numa_shard_buft());
        }
    }

    GGML_LOG_INFO("%s: NUMA weight replication on: %d replica(s), %s, experts %s, repacked layouts %s, cap %s, "
        "larger GET_ROWS tables %s, KV cache %s\n", __func__, n,
        g_repl_fake ? "fake nodes (no mbind, no pinning)" : (g_repl_mbind ? "mbind + per-node pinning" : "no binding"),
        g_repl_experts ? "replicated" : (ggml_cpu_numa_shard_n > 0 ? "row-sharded by node (CPU_NUMA_SHARD)" : "x1 (plain CPU buffer)"),
        g_numa_repack ? "placed (NUMA-aware layouts)" : "off (GGML_NUMA_REPACK=0)",
        g_repl_max_bytes == SIZE_MAX ? "none (load planner)" :
            (std::to_string(g_repl_max_bytes >> 20) + " MiB").c_str(),
        ggml_cpu_numa_rows_n > 0 ? "row-sharded by node (CPU_NUMA_ROWS)" : "x1 (plain CPU buffer)",
        g_repl_kv ? "replicated per node (CPU_NUMA_KV)" : "x1 (plain CPU buffer)");
}

bool ggml_cpu_numa_repl_is_fake(void) {
    return g_repl_fake;
}

const void * ggml_cpu_numa_repl_data(const struct ggml_tensor * t, int ith) {
    const ggml_backend_buffer * b = t->buffer;
    if (b == nullptr || !numa_repl_is_buft(b->buft) || b->context == nullptr) {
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

size_t ggml_backend_cpu_numa_shard_alloc_size(const struct ggml_tensor * tensor, int node) {
    const int n = ggml_cpu_numa_shard_n;
    GGML_ASSERT(node >= 0 && node < n);
    return ggml_cpu_numa_shard_part_offset(tensor, n, node + 1) -
           ggml_cpu_numa_shard_part_offset(tensor, n, node);
}

int ggml_backend_cpu_numa_node_id(int k) {
    return g_repl_fake ? k : ggml_cpu_numa_node_id(k);
}

bool ggml_backend_cpu_numa_is_fake(void) {
    return g_repl_fake;
}

void * ggml_backend_cpu_numa_repl_replica_data(const struct ggml_tensor * tensor, int node) {
    const ggml_backend_buffer * b = tensor->buffer;
    if (b == nullptr || !numa_repl_is_buft(b->buft) || b->context == nullptr) {
        return nullptr;
    }
    const auto * ctx = (const numa_repl_buffer_context *) b->context;
    if (node < 0 || node >= ctx->n) {
        return nullptr;
    }
    return numa_repl_ptr(ctx, tensor, node);
}

ggml_backend_buffer_type_t ggml_backend_cpu_numa_repl_packed_buffer_type(void) {
    return ggml_cpu_numa_repl_n > 0 ? numa_repl_packed_buft() : nullptr;
}

const char * ggml_backend_cpu_numa_tensor_layout(const struct ggml_tensor * tensor) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    if (base->buffer == nullptr || !ggml_cpu_is_numa_buft(base->buffer->buft)) {
        return nullptr;
    }
    return numa_layout_name(base);
}

ggml_backend_buffer_type_t ggml_backend_cpu_numa_shard_buffer_type(void) {
    return ggml_cpu_numa_shard_n > 0 ? numa_shard_buft() : nullptr;
}

int ggml_backend_cpu_numa_shard_n_nodes(void) {
    return ggml_cpu_numa_shard_n;
}

void * ggml_backend_cpu_numa_shard_part(const struct ggml_tensor * tensor, int node, size_t * size, int64_t * row0, int64_t * row1) {
    const int n = ggml_cpu_numa_shard_n;
    if (!ggml_cpu_numa_is_sharded(tensor) || node < 0 || node >= n) {
        return nullptr;
    }
    int64_t r0, r1;
    ggml_cpu_numa_shard_rows(tensor->ne[1], n, node, &r0, &r1);
    if (size) {
        *size = (size_t) ggml_cpu_numa_shard_n_experts(tensor) * (size_t) (r1 - r0) * tensor->nb[1];
    }
    if (row0) {
        *row0 = r0;
    }
    if (row1) {
        *row1 = r1;
    }
    return (char *) tensor->data + ggml_cpu_numa_shard_part_offset(tensor, n, node);
}

void ggml_backend_cpu_numa_shard_work(const struct ggml_tensor * tensor, int ith, int nth, int unit, int * n_seg, int * node,
                                      int64_t * row0, int64_t * row1) {
    ggml_compute_params params = {};
    params.ith = ith;
    params.nth = nth;
    ggml_cpu_mmid_work w;
    ggml_cpu_mmid_work_init(&params, tensor, unit, &w);
    *n_seg = w.n_seg;
    for (int s = 0; s < w.n_seg; ++s) {
        node[s] = w.node[s];
        row0[s] = std::min<int64_t>(w.u0[s] * unit, tensor->ne[1]);
        row1[s] = std::min<int64_t>(w.u1[s] * unit, tensor->ne[1]);
    }
}

// --- public API, task 055 ----------------------------------------------------------------------------

ggml_backend_buffer_type_t ggml_backend_cpu_numa_kv_buffer_type(void) {
    return ggml_cpu_numa_repl_n > 0 && g_repl_kv ? numa_kv_buft() : nullptr;
}

ggml_backend_buffer_type_t ggml_backend_cpu_numa_rows_buffer_type(void) {
    return ggml_cpu_numa_rows_n > 0 ? numa_rows_buft() : nullptr;
}

ggml_backend_buffer_type_t ggml_backend_cpu_numa_rows_packed_buffer_type(void) {
    return ggml_cpu_numa_rows_n > 0 ? g_buft_rows_packed : nullptr;
}

size_t ggml_backend_cpu_numa_rows_alloc_size(const struct ggml_tensor * tensor, int node) {
    return ggml_backend_cpu_numa_rows_alloc_size_for(tensor->buffer ? tensor->buffer->buft : g_buft_rows, tensor, node);
}

size_t ggml_backend_cpu_numa_rows_alloc_size_for(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor, int node) {
    const int n = ggml_cpu_numa_rows_n;
    GGML_ASSERT(node >= 0 && node < n);
    int64_t r0, r1;
    ggml_cpu_numa_rows_part(tensor, n, node, &r0, &r1);
    size_t o0 = (size_t) r0 * tensor->nb[1];
    size_t o1 = (size_t) r1 * tensor->nb[1];
    if (node == n - 1) {
        o1 = numa_rows_buft_get_alloc_size(buft, tensor);
    }
    return o1 > o0 ? o1 - o0 : 0;
}

void * ggml_backend_cpu_numa_rows_part(const struct ggml_tensor * tensor, int node, int64_t * row0, int64_t * row1) {
    const int n = ggml_cpu_numa_rows_n;
    if (!ggml_cpu_numa_is_rows(tensor) || node < 0 || node >= n) {
        return nullptr;
    }
    int64_t r0, r1;
    ggml_cpu_numa_rows_part(tensor, n, node, &r0, &r1);
    if (row0) {
        *row0 = r0;
    }
    if (row1) {
        *row1 = r1;
    }
    return (char *) tensor->data + (size_t) r0 * tensor->nb[1];
}

void ggml_backend_cpu_numa_rows_set_trace(void (*fn)(int ith, int64_t row)) {
    ggml_cpu_numa_rows_trace = fn;
}
