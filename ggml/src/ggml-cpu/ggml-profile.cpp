// Opt-in per-op profiler for the CPU backend (task 038). See ggml-profile.h for the env vars and
// docs/research/op-profile.md for the output schema.
//
// What it records, per graph node of a decode graph (batch 1):
//   * op, src0 (weight) type, layer role from the tensor names, weight bytes actually read,
//     total src/dst traffic bytes;
//   * per-thread start/end timestamps -> thread-0 work time, node wall span (slowest thread),
//     straggler time (max end - thread-0 end) and the gap to the next node (barrier + idle).
// Aggregated per (op, src0 type, role) over N decode graphs -> JSON + markdown.
//
// Off by default: `ggml_cpu_prof_enabled` stays 0 and the compute loop takes one branch per node.

#include "ggml-profile.h"

#include "ggml-backend.h"
#include "ggml-barrier.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#if defined(_WIN32)
#   ifndef WIN32_LEAN_AND_MEAN
#   define WIN32_LEAN_AND_MEAN
#   endif
#   ifndef NOMINMAX
#   define NOMINMAX
#   endif
#   include <windows.h>
#else
#   include <time.h>
#endif

int ggml_cpu_prof_enabled = 0;

namespace {

// ------------------------------------------------------------------------------------ timing ---

#if defined(_WIN32)
static int64_t g_prof_clock_freq = 0; // QueryPerformanceFrequency, set once in ggml_cpu_prof_init()
#endif

int64_t prof_now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    const int64_t f = g_prof_clock_freq > 0 ? g_prof_clock_freq : 1;
    return (c.QuadPart / f) * 1000000000LL + ((c.QuadPart % f) * 1000000000LL) / f;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + (int64_t) ts.tv_nsec;
#endif
}

// -------------------------------------------------------------------------------------- roles ---

enum prof_role {
    PROF_ROLE_OTHER = 0,
    PROF_ROLE_ATTN,
    PROF_ROLE_FFN,
    PROF_ROLE_EXPERTS,
    PROF_ROLE_SHARED,
    PROF_ROLE_ROUTER,
    PROF_ROLE_INDEXER,
    PROF_ROLE_ENGRAM,
    PROF_ROLE_MHC,
    PROF_ROLE_HEAD,
    PROF_ROLE_COUNT,
};

const char * const PROF_ROLE_NAMES[PROF_ROLE_COUNT] = {
    "other", "attn", "ffn", "experts", "shared", "router", "indexer", "engram", "mhc", "head",
};

bool prof_has(const char * s, const char * sub) {
    return s != nullptr && std::strstr(s, sub) != nullptr;
}

// Layer role from the weight tensor name (llama names them "blk.N.<role>...weight"), falling back
// to the node name for ops without a src0. Order matters: "indexer_attn_k" is an indexer weight,
// "hc_attn_fn" belongs to the mHC block, "ffn_up_exps" is a routed expert.
int prof_role_of(const char * weight, const char * node_name) {
    const char * n = (weight != nullptr && *weight != '\0') ? weight : node_name;
    if (prof_has(n, "engram"))     return PROF_ROLE_ENGRAM;
    if (prof_has(n, "compressor")) return PROF_ROLE_INDEXER; // KV compressor of the sparse indexer
    if (prof_has(n, "indexer"))    return PROF_ROLE_INDEXER;
    if (prof_has(n, "shexp"))      return PROF_ROLE_SHARED;
    if (prof_has(n, "exps"))       return PROF_ROLE_EXPERTS;
    if (prof_has(n, "gate_inp"))   return PROF_ROLE_ROUTER;
    if (prof_has(n, "hc_"))        return PROF_ROLE_MHC;
    if (prof_has(n, "attn"))       return PROF_ROLE_ATTN;
    if (prof_has(n, "ffn_"))       return PROF_ROLE_FFN;
    if (prof_has(n, "token_embd") || prof_has(n, "output") || prof_has(n, "result")) {
        return PROF_ROLE_HEAD;
    }
    return PROF_ROLE_OTHER;
}

// -------------------------------------------------------------------------------------- state ---

struct prof_key {
    int     op      = 0;
    int     type    = -1; // ggml_type of src0, -1 when the node has no src0
    int     role    = PROF_ROLE_OTHER;
    int64_t count   = 0;
    int64_t span_ns = 0;  // slowest-thread wall time of the node
    int64_t t0_ns   = 0;  // thread-0 work time
    int64_t sync_ns = 0;  // thread-0 gap to the next node (barrier + idle)
    int64_t skew_ns = 0;  // slowest thread - thread 0 (load imbalance)
    int64_t wbytes  = 0;  // weight bytes actually read
    int64_t tbytes  = 0;  // weight + src1 + dst bytes
};

struct prof_node {
    int     key    = -1;
    int64_t wbytes = 0;
    int64_t tbytes = 0;
};

struct prof_tally {
    std::string name;
    int64_t     tensors = 0;
    int64_t     bytes   = 0;
};

struct prof_state {
    int         enabled   = 0;
    bool        init_done = false;
    std::string out_path;

    // per graph
    bool                        recording = false;
    int                         n_nodes   = 0;
    int                         n_threads = 0;
    int                         n_batch   = 0;
    std::vector<prof_node>      meta;
    std::vector<unsigned char>  measured;
    std::vector<std::vector<int64_t> > t_start; // [ith][slot]
    std::vector<std::vector<int64_t> > t_end;

    // config snapshot of the first recorded graph
    bool cfg_done      = false;
    int  cfg_threads   = 0;
    int  cfg_barrier   = 0;
    int  cfg_groups    = 0;
    int  cfg_numa      = 0;
    int  cfg_repl      = 0;
    bool cfg_repl_fake = false;
    bool layouts_done  = false;
    int64_t cfg_skip_graphs = -1; // GGML_PROFILE_SKIP_GRAPHS, resolved once

    // aggregates
    std::vector<prof_key>  keys;
    std::vector<prof_tally> layouts;      // by src0 buffer-type name ("CPU", "CPU_REPACK", ...)
    std::vector<prof_tally> layout_types; // by src0 type on a non-plain layout (repack evidence)
    std::vector<std::pair<int, int> > skipped_batch; // (n_batch, number of graphs)

    int64_t n_graphs   = 0;
    int64_t n_recorded = 0;
    int64_t n_skipped  = 0;
    int64_t n_warmup   = 0; // decode graphs dropped as warm-up (GGML_PROFILE_SKIP_GRAPHS)
    int64_t n_dropped  = 0; // another graph was being profiled in this process (concurrent pools)
    int64_t tot_nodes  = 0;
    int64_t tot_span   = 0;
    int64_t tot_t0     = 0;
    int64_t tot_sync   = 0;
    int64_t tot_skew   = 0;
    int64_t tot_wbytes = 0;
    int64_t tot_tbytes = 0;
    int64_t tot_wall   = 0;

    // per-graph wall time of the recorded graphs (the first one carries the warm-up),
    // kept as a short series so a reader can see whether an average is a warm-up artefact
    std::vector<std::pair<int64_t, int64_t> > series; // (graph ordinal, wall ns)

    bool written = false;
};

prof_state g_prof;
std::atomic<int> g_inflight(0); // graphs being profiled at the same time (normally 0 or 1)

// ------------------------------------------------------------------------------ node metadata ---

int64_t prof_weight_bytes(const struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    if (src0 == nullptr) {
        return 0;
    }

    switch (node->op) {
        case GGML_OP_MUL_MAT:
            // the Hadamard matmuls of the quantized KV path execute as an FWHT (they read src1 only)
            if (node->op_params[1] == GGML_HINT_SRC0_IS_HADAMARD) {
                return 0;
            }
            return (int64_t) ggml_nbytes(src0);

        case GGML_OP_MUL_MAT_ID: {
            // only the rows of the experts this token actually routed to
            const struct ggml_tensor * ids = node->src[2];
            const int64_t n_as = src0->ne[2] > 0 ? src0->ne[2] : 1;
            const int64_t slab = (int64_t) ggml_nbytes(src0) / n_as;
            int64_t n_used = 1;
            if (ids != nullptr) {
                const int64_t n_slots = ids->ne[0];
                const int64_t n_tok   = ids->ne[1] > 0 ? ids->ne[1] : 1;
                if (ids->data != nullptr && ids->type == GGML_TYPE_I32) {
                    int32_t used[64];
                    int     n       = 0;
                    bool    capped  = false; // more distinct ids than the dedupe buffer holds
                    for (int64_t t = 0; t < n_tok && !capped; t++) {
                        const char * base = (const char *) ids->data + t*ids->nb[1];
                        for (int64_t s = 0; s < n_slots && !capped; s++) {
                            const int32_t a = *(const int32_t *) (base + s*ids->nb[0]);
                            if (a < 0) {
                                continue;
                            }
                            bool seen = false;
                            for (int j = 0; j < n; j++) {
                                if (used[j] == a) { seen = true; break; }
                            }
                            if (seen) {
                                continue;
                            }
                            if (n == 64) {
                                capped = true;
                                break;
                            }
                            used[n++] = a;
                        }
                    }
                    // with the dedupe buffer full, report the upper bound (all slots) instead of
                    // silently under-counting
                    n_used = capped ? n_slots * n_tok : n;
                } else {
                    n_used = n_slots * n_tok;
                }
            }
            return n_used * slab;
        }

        case GGML_OP_GET_ROWS: {
            // lookup tables (embeddings, Engram rows): the rows named by src1 are the bytes read
            const struct ggml_tensor * idx = node->src[1];
            if (idx == nullptr) {
                return 0;
            }
            return (int64_t) ggml_row_size(src0->type, src0->ne[0]) * ggml_nelements(idx);
        }

        default:
            return (int64_t) ggml_nbytes(src0);
    }
}

int prof_key_index(int op, int type, int role) {
    for (size_t i = 0; i < g_prof.keys.size(); i++) {
        const prof_key & k = g_prof.keys[i];
        if (k.op == op && k.type == type && k.role == role) {
            return (int) i;
        }
    }
    prof_key k;
    k.op   = op;
    k.type = type;
    k.role = role;
    g_prof.keys.push_back(k);
    return (int) g_prof.keys.size() - 1;
}

prof_tally * prof_tally_get(std::vector<prof_tally> & v, const char * name) {
    for (size_t i = 0; i < v.size(); i++) {
        if (v[i].name == name) {
            return &v[i];
        }
    }
    prof_tally t;
    t.name = name;
    v.push_back(t);
    return &v.back();
}

const char * prof_buft_name(const struct ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return "none";
    }
    const char * n = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    return n != nullptr ? n : "?";
}

// Weight-tensor accounting per buffer layout (planned once per graph; the tensors are gone by the
// time the profile is written at exit, so it cannot be done at flush time).
void prof_scan_layouts(const struct ggml_cgraph * cgraph) {
    std::vector<const struct ggml_tensor *> seen;
    seen.reserve(256);
    for (int i = 0; i < (int) cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID &&
            node->op != GGML_OP_GET_ROWS)) {
            continue;
        }
        const struct ggml_tensor * src0 = node->src[0];
        if (src0 == nullptr || src0->buffer == nullptr) {
            continue;
        }
        bool dup = false;
        for (size_t j = 0; j < seen.size(); j++) {
            if (seen[j] == src0) { dup = true; break; }
        }
        if (dup) {
            continue;
        }
        if (seen.size() < 65536) {
            seen.push_back(src0);
        }
        const char * bn = prof_buft_name(src0);
        prof_tally * L = prof_tally_get(g_prof.layouts, bn);
        L->tensors++;
        L->bytes += (int64_t) ggml_nbytes(src0);
        if (std::strstr(bn, "REPACK") != nullptr) {
            prof_tally * T = prof_tally_get(g_prof.layout_types, ggml_type_name(src0->type));
            T->tensors++;
            T->bytes += (int64_t) ggml_nbytes(src0);
        }
    }
}

} // namespace

// ------------------------------------------------------------------------------------- public ---

const char * ggml_cpu_prof_out_path(void) {
    return g_prof.out_path.empty() ? nullptr : g_prof.out_path.c_str();
}

static void prof_atexit(void) {
    const char * p = ggml_cpu_prof_out_path();
    if (p != nullptr) {
        ggml_cpu_prof_write(p);
    }
}

void ggml_cpu_prof_init(void) {
    if (g_prof.init_done) {
        return;
    }
    g_prof.init_done = true;

    const char * e = std::getenv("GGML_CPU_PROFILE");
    const char * p = std::getenv("LLAMA_PROFILE_OUT");

    bool on = e != nullptr && *e != '\0' && std::atoi(e) != 0;
    if (p != nullptr && *p != '\0') {
        g_prof.out_path = p;
        on = true; // an output path implies "collect"
    }
    if (on && g_prof.out_path.empty()) {
        g_prof.out_path = "ggml-profile"; // GGML_CPU_PROFILE=1 alone still writes something
    }

    g_prof.enabled            = on ? 1 : 0;
    ggml_cpu_prof_enabled     = g_prof.enabled;

#if defined(_WIN32)
    if (on) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        g_prof_clock_freq = (int64_t) f.QuadPart;
    }
#endif

    if (on) {
        std::atexit(prof_atexit);
    }
}

int64_t ggml_cpu_prof_stamp(void) {
    return prof_now_ns();
}

void ggml_cpu_prof_graph_prepare(struct ggml_cgraph * cgraph, int n_threads,
                                 const struct ggml_threadpool * tp) {
    if (!g_prof.enabled) {
        return;
    }
    g_prof.recording = false;
    if (cgraph == nullptr || cgraph->n_nodes <= 0) {
        return;
    }
    g_prof.n_graphs++;

    if (g_inflight.exchange(1) != 0) {
        // another pool is already profiling a graph in this process; skip this one
        g_prof.n_dropped++;
        return;
    }

    // graph class: the number of tokens in the graph is the batch dimension of its last node
    int n_batch = 1;
    {
        const struct ggml_tensor * last = cgraph->nodes[cgraph->n_nodes - 1];
        if (last != nullptr && last->ne[1] > 0) {
            n_batch = (int) last->ne[1];
        }
    }

    static int want_batch = -1;
    if (want_batch < 0) {
        const char * b = std::getenv("GGML_PROFILE_BATCH");
        want_batch = (b != nullptr && *b != '\0') ? std::atoi(b) : 1;
    }
    if (n_batch != want_batch) {
        g_prof.n_skipped++;
        bool found = false;
        for (size_t i = 0; i < g_prof.skipped_batch.size(); i++) {
            if (g_prof.skipped_batch[i].first == n_batch) {
                g_prof.skipped_batch[i].second++;
                found = true;
            }
        }
        if (!found) {
            g_prof.skipped_batch.push_back(std::make_pair(n_batch, 1));
        }
        g_inflight.store(0);
        return;
    }

    if (n_threads <= 0) {
        g_inflight.store(0);
        return;
    }
    if (n_threads > GGML_MAX_N_THREADS) {
        n_threads = GGML_MAX_N_THREADS;
    }

    // The first decode graphs of a process are warm-up: first-touch page faults of the mapped
    // model file, allocation of the KV/logits buffers, page tables. They are real but they are not
    // what a token costs, so they are dropped (GGML_PROFILE_SKIP_GRAPHS, default 2, 0 = keep all).
    if (g_prof.cfg_skip_graphs < 0) {
        const char * s = std::getenv("GGML_PROFILE_SKIP_GRAPHS");
        g_prof.cfg_skip_graphs = (s != nullptr && *s != '\0') ? (int64_t) std::atoll(s) : 2;
        if (g_prof.cfg_skip_graphs < 0) {
            g_prof.cfg_skip_graphs = 0;
        }
    }
    if (g_prof.n_warmup < g_prof.cfg_skip_graphs) {
        g_prof.n_warmup++;
        g_inflight.store(0);
        return;
    }

    if (!g_prof.cfg_done) {
        g_prof.cfg_done      = true;
        g_prof.cfg_threads   = n_threads;
        g_prof.cfg_barrier   = tp != nullptr ? ggml_barrier_pool_mode(tp) : GGML_BARRIER_MODE_FLAT;
        g_prof.cfg_groups    = tp != nullptr ? ggml_barrier_pool_n_groups(tp) : 1;
        g_prof.cfg_numa      = ggml_barrier_default_n_groups();
        g_prof.cfg_repl      = ggml_cpu_numa_repl_n;
        g_prof.cfg_repl_fake = ggml_cpu_numa_repl_is_fake();
    }

    g_prof.n_nodes   = (int) cgraph->n_nodes;
    g_prof.n_threads = n_threads;
    g_prof.n_batch   = n_batch;

    g_prof.meta.assign(g_prof.n_nodes, prof_node());
    g_prof.measured.assign(g_prof.n_nodes, 0);
    g_prof.t_start.resize(n_threads);
    g_prof.t_end.resize(n_threads);
    for (int i = 0; i < n_threads; i++) {
        g_prof.t_start[i].assign(g_prof.n_nodes, 0);
        g_prof.t_end[i].assign(g_prof.n_nodes, 0);
    }

    if (!g_prof.layouts_done) {
        // the weights of a graph do not change between tokens: one pass is enough
        g_prof.layouts_done = true;
        prof_scan_layouts(cgraph);
    }

    g_prof.recording = true;
}

void ggml_cpu_prof_node(int ith, int slot, const struct ggml_tensor * node, int64_t t0) {
    if (!g_prof.recording) {
        return;
    }
    if (ith < 0 || ith >= g_prof.n_threads || slot < 0 || slot >= g_prof.n_nodes) {
        return;
    }
    const int64_t t1 = prof_now_ns();
    g_prof.t_start[ith][slot] = t0;
    g_prof.t_end[ith][slot]   = t1;

    if (ith == 0) {
        prof_node m;
        if (node != nullptr) {
            const struct ggml_tensor * src0 = node->src[0];
            const int type = src0 != nullptr ? (int) src0->type : -1;
            const int role = prof_role_of(src0 != nullptr ? src0->name : nullptr, node->name);
            m.key    = prof_key_index((int) node->op, type, role);
            m.wbytes = prof_weight_bytes(node);
            m.tbytes = m.wbytes;
            if (node->src[1] != nullptr) {
                m.tbytes += (int64_t) ggml_nbytes(node->src[1]);
            }
            m.tbytes += (int64_t) ggml_nbytes(node);
        }
        g_prof.meta[slot]     = m;
        g_prof.measured[slot] = 1;
    }
}

void ggml_cpu_prof_graph_finish(int ith) {
    // After the final barrier, only thread 0 may read or reset the recording state.
    if (ith != 0 || !g_prof.recording) {
        return;
    }
    g_prof.recording = false;

    const int n_nodes = g_prof.n_nodes;
    const int n_thr   = g_prof.n_threads;

    int64_t prev_end0 = 0;
    bool    have_prev = false;
    int64_t g_start   = 0;
    int64_t g_end     = 0;
    int64_t nodes     = 0;

    for (int k = 0; k < n_nodes; k++) {
        if (!g_prof.measured[k]) {
            continue;
        }
        std::vector<int64_t> & ts = g_prof.t_start[0];
        std::vector<int64_t> & te = g_prof.t_end[0];
        const int64_t s0 = ts[k];
        const int64_t e0 = te[k];
        int64_t mn = s0;
        int64_t mx = e0;
        for (int i = 1; i < n_thr; i++) {
            const int64_t si = g_prof.t_start[i][k];
            const int64_t ei = g_prof.t_end[i][k];
            if (ei == 0) {
                continue;
            }
            if (si < mn) { mn = si; }
            if (ei > mx) { mx = ei; }
        }

        int64_t span = mx - mn;
        int64_t work = e0 - s0;
        int64_t skew = mx - e0;
        int64_t sync = have_prev ? s0 - prev_end0 : 0;
        if (span < 0) { span = 0; }
        if (work < 0) { work = 0; }
        if (skew < 0) { skew = 0; }
        if (sync < 0) { sync = 0; }

        const prof_node & m = g_prof.meta[k];
        if (m.key >= 0) {
            prof_key & K = g_prof.keys[m.key];
            K.count++;
            K.span_ns  += span;
            K.t0_ns    += work;
            K.sync_ns  += sync;
            K.skew_ns  += skew;
            K.wbytes   += m.wbytes;
            K.tbytes   += m.tbytes;
        }
        g_prof.tot_span   += span;
        g_prof.tot_t0     += work;
        g_prof.tot_sync   += sync;
        g_prof.tot_skew   += skew;
        g_prof.tot_wbytes += m.wbytes;
        g_prof.tot_tbytes += m.tbytes;

        if (!have_prev) {
            g_start  = mn;
            have_prev = true;
        }
        g_end     = mx;
        prev_end0 = e0;
        nodes++;
    }

    if (nodes > 0) {
        g_prof.tot_nodes += nodes;
        g_prof.tot_wall  += g_end - g_start;
        if (g_prof.series.size() < 4096) {
            g_prof.series.push_back(std::make_pair(g_prof.n_recorded, g_end - g_start));
        }
        g_prof.n_recorded++;
    }
    g_inflight.store(0);
}

// ------------------------------------------------------------------------------------ output ---

namespace {

// "value per token" helpers: every aggregate is divided by the number of recorded decode graphs
double prof_per_graph(int64_t v) {
    return g_prof.n_recorded > 0 ? (double) v / (double) g_prof.n_recorded : 0.0;
}

double prof_ms(int64_t ns) {
    return prof_per_graph(ns) / 1e6;
}

double prof_gb(int64_t bytes) {
    return prof_per_graph(bytes) / 1e9;
}

double prof_mb(int64_t bytes) {
    return prof_per_graph(bytes) / 1e6;
}

double prof_gbps(int64_t bytes, int64_t ns) {
    return ns > 0 ? (double) bytes / (double) ns : 0.0; // bytes/ns == GB/s
}

const char * prof_op_name(int op) {
    const char * n = ggml_op_name((enum ggml_op) op);
    return n != nullptr ? n : "?";
}

const char * prof_type_name(int type) {
    if (type < 0) {
        return "-";
    }
    const char * n = ggml_type_name((enum ggml_type) type);
    return n != nullptr ? n : "?";
}

const char * prof_role_name(int role) {
    return role >= 0 && role < PROF_ROLE_COUNT ? PROF_ROLE_NAMES[role] : "?";
}

// aggregates over one dimension of the key table: 0 = op, 1 = src0 type, 2 = layer role
std::vector<prof_key> prof_aggregate(int dim) {
    std::vector<prof_key> out;
    for (size_t i = 0; i < g_prof.keys.size(); i++) {
        const prof_key & k = g_prof.keys[i];
        const int sel = dim == 0 ? k.op : dim == 1 ? k.type : k.role;
        prof_key * dst = nullptr;
        for (size_t j = 0; j < out.size(); j++) {
            const int other = dim == 0 ? out[j].op : dim == 1 ? out[j].type : out[j].role;
            if (other == sel) {
                dst = &out[j];
                break;
            }
        }
        if (dst == nullptr) {
            prof_key fresh;
            fresh.count   = 0;
            fresh.span_ns = 0;
            fresh.t0_ns   = 0;
            fresh.sync_ns = 0;
            fresh.skew_ns = 0;
            fresh.wbytes  = 0;
            fresh.tbytes  = 0;
            if (dim == 0) {
                fresh.op = k.op;
            } else if (dim == 1) {
                fresh.type = k.type;
            } else {
                fresh.role = k.role;
            }
            out.push_back(fresh);
            dst = &out.back();
        }
        dst->count   += k.count;
        dst->span_ns += k.span_ns;
        dst->t0_ns   += k.t0_ns;
        dst->sync_ns += k.sync_ns;
        dst->skew_ns += k.skew_ns;
        dst->wbytes  += k.wbytes;
        dst->tbytes  += k.tbytes;
    }
    return out;
}

void prof_sort_by_span_desc(std::vector<prof_key> & v) {
    for (size_t i = 0; i + 1 < v.size(); i++) {
        for (size_t j = 0; j + 1 < v.size() - i; j++) {
            if (v[j].span_ns < v[j+1].span_ns) {
                const prof_key t = v[j];
                v[j] = v[j+1];
                v[j+1] = t;
            }
        }
    }
}

std::string prof_utc_now(void) {
    const time_t t = time(nullptr);
    struct tm tmv;
#if defined(_WIN32)
    gmtime_s(&tmv, &t);
#else
    gmtime_r(&t, &tmv);
#endif
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday,
                  tmv.tm_hour, tmv.tm_min, tmv.tm_sec);
    return std::string(buf);
}

std::string prof_size_str(int64_t bytes) {
    char buf[64];
    if (bytes >= 1000000000LL) {
        std::snprintf(buf, sizeof(buf), "%.2f GB", (double) bytes / 1e9);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f MB", (double) bytes / 1e6);
    }
    return std::string(buf);
}

std::string prof_env_or(const char * name, const char * def) {
    const char * v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : std::string(def);
}

void prof_json_isa(FILE * f) {
    std::fprintf(f,
        "    \"isa\": {\"avx\": %d, \"ssse3\": %d, \"avx2\": %d, \"fma\": %d, \"f16c\": %d, "
        "\"avx512\": %d, \"avx512_vnni\": %d, \"avx_vnni\": %d},\n",
        (int) ggml_cpu_has_avx(), (int) ggml_cpu_has_ssse3(), (int) ggml_cpu_has_avx2(),
        (int) ggml_cpu_has_fma(), (int) ggml_cpu_has_f16c(), (int) ggml_cpu_has_avx512(),
        (int) ggml_cpu_has_avx512_vnni(), (int) ggml_cpu_has_avx_vnni());
}

void prof_json_build(FILE * f) {
    std::fprintf(f, "  \"build\": {\n");
    std::fprintf(f, "    \"backend\": \"ggml-cpu\",\n");
    prof_json_isa(f);
#if defined(_OPENMP)
    const int openmp = 1;
#else
    const int openmp = 0;
#endif
    std::fprintf(f, "    \"openmp\": %d,\n", openmp);
    std::fprintf(f, "    \"threads\": %d,\n", g_prof.cfg_threads);
    std::fprintf(f, "    \"barrier\": {\"mode\": \"%s\", \"groups\": %d},\n",
                 g_prof.cfg_barrier == GGML_BARRIER_MODE_HIER ? "hier" : "flat", g_prof.cfg_groups);
    std::fprintf(f, "    \"numa\": {\"nodes\": %d, \"replicas\": %d, \"replicas_fake\": %s},\n",
                 g_prof.cfg_numa, g_prof.cfg_repl, g_prof.cfg_repl_fake ? "true" : "false");
    std::fprintf(f, "    \"env\": {\"GGML_BARRIER\": \"%s\", \"GGML_NUMA_FAKE_NODES\": \"%s\", "
                    "\"GGML_NUMA_REPL_EXPERTS\": \"%s\", \"GGML_SRC1_PACK_REUSE\": \"%s\"},\n",
                 prof_env_or("GGML_BARRIER", "").c_str(),
                 prof_env_or("GGML_NUMA_FAKE_NODES", "").c_str(),
                 prof_env_or("GGML_NUMA_REPL_EXPERTS", "").c_str(),
                 prof_env_or("GGML_SRC1_PACK_REUSE", "").c_str());
    std::fprintf(f, "    \"layouts\": [");
    for (size_t i = 0; i < g_prof.layouts.size(); i++) {
        std::fprintf(f, "%s{\"name\": \"%s\", \"tensors\": %lld, \"bytes\": %lld}",
                     i == 0 ? "" : ", ", g_prof.layouts[i].name.c_str(),
                     (long long) g_prof.layouts[i].tensors, (long long) g_prof.layouts[i].bytes);
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "    \"repack_types\": [");
    for (size_t i = 0; i < g_prof.layout_types.size(); i++) {
        std::fprintf(f, "%s{\"type\": \"%s\", \"tensors\": %lld, \"bytes\": %lld}",
                     i == 0 ? "" : ", ", g_prof.layout_types[i].name.c_str(),
                     (long long) g_prof.layout_types[i].tensors,
                     (long long) g_prof.layout_types[i].bytes);
    }
    std::fprintf(f, "]\n");
    std::fprintf(f, "  },\n");
}

void prof_json_rows(FILE * f, const char * name, int dim, int with_key) {
    std::vector<prof_key> rows;
    if (dim < 0) {
        for (size_t i = 0; i < g_prof.keys.size(); i++) {
            rows.push_back(g_prof.keys[i]);
        }
    } else {
        rows = prof_aggregate(dim);
    }
    prof_sort_by_span_desc(rows);

    std::fprintf(f, "  \"%s\": [\n", name);
    for (size_t i = 0; i < rows.size(); i++) {
        const prof_key & k = rows[i];
        const double span = (double) k.span_ns;
        const double share = g_prof.tot_span > 0 ? span / (double) g_prof.tot_span : 0.0;
        std::fprintf(f, "    {\"op\": \"%s\", \"src0_type\": \"%s\", \"role\": \"%s\", ",
                     prof_op_name(k.op), prof_type_name(k.type), prof_role_name(k.role));
        std::fprintf(f, "\"nodes_per_token\": %.3f, \"wall_ms_per_token\": %.4f, ",
                     prof_per_graph(k.count), prof_ms(k.span_ns));
        std::fprintf(f, "\"thread0_ms_per_token\": %.4f, \"sync_ms_per_token\": %.4f, "
                        "\"straggler_ms_per_token\": %.4f, ",
                     prof_ms(k.t0_ns), prof_ms(k.sync_ns), prof_ms(k.skew_ns));
        std::fprintf(f, "\"weight_gb_per_token\": %.4f, \"traffic_gb_per_token\": %.4f, ",
                     prof_gb(k.wbytes), prof_gb(k.tbytes));
        std::fprintf(f, "\"achieved_gbps\": %.2f, \"share\": %.4f}%s\n",
                     prof_gbps(k.wbytes, k.span_ns), share, i + 1 < rows.size() ? "," : "");
    }
    std::fprintf(f, "  ],\n");
    (void) with_key;
}

void prof_write_json(FILE * f) {
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"schema\": \"ggml-cpu-op-profile/1\",\n");
    std::fprintf(f, "  \"generated_utc\": \"%s\",\n", prof_utc_now().c_str());
    std::fprintf(f, "  \"tool\": \"ggml-cpu profiler (task 038)\",\n");

    prof_json_build(f);

    std::fprintf(f, "  \"graphs\": {\"prepared\": %lld, \"recorded\": %lld, \"skipped\": %lld, "
                    "\"skipped_warmup\": %lld, \"skipped_concurrent\": %lld, "
                    "\"skip_warmup_graphs\": %lld, \"batch\": %d, \"skipped_by_batch\": {",
                 (long long) g_prof.n_graphs, (long long) g_prof.n_recorded,
                 (long long) g_prof.n_skipped, (long long) g_prof.n_warmup,
                 (long long) g_prof.n_dropped, (long long) g_prof.cfg_skip_graphs, g_prof.n_batch);
    for (size_t i = 0; i < g_prof.skipped_batch.size(); i++) {
        std::fprintf(f, "%s\"%d\": %d", i == 0 ? "" : ", ",
                     g_prof.skipped_batch[i].first, g_prof.skipped_batch[i].second);
    }
    std::fprintf(f, "}},\n");

    std::fprintf(f, "  \"totals\": {\n");
    std::fprintf(f, "    \"tokens\": %lld,\n", (long long) g_prof.n_recorded);    std::fprintf(f, "    \"nodes_per_token\": %.1f,\n", prof_per_graph(g_prof.tot_nodes));
    std::fprintf(f, "    \"wall_ms_per_token\": %.4f,\n", prof_per_graph(g_prof.tot_wall) / 1e6);
    std::fprintf(f, "    \"node_ms_per_token\": %.4f,\n", prof_ms(g_prof.tot_span));
    std::fprintf(f, "    \"thread0_ms_per_token\": %.4f,\n", prof_ms(g_prof.tot_t0));
    std::fprintf(f, "    \"sync_ms_per_token\": %.4f,\n", prof_ms(g_prof.tot_sync));
    std::fprintf(f, "    \"straggler_ms_per_token\": %.4f,\n", prof_ms(g_prof.tot_skew));
    std::fprintf(f, "    \"weight_gb_per_token\": %.4f,\n", prof_gb(g_prof.tot_wbytes));
    std::fprintf(f, "    \"traffic_gb_per_token\": %.4f,\n", prof_gb(g_prof.tot_tbytes));
    std::fprintf(f, "    \"achieved_gbps\": %.2f,\n", prof_gbps(g_prof.tot_wbytes, g_prof.tot_wall));
    std::fprintf(f, "    \"sync_share\": %.4f\n",
                 g_prof.tot_wall > 0 ? (double) g_prof.tot_sync / (double) g_prof.tot_wall : 0.0);
    std::fprintf(f, "  },\n");

    // per-graph wall (ms): the first entries are the warm-up graphs and are usually far slower
    std::fprintf(f, "  \"graph_wall_ms\": [");
    for (size_t i = 0; i < g_prof.series.size(); i++) {
        std::fprintf(f, "%s%.4f", i == 0 ? "" : ", ", (double) g_prof.series[i].second / 1e6);
    }
    std::fprintf(f, "],\n");

    prof_json_rows(f, "by_op_type_role", -1, 1);
    prof_json_rows(f, "by_op",          0, 0);
    prof_json_rows(f, "by_type",        1, 0);
    prof_json_rows(f, "by_role",        2, 0);

    std::fprintf(f, "  \"notes\": [\n");
    std::fprintf(f, "    \"wall = node span (slowest thread), sync = thread-0 gap to the next node "
                    "(barrier + idle), straggler = slowest thread - thread 0\",\n");
    std::fprintf(f, "    \"weight bytes = src0 bytes actually read: MUL_MAT src0, MUL_MAT_ID only the "
                    "active experts, GET_ROWS only the looked-up rows\",\n");
    std::fprintf(f, "    \"achieved_gbps is box-wide (all threads): dBytes/dWall, not per socket\"\n");
    std::fprintf(f, "  ]\n");
    std::fprintf(f, "}\n");
}

void prof_md_row(FILE * f, const prof_key & k) {
    std::fprintf(f, "| %s | %s | %s | %.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f |\n",
                 prof_op_name(k.op), prof_type_name(k.type), prof_role_name(k.role),
                 prof_per_graph(k.count), prof_ms(k.span_ns), prof_ms(k.sync_ns),
                 prof_ms(k.skew_ns), prof_ms(k.t0_ns), prof_mb(k.wbytes),
                 prof_gbps(k.wbytes, k.span_ns));
}

void prof_write_md(FILE * f) {
    const double wall = prof_per_graph(g_prof.tot_wall) / 1e6;
    const double sync = prof_ms(g_prof.tot_sync);
    std::fprintf(f, "# ggml-cpu op profile\n\n");
    std::fprintf(f, "- generated %s, %lld decode graphs (batch %d) recorded, %lld warm-up and "
                    "%lld other graphs skipped\n",
                 prof_utc_now().c_str(), (long long) g_prof.n_recorded, g_prof.n_batch,
                 (long long) g_prof.n_warmup, (long long) (g_prof.n_skipped + g_prof.n_dropped));
    std::fprintf(f, "- build: AVX%d (AVX2 %d, FMA %d, F16C %d, AVX-512 %d), OpenMP %d, %d threads, "
                    "barrier %s (%d group(s)), NUMA nodes %d, replicas %d%s\n",
                 ggml_cpu_has_avx() ? 1 : 0, (int) ggml_cpu_has_avx2(), (int) ggml_cpu_has_fma(),
                 (int) ggml_cpu_has_f16c(), (int) ggml_cpu_has_avx512(),
#if defined(_OPENMP)
                 1,
#else
                 0,
#endif
                 g_prof.cfg_threads,
                 g_prof.cfg_barrier == GGML_BARRIER_MODE_HIER ? "hier" : "flat",
                 g_prof.cfg_groups, g_prof.cfg_numa, g_prof.cfg_repl,
                 g_prof.cfg_repl_fake ? " (fake nodes)" : "");
    if (!g_prof.layouts.empty()) {
        std::fprintf(f, "- weight layouts: ");
        for (size_t i = 0; i < g_prof.layouts.size(); i++) {
            std::fprintf(f, "%s%s %s (%lld tensors)", i == 0 ? "" : ", ",
                         g_prof.layouts[i].name.c_str(),
                         prof_size_str(g_prof.layouts[i].bytes).c_str(),
                         (long long) g_prof.layouts[i].tensors);
        }
        std::fprintf(f, "\n");
    }
    if (!g_prof.layout_types.empty()) {
        std::fprintf(f, "- repacked weight types: ");
        for (size_t i = 0; i < g_prof.layout_types.size(); i++) {
            std::fprintf(f, "%s%s (%s)", i == 0 ? "" : ", ", g_prof.layout_types[i].name.c_str(),
                         prof_size_str(g_prof.layout_types[i].bytes).c_str());
        }
        std::fprintf(f, "\n");
    }
    std::fprintf(f, "- per token: **%.3f ms** wall = %.3f ms node spans + %.3f ms barrier/idle "
                    "(%.1f %%), %.3f ms straggler; %.1f nodes; %.3f GB weights read, %.1f GB/s "
                    "box-wide\n\n",
                 wall, prof_ms(g_prof.tot_span), sync,
                 wall > 0 ? 100.0 * sync / wall : 0.0, prof_ms(g_prof.tot_skew),
                 prof_per_graph(g_prof.tot_nodes), prof_gb(g_prof.tot_wbytes),
                 prof_gbps(g_prof.tot_wbytes, g_prof.tot_wall));

    std::vector<prof_key> rows = g_prof.keys;
    prof_sort_by_span_desc(rows);

    std::fprintf(f, "## By op, weight type and layer role (per token, top %d)\n\n",
                 (int) (rows.size() < 20 ? rows.size() : 20));
    std::fprintf(f, "| op | src0 | role | nodes | ms | sync | straggler | t0 work | MB read | GB/s |\n");
    std::fprintf(f, "|---|---|---|---|---|---|---|---|---|---|\n");
    for (size_t i = 0; i < rows.size() && i < 20; i++) {
        prof_md_row(f, rows[i]);
    }
    std::fprintf(f, "\n");

    std::vector<prof_key> roles = prof_aggregate(2);
    prof_sort_by_span_desc(roles);
    std::fprintf(f, "## By layer role\n\n");
    std::fprintf(f, "| role | nodes | ms | sync | straggler | t0 work | MB read | GB/s |\n");
    std::fprintf(f, "|---|---|---|---|---|---|---|---|\n");
    for (size_t i = 0; i < roles.size(); i++) {
        std::fprintf(f, "| %s | %.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f |\n",
                     prof_role_name(roles[i].role), prof_per_graph(roles[i].count),
                     prof_ms(roles[i].span_ns), prof_ms(roles[i].sync_ns),
                     prof_ms(roles[i].skew_ns), prof_ms(roles[i].t0_ns),
                     prof_mb(roles[i].wbytes), prof_gbps(roles[i].wbytes, roles[i].span_ns));
    }
    std::fprintf(f, "\n");

    std::vector<prof_key> ops = prof_aggregate(0);
    prof_sort_by_span_desc(ops);
    std::fprintf(f, "## By op (per token)\n\n");
    std::fprintf(f, "| op | nodes | ms | sync | straggler | t0 work | MB read | GB/s |\n");
    std::fprintf(f, "|---|---|---|---|---|---|---|---|\n");
    for (size_t i = 0; i < ops.size(); i++) {
        std::fprintf(f, "| %s | %.1f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f |\n",
                     prof_op_name(ops[i].op), prof_per_graph(ops[i].count),
                     prof_ms(ops[i].span_ns), prof_ms(ops[i].sync_ns), prof_ms(ops[i].skew_ns),
                     prof_ms(ops[i].t0_ns), prof_mb(ops[i].wbytes),
                     prof_gbps(ops[i].wbytes, ops[i].span_ns));
    }
    std::fprintf(f, "\n");

    std::vector<prof_key> types = prof_aggregate(1);
    prof_sort_by_span_desc(types);
    std::fprintf(f, "## By weight (src0) type\n\n");
    std::fprintf(f, "| src0 | nodes | ms | MB read | GB/s |\n");
    std::fprintf(f, "|---|---|---|---|---|\n");
    for (size_t i = 0; i < types.size(); i++) {
        std::fprintf(f, "| %s | %.1f | %.3f | %.3f | %.1f |\n",
                     prof_type_name(types[i].type), prof_per_graph(types[i].count),
                     prof_ms(types[i].span_ns), prof_mb(types[i].wbytes),
                     prof_gbps(types[i].wbytes, types[i].span_ns));
    }
    std::fprintf(f, "\n");
    std::fprintf(f, "Numbers are from the machine that produced this file; a dev host is a format "
                    "check only (D30). `sync` is the thread-0 gap to the next node (barrier + idle), "
                    "`straggler` is the slowest thread minus thread 0.\n");
}

void prof_write_files(void) {
    const char * p = ggml_cpu_prof_out_path();
    if (p == nullptr || g_prof.written) {
        return;
    }
    g_prof.written = true;

    std::string base(p);
    if (base.size() > 5 && base.compare(base.size() - 5, 5, ".json") == 0) {
        base = base.substr(0, base.size() - 5);
    }

    const std::string json_path = base + ".json";
    const std::string md_path   = base + ".md";

    FILE * fj = std::fopen(json_path.c_str(), "w");
    if (fj == nullptr) {
        std::fprintf(stderr, "ggml: op profile: cannot write %s\n", json_path.c_str());
        return;
    }
    prof_write_json(fj);
    std::fclose(fj);

    FILE * fm = std::fopen(md_path.c_str(), "w");
    if (fm != nullptr) {
        prof_write_md(fm);
        std::fclose(fm);
    }

    std::fprintf(stderr, "ggml: op profile -> %s (+ .md): %lld decode graphs, %.3f ms/token, "
                         "%.1f nodes/token\n",
                 json_path.c_str(), (long long) g_prof.n_recorded,
                 prof_per_graph(g_prof.tot_wall) / 1e6, prof_per_graph(g_prof.tot_nodes));
}

} // namespace

int ggml_cpu_prof_write(const char * path) {
    if (!g_prof.enabled || path == nullptr || *path == '\0' || g_prof.n_recorded <= 0) {
        return 1;
    }
    const std::string saved = g_prof.out_path;
    g_prof.out_path = path;
    prof_write_files();
    g_prof.out_path = saved;
    return 0;
}
