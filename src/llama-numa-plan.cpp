#include "llama-numa-plan.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>

//
// helpers
//

static bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

static bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

// "blk.12.ffn_gate_exps.weight" -> "blk.12"; anything else keeps its full name.
// Expert tensors of one layer share a group key so that the three projections of one expert are
// always placed together.
static std::string layer_key(const std::string & name) {
    if (starts_with(name, "blk.")) {
        const size_t dot = name.find('.', 4);
        if (dot != std::string::npos) {
            return name.substr(0, dot);
        }
    }
    return name;
}

static uint64_t sat_mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > UINT64_MAX / b) {
        return UINT64_MAX;
    }
    return a * b;
}

// part of a row split: node i of n gets base + 1 for the first (total % n) nodes
static uint64_t share_of(uint64_t total, int n, int i) {
    if (n <= 0) {
        return 0;
    }
    const uint64_t base = total / (uint64_t) n;
    const uint64_t rem  = total % (uint64_t) n;
    return base + ((uint64_t) i < rem ? 1 : 0);
}

static std::string fmt_bytes(uint64_t v) {
    char buf[64];
    const double g = 1024.0 * 1024.0 * 1024.0;
    if (v >= (uint64_t) g) {
        std::snprintf(buf, sizeof(buf), "%.1f GiB", (double) v / g);
    } else if (v >= 1024.0 * 1024.0) {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", (double) v / (1024.0 * 1024.0));
    } else if (v >= 1024) {
        std::snprintf(buf, sizeof(buf), "%.1f KiB", (double) v / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%" PRIu64 " B", v);
    }
    return buf;
}

static std::string fmt_pct(uint64_t num, uint64_t den) {
    char buf[32];
    if (den == 0) {
        std::snprintf(buf, sizeof(buf), "n/a");
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f%%", 100.0 * (double) num / (double) den);
    }
    return buf;
}

//
// classification
//

llama_numa_role llama_numa_classify(const char * name_c, const int64_t ne[4]) {
    if (name_c == nullptr) {
        return LLAMA_NUMA_ROLE_HOT;
    }
    const std::string name = name_c;

    // DSV4.1 Engram n-gram memory: one row-addressed table [ple_head_dim, n_rows] (256 B rows)
    if (name == "per_layer_token_embd.weight") {
        return LLAMA_NUMA_ROLE_ENGRAM_TABLE;
    }

    // routed expert groups: [n_embd, n_ff_exp, n_expert], one contiguous slice per expert.
    // "_chexps" (other architectures) is deliberately not matched; such tensors are replicated
    // and reported as a warning instead of being silently striped.
    if (ends_with(name, "_exps.weight") && ne != nullptr && ne[2] > 1) {
        return LLAMA_NUMA_ROLE_EXPERT;
    }

    return LLAMA_NUMA_ROLE_HOT;
}

const char * llama_numa_role_name(llama_numa_role role) {
    switch (role) {
        case LLAMA_NUMA_ROLE_HOT:          return "hot";
        case LLAMA_NUMA_ROLE_EXPERT:       return "expert";
        case LLAMA_NUMA_ROLE_ENGRAM_TABLE: return "engram-table";
        default:                           return "?";
    }
}

const char * llama_numa_placement_name(llama_numa_placement placement) {
    switch (placement) {
        case LLAMA_NUMA_PLACE_REPLICATE:     return "replicate";
        case LLAMA_NUMA_PLACE_SHARD_EXPERTS: return "shard-experts";
        case LLAMA_NUMA_PLACE_SHARD_ROWS:    return "shard-rows";
        case LLAMA_NUMA_PLACE_INTERLEAVE:    return "interleave";
        default:                             return "?";
    }
}

const char * llama_numa_routing_name(llama_numa_routing routing) {
    switch (routing) {
        case LLAMA_NUMA_ROUTE_OWNER:        return "owner";
        case LLAMA_NUMA_ROUTE_LEAST_LOADED: return "least-loaded";
        case LLAMA_NUMA_ROUTE_LOCAL_FIRST:  return "local-first";
        default:                            return "?";
    }
}

llama_numa_placement llama_numa_load_preference(const char * name_c, const int64_t ne[4]) {
    const std::string name = name_c ? name_c : "";
    const auto role = llama_numa_classify(name_c, ne);
    if (role == LLAMA_NUMA_ROLE_EXPERT) {
        return LLAMA_NUMA_PLACE_SHARD_ROWS;
    }
    if (role == LLAMA_NUMA_ROLE_ENGRAM_TABLE) {
        // task 076 (#57): row ranges bound per node, rows fetched by a thread of the owning node. x1 on one node does
        // not fit next to that node's model share (DSV4.1: 202.8 GB table), replicas are 4 x 202.8 GB.
        return LLAMA_NUMA_PLACE_SHARD_ROWS;
    }
    if (name == "output.weight") {
        return LLAMA_NUMA_PLACE_SHARD_ROWS;
    }
    if (name == "token_embd.weight") {
        return LLAMA_NUMA_PLACE_INTERLEAVE;
    }
    return LLAMA_NUMA_PLACE_REPLICATE;
}

llama_numa_load_class llama_numa_load_class_of(const char * name_c, const int64_t ne[4]) {
    switch (llama_numa_classify(name_c, ne)) {
        case LLAMA_NUMA_ROLE_EXPERT:       return LLAMA_NUMA_LOAD_EXPERTS;
        case LLAMA_NUMA_ROLE_ENGRAM_TABLE: return LLAMA_NUMA_LOAD_ENGRAM;
        default: break;
    }
    if (name_c && std::strcmp(name_c, "output.weight") == 0) {
        return LLAMA_NUMA_LOAD_HEAD;
    }
    return llama_numa_load_preference(name_c, ne) == LLAMA_NUMA_PLACE_INTERLEAVE ? LLAMA_NUMA_LOAD_LOOKUP :
                                                                                  LLAMA_NUMA_LOAD_DENSE;
}

const char * llama_numa_load_class_name(llama_numa_load_class cls) {
    switch (cls) {
        case LLAMA_NUMA_LOAD_DENSE:   return "dense";
        case LLAMA_NUMA_LOAD_EXPERTS: return "experts";
        case LLAMA_NUMA_LOAD_ENGRAM:  return "engram-rows";
        case LLAMA_NUMA_LOAD_LOOKUP:  return "lookup";
        case LLAMA_NUMA_LOAD_HEAD:    return "head";
        default:                      return "?";
    }
}

llama_numa_load_budget llama_numa_load_check(
        const std::vector<llama_numa_profile_node> & nodes,
        const std::vector<llama_numa_load_item> & items,
        uint64_t kv_reserve_per_node,
        const std::vector<uint64_t> & target_remaining) {
    llama_numa_load_budget out;
    const size_t n = nodes.size();
    if (n == 0 || (!target_remaining.empty() && target_remaining.size() != n)) {
        return out;
    }
    out.available.resize(n);
    out.budget.resize(n);
    out.used.resize(n);
    out.by_placement.assign(LLAMA_NUMA_PLACE_COUNT, std::vector<uint64_t>(n));
    out.by_class.assign(LLAMA_NUMA_LOAD_CLASS_COUNT, std::vector<uint64_t>(n));
    out.kv_per_node = kv_reserve_per_node;
    const auto add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
    for (size_t i = 0; i < n; ++i) {
        // D20: leave 5% of available memory, and the caller's KV reserve.
        const uint64_t free = nodes[i].mem_bytes;
        const uint64_t margin = free / 20 + (free % 20 != 0);
        // Live free RAM already reflects resident pages. Independently enforce the remaining
        // capacity of the original target plan (also meaningful with a fixed profile or dry run).
        out.available[i] = target_remaining.empty() ? free - margin : std::min(free - margin, target_remaining[i]);
        out.budget[i] = out.available[i] - std::min(out.available[i], kv_reserve_per_node);
    }
    for (const auto & item : items) {
        if (item.node_bytes.size() != n || item.placement < 0 || item.placement >= LLAMA_NUMA_PLACE_COUNT ||
                item.cls < 0 || item.cls >= LLAMA_NUMA_LOAD_CLASS_COUNT) {
            return out;
        }
        for (size_t i = 0; i < n; ++i) {
            out.used[i] = add(out.used[i], item.node_bytes[i]);
            auto & bytes = out.by_placement[item.placement][i];
            bytes = add(bytes, item.node_bytes[i]);
            auto & class_bytes = out.by_class[item.cls][i];
            class_bytes = add(class_bytes, item.node_bytes[i]);
        }
    }
    out.feasible = true;
    for (size_t i = 0; i < n; ++i) {
        if (out.used[i] > out.budget[i] || kv_reserve_per_node > out.available[i]) {
            out.feasible = false;
        }
    }
    return out;
}

std::string llama_numa_load_summary(const std::vector<llama_numa_profile_node> & nodes,
        const llama_numa_load_budget & budget) {
    std::ostringstream out;
    out << "NUMA load plan (bytes; budget after 5% margin and the KV copy on each node)\n";
    for (size_t i = 0; i < nodes.size(); ++i) {
        out << "  node " << nodes[i].id << ": free=" << nodes[i].mem_bytes
            << " budget=" << budget.budget[i] << " planned=" << budget.used[i];
        for (int p = 0; p < LLAMA_NUMA_PLACE_COUNT; ++p) {
            out << " " << llama_numa_placement_name(static_cast<llama_numa_placement>(p)) << "=" << budget.by_placement[p][i];
        }
        for (int c = 0; c < LLAMA_NUMA_LOAD_CLASS_COUNT; ++c) {
            out << " " << llama_numa_load_class_name(static_cast<llama_numa_load_class>(c)) << "=" << budget.by_class[c][i];
        }
        out << " kv=" << budget.kv_per_node << "\n";
    }
    out << (budget.feasible ? "  fits" : "  DOES NOT FIT") << "\n";
    return out.str();
}

//
// expert groups
//

struct expert_group {
    std::string           key;
    std::vector<int>      tensor_idx;
    uint32_t              n_experts = 0;
    uint32_t              top_k     = 0;
    std::vector<uint64_t> expert_bytes;
    std::vector<double>   prob;
    uint64_t              n_embd = 0;   // activation width for the cross-node model
    uint64_t              bytes  = 0;   // one copy of the group's tensors
};

//
// expert holder design (task 024)
//
// Expert `e` lives on the cyclic holder set { (e + shift + j) mod N : j < r }. This is the placement
// rule of tools/costmodel.py v2 (`holder_sets`: primary `e % nodes`, replicas round-robin), only
// rotated by a whole-model `shift` the planner uses to keep every node inside its budget; a global
// rotation does not change E[max] under uniform routing. Rationale (docs/research/numa-plan.md):
//  - every node holds exactly r * E / N experts, so the expected bytes/token are equal on all nodes
//    and every policy sees the same load on every node (vertex-transitive design);
//  - the sharing graph is the 4-cycle, so a pair of holders is always 1 QPI hop apart on the target
//    (the diagonal socket pair is 2 hops, distance 30 vs 20 in the profile);
//  - it is the cost model's placement, so the plan and the TG model agree exactly on E[max];
//  - deterministic and independent of the tensor order.

static inline int expert_holder_node(int expert, int n_nodes, int shift, int j) {
    return (expert + shift + j) % n_nodes;
}

struct expert_layout {
    uint32_t              copies = 1;
    uint32_t              shift  = 0;
    std::vector<int32_t>  owner;    // [n_experts] primary holder
    std::vector<int32_t>  holders;  // [n_experts * copies] holders, primary first
    std::vector<uint64_t> node_add; // [n_nodes] capacity bytes
};

static void expert_layout_build(const expert_group & g, int n_nodes, uint32_t copies, uint32_t shift,
        expert_layout & out) {
    const int ne = (int) g.n_experts;
    const int r  = (int) copies;
    out = expert_layout();
    out.copies = copies;
    out.shift  = shift;
    out.owner.assign((size_t) ne, 0);
    out.holders.assign((size_t) ne * (size_t) r, 0);
    out.node_add.assign((size_t) n_nodes, 0);
    for (int e = 0; e < ne; ++e) {
        out.owner[e] = expert_holder_node(e, n_nodes, (int) shift, 0);
        for (int j = 0; j < r; ++j) {
            const int node = expert_holder_node(e, n_nodes, (int) shift, j);
            out.holders[(size_t) e * (size_t) r + (size_t) j] = node;
            out.node_add[node] += g.expert_bytes[e];
        }
    }
}

// r = 1 layout from an explicit owner list (the v1 placement, and the degrade path)
static void expert_layout_from_owner(const expert_group & g, const std::vector<int32_t> & owner,
        int n_nodes, expert_layout & out) {
    out = expert_layout();
    out.copies = 1;
    out.owner    = owner;
    out.holders  = owner;
    out.node_add.assign((size_t) n_nodes, 0);
    for (size_t e = 0; e < owner.size(); ++e) {
        out.node_add[owner[e]] += g.expert_bytes[e];
    }
}

// expected bytes/token contributed to each node by one group under a layout: expert e is read by
// one of its holders (1/r of its expected traffic each; exact for expected values because the
// design is vertex-transitive and the routing policies are symmetric)
static void expert_layout_load(const expert_group & g, const expert_layout & l, int n_nodes,
        std::vector<uint64_t> & load_add) {
    const int ne = (int) g.n_experts;
    const int r  = (int) (l.copies > 0 ? l.copies : 1);
    load_add.assign((size_t) n_nodes, 0);
    for (int e = 0; e < ne; ++e) {
        const double own = (double) g.expert_bytes[e] * g.prob[e] / (double) r;
        for (int j = 0; j < r; ++j) {
            load_add[l.holders[(size_t) e * (size_t) r + (size_t) j]] += (uint64_t) std::llround(own);
        }
    }
}

//
// E[max] per layer (same math as tools/costmodel.py v2)
//

struct emax_result {
    double      emax       = 0.0;
    uint64_t    emax_bytes = 0;
    std::string method     = "unavailable";
};

struct emax_enum {
    int n_nodes = 0;
    int top_k   = 0;
    int n_experts = 0;
    llama_numa_routing routing = LLAMA_NUMA_ROUTE_LEAST_LOADED;
    std::vector<int>                 counts;   // experts per holder class
    std::vector<std::vector<int32_t> > holders; // class -> holder nodes
    std::vector<int>                 loads;
    double acc = 0.0;
};

static int emax_pick_node(const emax_enum & e, int cls, int home) {
    const std::vector<int32_t> & h = e.holders[(size_t) cls];
    if (e.routing == LLAMA_NUMA_ROUTE_OWNER) {
        return h[0];
    }
    if (e.routing == LLAMA_NUMA_ROUTE_LOCAL_FIRST) {
        for (size_t j = 0; j < h.size(); ++j) {
            if ((int) h[j] == home) {
                return home;
            }
        }
        return h[0];
    }
    int best = h[0];
    int best_load = e.loads[(size_t) best];
    for (size_t j = 1; j < h.size(); ++j) {
        if (e.loads[(size_t) h[j]] < best_load) {
            best = h[j];
            best_load = e.loads[(size_t) best];
        }
    }
    return best;
}

static void emax_walk(emax_enum & e, int drawn, std::vector<int> & used, double prob, int home) {
    if (drawn == e.top_k) {
        int m = 0;
        for (int i = 0; i < e.n_nodes; ++i) {
            if (e.loads[(size_t) i] > m) {
                m = e.loads[(size_t) i];
            }
        }
        e.acc += prob * (double) m;
        return;
    }
    const double denom = (double) (e.n_experts - drawn);
    for (int c = 0; c < (int) e.counts.size(); ++c) {
        const int avail = e.counts[(size_t) c] - used[(size_t) c];
        if (avail <= 0) {
            continue;
        }
        const int node = emax_pick_node(e, c, home);
        used[(size_t) c] += 1;
        e.loads[(size_t) node] += 1;
        emax_walk(e, drawn + 1, used, prob * (double) avail / denom, home);
        e.loads[(size_t) node] -= 1;
        used[(size_t) c] -= 1;
    }
}

// E[max # active experts of one layer on one node] under uniform top-k routing: enumerate every
// holder-class sequence (N^top_k of them, 4^8 = 65 536 for the target) with its exact
// hypergeometric probability, replay the policy, average the largest per-node count. `owner` only
// depends on the count vector, so the sequence form gives the same expectation as costmodel's
// count-vector DP; `local-first` is averaged over the token's home node, all four being equally
// likely. `copies == 1` routes every expert to its only holder for every policy.
static emax_result compute_emax(const expert_group & g, const expert_layout & l, int n_nodes,
        llama_numa_routing routing, std::map<std::string, emax_result> & cache) {
    emax_result out;
    const int ne = (int) g.n_experts;
    const int k  = (int) g.top_k;
    const int r  = (int) (l.copies > 0 ? l.copies : 1);
    const uint64_t per_expert = ne > 0 ? g.bytes / (uint64_t) ne : 0;

    if (k <= 0 || n_nodes <= 1) {
        out.emax = (double) k;
        out.method = "row-split";
        out.emax_bytes = (uint64_t) std::llround((double) out.emax * (double) per_expert);
        return out;
    }

    // holder classes: the multiset of holder tuples, in a deterministic order
    std::map<std::vector<int32_t>, int> classes;
    for (int e = 0; e < ne; ++e) {
        std::vector<int32_t> h(l.holders.begin() + (size_t) e * (size_t) r,
                               l.holders.begin() + (size_t) (e + 1) * (size_t) r);
        classes[h] += 1;
    }

    const llama_numa_routing eff = (r == 1) ? LLAMA_NUMA_ROUTE_OWNER : routing;

    std::string key = std::to_string(n_nodes) + "k" + std::to_string(k) + "p" + std::to_string((int) eff);
    for (std::map<std::vector<int32_t>, int>::const_iterator it = classes.begin(); it != classes.end(); ++it) {
        key += "|";
        for (size_t j = 0; j < it->first.size(); ++j) {
            key += std::to_string(it->first[j]);
            key += ",";
        }
        key += ":" + std::to_string(it->second);
    }
    std::map<std::string, emax_result>::const_iterator hit = cache.find(key);
    if (hit != cache.end()) {
        out = hit->second;
        out.emax_bytes = (uint64_t) std::llround(out.emax * (double) per_expert);
        return out;
    }

    // r == N + least-loaded: every node holds every expert, so the natural implementation splits
    // each active expert's rows and the busiest node does top_k / N experts' worth of work
    if (r == n_nodes && eff == LLAMA_NUMA_ROUTE_LEAST_LOADED) {
        out.emax   = (double) k / (double) n_nodes;
        out.method = "row-split";
        out.emax_bytes = (uint64_t) std::llround(out.emax * (double) per_expert);
        cache[key] = out;
        return out;
    }

    double n_seq = 1.0;
    for (int j = 0; j < k; ++j) {
        n_seq *= (double) n_nodes;
    }
    if (n_seq > 2.0e6) {
        out.emax   = 0.0;
        out.method = "unavailable";
        out.emax_bytes = 0;
        return out;
    }

    emax_enum e;
    e.n_nodes   = n_nodes;
    e.top_k     = k;
    e.n_experts = ne;
    e.routing   = eff;
    e.loads.assign((size_t) n_nodes, 0);
    for (std::map<std::vector<int32_t>, int>::const_iterator it = classes.begin(); it != classes.end(); ++it) {
        e.holders.push_back(it->first);
        e.counts.push_back(it->second);
    }
    std::vector<int> used(e.counts.size(), 0);
    const int n_homes = eff == LLAMA_NUMA_ROUTE_LOCAL_FIRST ? n_nodes : 1;
    for (int home = 0; home < n_homes; ++home) {
        e.acc = 0.0;
        emax_walk(e, 0, used, 1.0 / (double) n_homes, home);
        out.emax += e.acc;
    }
    out.method = eff == LLAMA_NUMA_ROUTE_OWNER ? "exact-owner" : "exact-sequence";
    out.emax_bytes = (uint64_t) std::llround(out.emax * (double) per_expert);
    cache[key] = out;
    return out;
}

// one group per MoE layer: the three projections of an expert always travel together
static std::vector<expert_group> build_expert_groups(
        const std::vector<llama_numa_tensor> &       tensors,
        const std::vector<llama_numa_plan_item> &    items,
        const std::vector<size_t> &                  expert_order) {
    std::map<std::string, expert_group> groups;
    for (size_t k = 0; k < expert_order.size(); ++k) {
        const size_t t = expert_order[k];
        const llama_numa_tensor & in = tensors[t];
        char key[512];
        std::snprintf(key, sizeof(key), "%s#%u#%u", layer_key(in.name).c_str(),
                (unsigned) items[t].n_experts, (unsigned) items[t].top_k);
        expert_group & g = groups[key];
        g.key = key;
        g.tensor_idx.push_back((int) t);
        g.n_experts = items[t].n_experts;
        g.top_k     = items[t].top_k;
        g.bytes    += items[t].bytes;
        if (in.ne[0] > 0) {
            g.n_embd = std::max<uint64_t>(g.n_embd, (uint64_t) in.ne[0]);
        }
    }

    std::vector<expert_group> out;
    for (std::map<std::string, expert_group>::iterator git = groups.begin(); git != groups.end(); ++git) {
        expert_group & g = git->second;
        const int ne = (int) g.n_experts;
        g.expert_bytes.assign((size_t) ne, 0);
        for (size_t k = 0; k < g.tensor_idx.size(); ++k) {
            const llama_numa_plan_item & it = items[g.tensor_idx[k]];
            const uint64_t base = it.bytes / (uint64_t) ne;
            const uint64_t rem  = it.bytes % (uint64_t) ne;
            for (int e = 0; e < ne; ++e) {
                g.expert_bytes[e] += base + ((uint64_t) e < rem ? 1 : 0);
            }
        }
        // routing prior: measured probabilities when given, uniform top_k / n_experts otherwise
        g.prob.assign((size_t) ne, (double) g.top_k / (double) ne);
        for (size_t k = 0; k < g.tensor_idx.size(); ++k) {
            const std::vector<float> & p = tensors[g.tensor_idx[k]].expert_prob;
            if (p.size() == (size_t) ne) {
                for (int e = 0; e < ne; ++e) {
                    g.prob[e] = p[e];
                }
                break;
            }
        }
        out.push_back(g);
    }
    return out;
}

// v1 assignment (task 010): longest-processing-time first by expected bytes per token, ties by
// expert index; least expected load wins, capacity is a hard filter, capacity used and then node
// index break the load ties (so a degenerate prior cannot pile everything onto one node).
static void assign_experts_lpt(
        const expert_group &                g,
        int                                 n_nodes,
        const std::vector<uint64_t> &       budget,
        const std::vector<uint64_t> &       used,
        const std::vector<uint64_t> &       load,
        expert_layout &                     out,
        std::vector<uint64_t> &             loaded,
        int &                               unplaced,
        uint64_t &                          overflow) {
    const int ne = (int) g.n_experts;

    std::vector<int> order((size_t) ne);
    for (int e = 0; e < ne; ++e) {
        order[e] = e;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const double ea = (double) g.expert_bytes[a] * g.prob[a];
        const double eb = (double) g.expert_bytes[b] * g.prob[b];
        if (ea != eb) {
            return ea > eb;
        }
        return a < b;
    });

    std::vector<uint64_t> trial_used = used;
    std::vector<uint64_t> trial_load = load;
    std::vector<int32_t>  owners((size_t) ne, -1);

    unplaced = 0;
    overflow = 0;
    for (int k = 0; k < ne; ++k) {
        const int e = order[k];
        int best = -1;
        for (int i = 0; i < n_nodes; ++i) {
            if (trial_used[i] + g.expert_bytes[e] > budget[i]) {
                continue;
            }
            if (best < 0) {
                best = i;
                continue;
            }
            const bool take = trial_load[i] < trial_load[best] ||
                    (trial_load[i] == trial_load[best] &&
                     (trial_used[i] < trial_used[best] ||
                      (trial_used[i] == trial_used[best] && i < best)));
            if (take) {
                best = i;
            }
        }
        if (best < 0) {
            ++unplaced;
            overflow += g.expert_bytes[e];
            continue;
        }
        owners[e] = best;
        trial_used[best] += g.expert_bytes[e];
        trial_load[best] += (uint64_t) std::llround((double) g.expert_bytes[e] * g.prob[e]);
    }

    out = expert_layout();
    out.copies = 1;
    out.owner    = owners;
    out.holders  = owners;
    out.node_add.assign((size_t) n_nodes, 0);
    loaded.assign((size_t) n_nodes, 0);
    for (int i = 0; i < n_nodes; ++i) {
        out.node_add[i] = trial_used[i] - used[i];
        loaded[i]       = trial_load[i] - load[i];
    }
}

//
// planner
//

bool llama_numa_plan_compute(
        const std::vector<llama_numa_profile_node> & nodes,
        const std::vector<std::vector<int32_t> > &   distance,
        const std::vector<llama_numa_tensor> &       tensors,
        const llama_numa_plan_params &               params,
        llama_numa_plan &                            out,
        std::string &                                err) {
    out = llama_numa_plan();
    err.clear();

    const int n_nodes = (int) nodes.size();
    if (n_nodes <= 0) {
        err = "numa-plan: the profile has no NUMA nodes";
        return false;
    }
    if (tensors.empty()) {
        err = "numa-plan: the model has no tensors";
        return false;
    }
    if (!(params.budget_frac > 0.0 && params.budget_frac <= 1.0)) {
        err = "numa-plan: budget_frac must be in (0, 1]";
        return false;
    }

    out.n_nodes      = n_nodes;
    out.model_arch   = params.model_arch;
    out.model_label  = params.model_label;
    out.budget_frac  = params.budget_frac;
    out.headroom_bytes = params.headroom_bytes;
    out.n_ctx        = params.n_ctx;
    out.routing      = params.routing;
    out.expert_replicas_requested = params.expert_replicas == 0 ? 1u : params.expert_replicas;
    for (int i = 0; i < n_nodes; ++i) {
        out.node_ids.push_back(nodes[i].id);
        out.node_mem_bytes.push_back(nodes[i].mem_bytes);
    }
    if ((int) distance.size() == n_nodes) {
        for (int i = 0; i < n_nodes; ++i) {
            if ((int) distance[i].size() != n_nodes) {
                out.warnings.push_back("profile distance matrix is not square, ignored");
                out.distance.clear();
                break;
            }
            out.distance.push_back(distance[i]);
        }
    } else if (!distance.empty()) {
        out.warnings.push_back("profile distance matrix size does not match the node count, ignored");
    }

    // ---- budget ---------------------------------------------------------------------------------
    // D20: budget_frac of RAM, minus the KV cache of every node that keeps a full copy of the
    // attention state, minus an explicit headroom.
    const uint64_t kv_total = sat_mul(params.kv_bytes_per_token,
            params.n_ctx > 0 ? (uint64_t) params.n_ctx : 0);
    const uint64_t kv_node  = params.kv_replicated
            ? kv_total
            : (kv_total + (uint64_t) n_nodes - 1) / (uint64_t) n_nodes;
    out.kv_bytes_per_node = kv_node;

    std::vector<uint64_t> budget((size_t) n_nodes, 0);
    for (int i = 0; i < n_nodes; ++i) {
        const uint64_t raw = (uint64_t) ((double) nodes[i].mem_bytes * params.budget_frac);
        const uint64_t sub = kv_node > UINT64_MAX - params.headroom_bytes
                ? UINT64_MAX
                : kv_node + params.headroom_bytes;
        if (raw > sub) {
            budget[i] = raw - sub;
        } else {
            budget[i] = 0;
            out.warnings.push_back("node " + std::to_string(nodes[i].id) +
                    ": KV reservation and headroom exceed the RAM budget");
        }
        out.node_budget_bytes.push_back(budget[i]);
        if (nodes[i].mem_bytes == 0) {
            out.warnings.push_back("node " + std::to_string(nodes[i].id) + ": mem_bytes is 0");
        }
    }
    if (params.budget_frac * 100.0 < 90.0) {
        out.warnings.push_back("budget_frac below 90 %: the model may not fit although it could");
    }

    // ---- per-tensor roles -----------------------------------------------------------------------
    std::vector<llama_numa_plan_item> items(tensors.size());
    uint64_t model_bytes = 0;
    for (size_t t = 0; t < tensors.size(); ++t) {
        const llama_numa_tensor & in = tensors[t];
        llama_numa_plan_item & it = items[t];

        it.name  = in.name;
        it.bytes = in.bytes;
        it.role  = in.role_override >= 0 && in.role_override < LLAMA_NUMA_ROLE_COUNT
                ? (llama_numa_role) in.role_override
                : llama_numa_classify(in.name.c_str(), in.ne);
        it.node_bytes.assign((size_t) n_nodes, 0);
        it.node_tg_bytes.assign((size_t) n_nodes, 0);

        if (it.role == LLAMA_NUMA_ROLE_EXPERT) {
            it.n_experts = in.n_experts > 0 ? in.n_experts : (in.ne[2] > 0 ? (uint32_t) in.ne[2] : 0);
            it.top_k     = in.top_k;
            if (it.n_experts <= 1) {
                out.warnings.push_back(it.name + ": expert tensor without a usable expert count, replicated");
                it.role = LLAMA_NUMA_ROLE_HOT;
            } else if (it.bytes % it.n_experts != 0) {
                out.warnings.push_back(it.name + ": " + std::to_string(it.bytes) + " bytes is not a multiple of " +
                        std::to_string(it.n_experts) + " experts, per-expert sizes rounded up");
            }
            if (it.top_k == 0) {
                it.top_k = 1;
                out.warnings.push_back(it.name + ": top_k unknown, assuming 1 expert per token");
            }
        }
        if (it.role == LLAMA_NUMA_ROLE_ENGRAM_TABLE) {
            it.n_rows_of_table = in.rows;
            it.row_bytes       = in.row_bytes;
            if (it.n_rows_of_table == 0 || it.row_bytes == 0) {
                out.warnings.push_back(it.name + ": row/row_bytes missing, table cannot be row-sharded");
                it.role = LLAMA_NUMA_ROLE_HOT;
            }
        }
        if (it.role == LLAMA_NUMA_ROLE_HOT && in.ne[2] > 1 && in.name.find("exp") != std::string::npos) {
            out.warnings.push_back(it.name + ": expert-like 3-D tensor not sharded (unknown naming), replicated");
        }
        if (it.role == LLAMA_NUMA_ROLE_HOT && in.name.find("token_embd") != std::string::npos &&
                in.name.find("per_layer") == std::string::npos) {
            it.lookup = true;
        }
        model_bytes += it.bytes;
    }
    out.model_bytes = model_bytes;

    std::vector<uint64_t> used((size_t) n_nodes, 0);
    // expected expert bytes per token, per node (rounded to bytes so that ties are exact)
    std::vector<uint64_t> expert_load((size_t) n_nodes, 0);

    const auto fits_all = [&](uint64_t add) {
        for (int i = 0; i < n_nodes; ++i) {
            if (used[i] + add > budget[i]) {
                return false;
            }
        }
        return true;
    };
    const auto replicate_item = [&](llama_numa_plan_item & it) {
        it.placement = LLAMA_NUMA_PLACE_REPLICATE;
        it.copies    = (uint32_t) n_nodes;
        for (int i = 0; i < n_nodes; ++i) {
            it.node_bytes[i] = it.bytes;
            used[i] += it.bytes;
        }
    };
    const auto interleave_item = [&](llama_numa_plan_item & it, const char * why) {
        it.placement = LLAMA_NUMA_PLACE_INTERLEAVE;
        it.copies    = 1;
        for (int i = 0; i < n_nodes; ++i) {
            it.node_bytes[i] = share_of(it.bytes, n_nodes, i);
            used[i] += it.node_bytes[i];
        }
        it.note = why;
    };

    // ---- phase 1: everything replicated if it fits (spec default) --------------------------------
    bool all_replicated = false;
    if (params.preference == LLAMA_NUMA_PREFER_REPLICATE) {
        uint64_t min_budget = budget[0];
        for (int i = 1; i < n_nodes; ++i) {
            min_budget = std::min(min_budget, budget[i]);
        }
        if (model_bytes <= min_budget) {
            for (size_t t = 0; t < items.size(); ++t) {
                replicate_item(items[t]);
            }
            all_replicated = true;
            out.notes.push_back("every tensor fits replicated: " + std::to_string(n_nodes) +
                    " copies of " + fmt_bytes(model_bytes) + " per node, no weight bytes cross QPI");
        }
    }

    // ---- phase 2: hot tensors first, largest first ----------------------------------------------
    std::vector<size_t> hot_order;
    std::vector<size_t> expert_order;
    std::vector<size_t> engram_order;
    for (size_t t = 0; t < items.size(); ++t) {
        switch (items[t].role) {
            case LLAMA_NUMA_ROLE_HOT:          hot_order.push_back(t);    break;
            case LLAMA_NUMA_ROLE_EXPERT:       expert_order.push_back(t); break;
            case LLAMA_NUMA_ROLE_ENGRAM_TABLE: engram_order.push_back(t); break;
            default: break;
        }
    }
    std::stable_sort(hot_order.begin(), hot_order.end(), [&](size_t a, size_t b) {
        if (items[a].bytes != items[b].bytes) {
            return items[a].bytes > items[b].bytes;
        }
        return items[a].name < items[b].name;
    });

    if (!all_replicated) {
        for (size_t k = 0; k < hot_order.size(); ++k) {
            llama_numa_plan_item & it = items[hot_order[k]];
            if (fits_all(it.bytes)) {
                replicate_item(it);
            } else if (fits_all(share_of(it.bytes, n_nodes, n_nodes - 1))) {
                interleave_item(it, "does not fit replicated: rows striped over all nodes");
                out.warnings.push_back(it.name + ": interleaved although every token touches it "
                        "(no room for " + std::to_string(n_nodes) + " copies)");
            } else {
                interleave_item(it, "does not fit at all: rows striped over all nodes");
                out.warnings.push_back(it.name + ": does not fit the budget even interleaved");
            }
        }

        // ---- Engram table: replicate if it fits, else shard by rows ------------------------------
        // Placed after the r = 1 expert baseline and before the replication upgrade: exactly the v1
        // order, so --expert-replicas 1 reproduces the task-010 plan; the leftover budget (after the
        // table) is what the r > 1 upgrade may use, i.e. r fits "after dense replication and the
        // Engram table" (task 024).
        const auto place_engram_tables = [&]() {
            for (size_t k = 0; k < engram_order.size(); ++k) {
                llama_numa_plan_item & it = items[engram_order[k]];
                if (fits_all(it.bytes)) {
                    replicate_item(it);
                    it.note = "engram table replicated: the " + std::to_string(params.engram_rows_per_token) +
                            " random rows a token reads stay node-local";
                } else if (fits_all(share_of(it.bytes, n_nodes, n_nodes - 1))) {
                    it.placement = LLAMA_NUMA_PLACE_SHARD_ROWS;
                    it.copies    = 1;
                    const uint64_t base = it.n_rows_of_table / (uint64_t) n_nodes;
                    const uint64_t rem  = it.n_rows_of_table % (uint64_t) n_nodes;
                    uint64_t row0 = 0;
                    for (int i = 0; i < n_nodes; ++i) {
                        const uint64_t nr = base + ((uint64_t) i < rem ? 1 : 0);
                        it.first_row.push_back(row0);
                        it.n_rows.push_back(nr);
                        it.node_bytes[i] = nr * it.row_bytes;
                        used[i] += it.node_bytes[i];
                        row0 += nr;
                    }
                    it.note = "engram table row-sharded: " + std::to_string(params.engram_rows_per_token) +
                            " random " + std::to_string(it.row_bytes) + " B rows per token, about " +
                            std::to_string((n_nodes - 1) * 100 / n_nodes) +
                            " % of them are remote QPI reads (latency, not bandwidth, bound)";
                    out.notes.push_back(it.note);
                } else {
                    interleave_item(it, "engram table does not fit row-sharded: rows striped over all nodes");
                    out.warnings.push_back(it.name + ": does not fit the budget even row-sharded");
                }
            }
        };

        const uint32_t r_requested = params.expert_replicas == 0 ? 1u : params.expert_replicas;
        const uint32_t r_max = std::min<uint32_t>(r_requested, (uint32_t) n_nodes);
        const bool     replicate_experts = r_max > 1;

        // ---- phase 3: routed experts, balanced by expected bytes per token ----------------------
        std::vector<expert_group> groups = build_expert_groups(tensors, items, expert_order);

        struct group_state {
            expert_layout layout;
            bool          placed = false;   // false => interleaved
        };
        std::vector<group_state> gs(groups.size());

        // baseline: the v1 placement (one holder per expert, LPT by expected bytes per token).
        // A group that cannot be placed at all is interleaved, exactly as in v1.
        for (size_t k = 0; k < groups.size(); ++k) {
            const expert_group & g = groups[k];
            int      unplaced = 0;
            uint64_t overflow = 0;
            std::vector<uint64_t> loaded;
            expert_layout l;
            assign_experts_lpt(g, n_nodes, budget, used, expert_load, l, loaded, unplaced, overflow);
            if (unplaced == 0) {
                gs[k].layout = l;
                gs[k].placed = true;
                for (int i = 0; i < n_nodes; ++i) {
                    used[i]        += l.node_add[i];
                    expert_load[i] += loaded[i];
                }
            } else {
                // last resort: the whole group is striped, no expert stays on a single node
                for (size_t t = 0; t < g.tensor_idx.size(); ++t) {
                    interleave_item(items[g.tensor_idx[t]],
                            "expert group does not fit sharded: rows striped over all nodes");
                }
                out.warnings.push_back(g.key + ": " + std::to_string(unplaced) + " of " +
                        std::to_string((int) g.n_experts) +
                        " experts do not fit on any node (" + fmt_bytes(overflow) +
                        "): group interleaved, one expert no longer lives on one node");
            }
        }

        // ---- phase 4: Engram table (v1 rule, before the replication upgrade) ---------------------
        place_engram_tables();

        // ---- phase 3b: replicate experts x r (largest layers first) -----------------------------
        if (replicate_experts) {
            // global r*: the largest r <= --expert-replicas that fits EVERY layer at once, with the
            // dense part, the Engram table and the r = 1 baseline already placed. When no r >= 2
            // does, the per-layer pass below still upgrades as many layers as fit (largest first),
            // which is the r = 2 -> r = 1 degrade of the spec.
            uint32_t r_star = r_max;
            {
                std::vector<uint64_t> base((size_t) n_nodes, 0);
                for (size_t k = 0; k < groups.size(); ++k) {
                    if (!gs[k].placed) {
                        continue;
                    }
                    for (int i = 0; i < n_nodes; ++i) {
                        base[i] += gs[k].layout.node_add[i];
                    }
                }
                for (uint32_t r = r_max; r >= 2; --r) {
                    std::vector<uint64_t> add((size_t) n_nodes, 0);
                    for (size_t k = 0; k < groups.size(); ++k) {
                        if (!gs[k].placed) {
                            continue;
                        }
                        expert_layout cand;
                        expert_layout_build(groups[k], n_nodes, r, 0, cand);
                        for (int i = 0; i < n_nodes; ++i) {
                            add[i] += cand.node_add[i];
                        }
                    }
                    bool ok = true;
                    for (int i = 0; i < n_nodes; ++i) {
                        if (used[i] - base[i] + add[i] > budget[i]) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        r_star = r;
                        break;
                    }
                }
            }
            std::vector<size_t> up(groups.size());
            for (size_t k = 0; k < groups.size(); ++k) {
                up[k] = k;
            }
            std::stable_sort(up.begin(), up.end(), [&](size_t a, size_t b) {
                if (groups[a].bytes != groups[b].bytes) {
                    return groups[a].bytes > groups[b].bytes;
                }
                return groups[a].key < groups[b].key;
            });
            uint32_t degraded = 0;
            for (size_t ui = 0; ui < up.size(); ++ui) {
                const size_t k = up[ui];
                if (!gs[k].placed) {
                    continue;
                }
                const expert_group & g   = groups[k];
                const expert_layout & cur = gs[k].layout;
                std::vector<uint64_t> load_cur;
                expert_layout_load(g, cur, n_nodes, load_cur);
                bool done = false;
                for (uint32_t r = r_star; r > cur.copies && !done; --r) {
                    // largest r first; among its cyclic shifts keep the one with the smallest worst
                    // fill (ties: smallest shift). A global rotation does not change E[max].
                    const uint32_t shifts = r == (uint32_t) n_nodes ? 1u : (uint32_t) n_nodes;
                    bool   found  = false;
                    double best_fill = 0.0;
                    expert_layout best;
                    for (uint32_t s = 0; s < shifts; ++s) {
                        expert_layout cand;
                        expert_layout_build(g, n_nodes, r, s, cand);
                        bool   ok    = true;
                        double worst = 0.0;
                        for (int i = 0; i < n_nodes; ++i) {
                            if (cur.node_add[i] > used[i]) {   // cannot happen: used includes it
                                ok = false;
                                break;
                            }
                            const uint64_t after = used[i] - cur.node_add[i] + cand.node_add[i];
                            if (after > budget[i]) {
                                ok = false;
                                break;
                            }
                            const double fill = budget[i] > 0
                                    ? (double) after / (double) budget[i] : 0.0;
                            worst = std::max(worst, fill);
                        }
                        if (!ok) {
                            continue;
                        }
                        if (!found || worst < best_fill - 1e-12) {
                            found     = true;
                            best_fill = worst;
                            best      = cand;
                        }
                    }
                    if (!found) {
                        continue;
                    }
                    std::vector<uint64_t> load_new;
                    expert_layout_load(g, best, n_nodes, load_new);
                    for (int i = 0; i < n_nodes; ++i) {
                        used[i] = used[i] - cur.node_add[i] + best.node_add[i];
                        expert_load[i] = (uint64_t) ((int64_t) expert_load[i] -
                                (int64_t) load_cur[i] + (int64_t) load_new[i]);
                    }
                    gs[k].layout = best;
                    done = true;
                }
                if (!done) {
                    ++degraded;
                }
            }
            if (degraded > 0) {
                out.warnings.push_back("expert replication x" + std::to_string(r_star) +
                        " does not fit every layer: " + std::to_string(degraded) + " of " +
                        std::to_string(groups.size()) +
                        " MoE layers stay at a lower replica count (largest layers first)");
            }
        }

        // commit the group placements to the tensor items
        for (size_t k = 0; k < groups.size(); ++k) {
            if (!gs[k].placed) {
                continue;
            }
            const expert_group & g = groups[k];
            const expert_layout & l = gs[k].layout;
            const uint32_t r  = l.copies > 0 ? l.copies : 1;
            const bool     rep = r == (uint32_t) n_nodes;
            char buf[512];
            if (r == 1) {
                std::snprintf(buf, sizeof(buf), "shard-experts: %d experts, top-%u of %d per token, "
                        "owner chosen by expected bytes per token", (int) g.n_experts,
                        (unsigned) g.top_k, (int) g.n_experts);
            } else if (rep) {
                std::snprintf(buf, sizeof(buf), "experts replicated: every node holds all %d experts "
                        "(r = %u = nodes), routing %s, least-loaded = row split", (int) g.n_experts,
                        (unsigned) r, llama_numa_routing_name(out.routing));
            } else {
                std::snprintf(buf, sizeof(buf), "shard-experts x%u: %d experts, top-%u of %d per token, "
                        "expert e on nodes (e+%u..) mod %d, routing %s", (unsigned) r, (int) g.n_experts,
                        (unsigned) g.top_k, (int) g.n_experts, (unsigned) l.shift, n_nodes,
                        llama_numa_routing_name(out.routing));
            }
            for (size_t t = 0; t < g.tensor_idx.size(); ++t) {
                llama_numa_plan_item & it = items[g.tensor_idx[t]];
                it.placement      = rep ? LLAMA_NUMA_PLACE_REPLICATE : LLAMA_NUMA_PLACE_SHARD_EXPERTS;
                it.copies         = r;
                it.expert_copies  = r;
                it.expert_owner   = l.owner;
                it.expert_holders = l.holders;
                for (int i = 0; i < n_nodes; ++i) {
                    it.node_bytes[i] = 0;
                }
                const uint64_t base = it.bytes / (uint64_t) g.n_experts;
                const uint64_t rem  = it.bytes % (uint64_t) g.n_experts;
                for (size_t e = 0; e < (size_t) g.n_experts; ++e) {
                    const uint64_t eb = base + ((uint64_t) e < rem ? 1 : 0);
                    for (uint32_t j = 0; j < r; ++j) {
                        it.node_bytes[l.holders[e * (size_t) r + (size_t) j]] += eb;
                    }
                }
                it.note = buf;
            }
        }
    }

    // ---- accounting ------------------------------------------------------------------------------
    for (int i = 0; i < n_nodes; ++i) {
        out.node_used_bytes.push_back(used[i]);
        out.node_free_bytes.push_back(used[i] < budget[i] ? budget[i] - used[i] : 0);
        if (used[i] > budget[i]) {
            out.over_budget_bytes += used[i] - budget[i];
        }
    }
    out.feasible = out.over_budget_bytes == 0;

    for (size_t t = 0; t < items.size(); ++t) {
        switch (items[t].placement) {
            case LLAMA_NUMA_PLACE_REPLICATE:
                out.replicated_bytes += items[t].bytes;
                break;
            case LLAMA_NUMA_PLACE_SHARD_EXPERTS:
            case LLAMA_NUMA_PLACE_SHARD_ROWS:
                out.sharded_bytes += items[t].bytes;
                break;
            case LLAMA_NUMA_PLACE_INTERLEAVE:
                out.interleaved_bytes += items[t].bytes;
                break;
            default:
                break;
        }
    }

    // ---- modelled bytes per token ----------------------------------------------------------------
    std::vector<uint64_t> tg((size_t) n_nodes, 0);
    const auto add_tg = [&](llama_numa_plan_item & it, int node, uint64_t v) {
        tg[node]            += v;
        it.node_tg_bytes[node] += v;
    };
    for (size_t t = 0; t < items.size(); ++t) {
        llama_numa_plan_item & it = items[t];
        uint64_t tg_bytes = it.bytes;
        if (it.lookup) {
            // embedding lookup: one row per token, not the whole table
            const uint64_t rows = tensors[t].rows > 0 ? tensors[t].rows
                    : (tensors[t].ne[1] > 0 ? (uint64_t) tensors[t].ne[1] : 1);
            const uint64_t row_bytes = tensors[t].row_bytes > 0 ? tensors[t].row_bytes
                    : (rows > 0 ? it.bytes / rows : 0);
            tg_bytes = sat_mul(row_bytes, params.embed_rows_per_token);
        } else if (it.role == LLAMA_NUMA_ROLE_ENGRAM_TABLE) {
            tg_bytes = sat_mul(it.row_bytes, params.engram_rows_per_token);
        } else if (it.role == LLAMA_NUMA_ROLE_EXPERT) {
            // a token reads only the top-k experts of a layer, not the whole tensor; with a
            // replicated expert tensor that read is still split over the nodes in the same way
            double read_frac = (double) it.top_k / (double) it.n_experts;
            if (tensors[t].expert_prob.size() == (size_t) it.n_experts) {
                double sum = 0.0;
                for (size_t e = 0; e < tensors[t].expert_prob.size(); ++e) {
                    sum += (double) tensors[t].expert_prob[e];
                }
                read_frac = sum;
            }
            tg_bytes = (uint64_t) std::llround((double) it.bytes * read_frac);
        }

        switch (it.placement) {
            case LLAMA_NUMA_PLACE_REPLICATE:
                for (int i = 0; i < n_nodes; ++i) {
                    add_tg(it, i, share_of(tg_bytes, n_nodes, i));
                }
                if (!it.lookup && it.role == LLAMA_NUMA_ROLE_HOT && tensors[t].ne[1] > 0) {
                    // partial sum of the row-split matmul has to be reduced across nodes
                    const uint64_t out_dim = (uint64_t) tensors[t].ne[1];
                    out.tg_reduce_bytes += sat_mul(out_dim, (uint64_t) params.act_bytes) *
                            (uint64_t) (n_nodes - 1) / (uint64_t) n_nodes;
                }
                break;
            case LLAMA_NUMA_PLACE_SHARD_EXPERTS: {
                const int r = it.expert_copies > 0 ? (int) it.expert_copies : 1;
                const uint64_t base = it.bytes / (uint64_t) it.n_experts;
                const uint64_t rem  = it.bytes % (uint64_t) it.n_experts;
                for (size_t k = 0; k < (size_t) it.n_experts; ++k) {
                    const uint64_t eb = base + ((uint64_t) k < rem ? 1 : 0);
                    const double p = tensors[t].expert_prob.size() == it.expert_owner.size()
                            ? (double) tensors[t].expert_prob[k]
                            : (double) it.top_k / (double) it.n_experts;
                    // expected value: the expert is read on one of its r holders, 1/r each
                    for (int j = 0; j < r; ++j) {
                        add_tg(it, it.expert_holders[k * (size_t) r + (size_t) j],
                                (uint64_t) std::llround((double) eb * p / (double) r));
                    }
                }
                break;
            }
            case LLAMA_NUMA_PLACE_SHARD_ROWS:
                for (int i = 0; i < n_nodes; ++i) {
                    const uint64_t seen = it.n_rows_of_table > 0
                            ? (uint64_t) std::llround((double) tg_bytes * (double) it.n_rows[i] /
                                                      (double) it.n_rows_of_table)
                            : 0;
                    add_tg(it, i, seen);
                }
                break;
            case LLAMA_NUMA_PLACE_INTERLEAVE:
                for (int i = 0; i < n_nodes; ++i) {
                    add_tg(it, i, share_of(tg_bytes, n_nodes, i));
                }
                break;
            default:
                break;
        }
    }
    out.node_tg_local_bytes = tg;

    // cross-node traffic (expected values per token)
    if (n_nodes > 1) {
        // expert activations: per group, top_k experts receive the hidden state and return a result
        std::map<std::string, expert_group> groups;
        for (size_t k = 0; k < expert_order.size(); ++k) {
            const size_t t = expert_order[k];
            if (items[t].placement != LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
                continue;
            }
            const llama_numa_tensor & in = tensors[t];
            char key[512];
            std::snprintf(key, sizeof(key), "%s#%u#%u", layer_key(in.name).c_str(),
                    (unsigned) items[t].n_experts, (unsigned) items[t].top_k);
            expert_group & g = groups[key];
            g.key = key;
            g.n_experts = items[t].n_experts;
            g.top_k     = items[t].top_k;
            if (in.ne[0] > 0) {
                g.n_embd = std::max<uint64_t>(g.n_embd, (uint64_t) in.ne[0]);
            }
        }
        for (std::map<std::string, expert_group>::const_iterator git = groups.begin(); git != groups.end(); ++git) {
            const expert_group & g = git->second;
            // in + out per selected expert, (n-1)/n of them remote
            out.tg_expert_cross_bytes += sat_mul(sat_mul((uint64_t) g.top_k, g.n_embd),
                    (uint64_t) params.act_bytes) * 2 * (uint64_t) (n_nodes - 1) / (uint64_t) n_nodes;
        }
        // remote Engram rows
        for (size_t k = 0; k < engram_order.size(); ++k) {
            const llama_numa_plan_item & it = items[engram_order[k]];
            if (it.placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
                out.tg_engram_cross_bytes += sat_mul(it.row_bytes, params.engram_rows_per_token) *
                        (uint64_t) (n_nodes - 1) / (uint64_t) n_nodes;
            }
        }
    }

    // ---- expert replication summary (task 024) ----------------------------------------------------
    // Per MoE layer: holder count r, one-copy bytes, and E[max #active experts on one node] under
    // uniform routing. Derived from the placed items, so it covers the fully replicated plan
    // (r = N) as well as the sharded one. Same math as tools/costmodel.py v2 (exact enumeration of
    // holder-class sequences, `exact_policy_max_load`).
    {
        std::map<std::string, size_t>      layer_index;
        std::vector<expert_group>         layer_groups;
        std::vector<std::vector<int32_t> > layer_holders;
        std::vector<uint32_t>             layer_copies;

        out.node_expert_bytes.assign((size_t) n_nodes, 0);
        out.node_expert_tg_bytes.assign((size_t) n_nodes, 0);

        for (size_t k = 0; k < expert_order.size(); ++k) {
            llama_numa_plan_item & it = items[expert_order[k]];
            if (it.role != LLAMA_NUMA_ROLE_EXPERT) {
                continue;
            }
            // an expert tensor that ended up replicated without the r machinery (the v1
            // "everything fits" path) still gets its holder list: e on every node, primary e % N
            if (it.expert_copies == 0 && it.placement == LLAMA_NUMA_PLACE_REPLICATE) {
                it.expert_copies = (uint32_t) n_nodes;
                it.expert_owner.assign((size_t) it.n_experts, 0);
                it.expert_holders.assign((size_t) it.n_experts * (size_t) n_nodes, 0);
                for (int e = 0; e < (int) it.n_experts; ++e) {
                    it.expert_owner[(size_t) e] = e % n_nodes;
                    for (int j = 0; j < n_nodes; ++j) {
                        it.expert_holders[(size_t) e * (size_t) n_nodes + (size_t) j] =
                                (e + j) % n_nodes;
                    }
                }
            }
            out.expert_bytes += it.bytes;
            for (int i = 0; i < n_nodes; ++i) {
                out.node_expert_bytes[i]    += it.node_bytes[i];
                out.node_expert_tg_bytes[i] += it.node_tg_bytes[i];
            }

            const std::string key = layer_key(it.name);
            size_t li;
            std::map<std::string, size_t>::iterator hit = layer_index.find(key);
            if (hit == layer_index.end()) {
                li = layer_groups.size();
                layer_index[key] = li;
                expert_group g;
                g.key       = key;
                g.n_experts = it.n_experts;
                g.top_k     = it.top_k;
                layer_groups.push_back(g);
                layer_holders.push_back(std::vector<int32_t>());
                layer_copies.push_back(0);
            } else {
                li = hit->second;
            }
            layer_groups[li].bytes += it.bytes;
            if (it.expert_copies > 0 && !it.expert_holders.empty()) {
                // the three projections of a layer carry the same holder list
                layer_holders[li] = it.expert_holders;
                layer_copies[li]  = it.expert_copies;
            }
        }

        std::map<std::string, emax_result> emax_cache;
        double   emax_least_first = -1.0;
        uint64_t emax_sum = 0;
        uint32_t r_used   = 0;
        for (size_t li = 0; li < layer_groups.size(); ++li) {
            const expert_group & g = layer_groups[li];
            llama_numa_expert_layer layer;
            layer.key       = g.key;
            layer.n_experts = g.n_experts;
            layer.top_k     = g.top_k;
            layer.bytes     = g.bytes;
            layer.copies    = layer_copies[li];

            if (layer.copies == 0 || layer_holders[li].empty() ||
                    layer_holders[li].size() != (size_t) g.n_experts * (size_t) layer.copies) {
                // interleaved: rows are striped, so every node reads 1/N of every active expert
                layer.copies       = 0;
                layer.emax_experts = (double) g.top_k / (double) n_nodes;
                layer.emax_method  = "row-striped";
            } else {
                expert_layout l;
                l.copies  = layer.copies;
                l.holders = layer_holders[li];
                const emax_result er = compute_emax(g, l, n_nodes, out.routing, emax_cache);
                layer.emax_experts = er.emax;
                layer.emax_method  = er.method;
                if (layer.copies > 1 && emax_least_first < 0.0 &&
                        out.routing == LLAMA_NUMA_ROUTE_LOCAL_FIRST) {
                    const emax_result ll = compute_emax(g, l, n_nodes,
                            LLAMA_NUMA_ROUTE_LEAST_LOADED, emax_cache);
                    emax_least_first = ll.emax;
                }
            }
            layer.emax_bytes = (uint64_t) std::llround(layer.emax_experts *
                    (double) g.bytes / (double) g.n_experts);
            emax_sum += layer.emax_bytes;
            if (layer.copies > r_used) {
                r_used = layer.copies;
            }
            out.expert_layers.push_back(layer);
        }
        out.tg_expert_emax_bytes = emax_sum;
        out.expert_replicas      = r_used;

        if (!layer_groups.empty()) {
            // capacity balance and expected bytes/token balance of the routed experts only
            const auto spread_bp = [&](const std::vector<uint64_t> & v) {
                uint64_t lo = v[0], hi = v[0], sum = 0;
                for (int i = 0; i < n_nodes; ++i) {
                    lo   = std::min(lo, v[(size_t) i]);
                    hi   = std::max(hi, v[(size_t) i]);
                    sum += v[(size_t) i];
                }
                if (sum == 0) {
                    return 0u;
                }
                const double mean = (double) sum / (double) n_nodes;
                return (uint32_t) std::llround(10000.0 * (double) (hi - lo) / mean);
            };
            out.expert_balance_bp = spread_bp(out.node_expert_bytes);
        }
        if (emax_least_first >= 0.0 && out.expert_layers.size() > 0) {
            double worst = 0.0;
            for (size_t li = 0; li < out.expert_layers.size(); ++li) {
                if (out.expert_layers[li].copies > 1) {
                    worst = std::max(worst, out.expert_layers[li].emax_experts);
                    break;
                }
            }
            if (worst > emax_least_first + 0.05) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "local-first routing wastes the expert replicas: "
                        "E[max] %.2f active experts per node against %.2f with least-loaded at x%u; "
                        "replication only pays with least-loaded routing",
                        worst, emax_least_first, (unsigned) out.expert_replicas);
                out.warnings.push_back(buf);
            }
        }
    }

    // expert byte balance of the expected per-token load
    uint64_t lo = expert_load[0];
    uint64_t hi = expert_load[0];
    uint64_t sum = 0;
    for (int i = 0; i < n_nodes; ++i) {
        lo  = std::min(lo, expert_load[i]);
        hi  = std::max(hi, expert_load[i]);
        sum += expert_load[i];
    }
    if (sum > 0) {
        const double mean = (double) sum / n_nodes;
        out.expert_imbalance_bp = (uint32_t) std::llround(10000.0 * (double) (hi - lo) / mean);
    }

    // ---- notes ----------------------------------------------------------------------------------
    if (!all_replicated) {
        out.notes.push_back("replicated " + fmt_bytes(out.replicated_bytes) + " of " + fmt_bytes(model_bytes) +
                " (attention, shared expert, router, norms, embeddings, head, mHC, indexer, Engram wkv)");
        if (out.sharded_bytes > 0) {
            bool exp = false;
            bool tab = false;
            for (size_t t = 0; t < items.size(); ++t) {
                if (items[t].placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
                    exp = true;
                }
                if (items[t].placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
                    tab = true;
                }
            }
            std::string what;
            if (exp) {
                what += "routed experts by expected bytes per token";
            }
            if (tab) {
                what += std::string(what.empty() ? "" : "; ") + "Engram table by rows";
            }
            out.notes.push_back("sharded " + fmt_bytes(out.sharded_bytes) + " (" + what + ")");
        }
        if (out.interleaved_bytes > 0) {
            out.notes.push_back("interleaved " + fmt_bytes(out.interleaved_bytes) +
                    " (fallback: rows striped over all nodes)");
        }
        if (out.expert_imbalance_bp > 0) {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "expert bytes/token balance: %.2f %% spread over the nodes",
                    out.expert_imbalance_bp / 100.0);
            out.notes.push_back(buf);
        }
    }
    if (out.kv_bytes_per_node > 0) {
        out.notes.push_back("KV reservation " + fmt_bytes(out.kv_bytes_per_node) + " per node for ctx " +
                std::to_string(params.n_ctx) + (params.kv_replicated ? " (attention replicated)" : " (KV split)"));
    }
    if (!out.expert_layers.empty()) {
        const llama_numa_expert_layer & l0 = out.expert_layers[0];
        char buf[512];
        std::snprintf(buf, sizeof(buf), "experts x%u, routing %s (%u experts, top-%u per token): "
                "%.1f experts per node, E[max] %.2f active experts per node per layer "
                "(uniform routing, costmodel v2 math), %.1f GiB/token on the busiest node",
                (unsigned) out.expert_replicas, llama_numa_routing_name(out.routing),
                (unsigned) l0.n_experts, (unsigned) l0.top_k,
                l0.n_experts > 0
                        ? (double) out.expert_replicas * (double) l0.n_experts / (double) n_nodes : 0.0,
                l0.emax_experts, (double) out.tg_expert_emax_bytes / (1024.0 * 1024.0 * 1024.0));
        out.notes.push_back(buf);

        uint32_t r_hi = 0;
        uint32_t r_lo = 0xffffffffu;
        for (size_t li = 0; li < out.expert_layers.size(); ++li) {
            r_hi = std::max(r_hi, out.expert_layers[li].copies);
            r_lo = std::min(r_lo, out.expert_layers[li].copies);
        }
        if (r_lo < r_hi) {
            std::snprintf(buf, sizeof(buf), "expert replicas differ by layer (x%u .. x%u of %u layers): "
                    "the budget was not enough for x%u everywhere", (unsigned) r_lo, (unsigned) r_hi,
                    (unsigned) out.expert_layers.size(), (unsigned) r_hi);
            out.notes.push_back(buf);
        }
        if (out.expert_balance_bp > 200) {
            std::snprintf(buf, sizeof(buf), "expert capacity bytes are not balanced: %.2f %% spread "
                    "over the nodes", out.expert_balance_bp / 100.0);
            out.warnings.push_back(buf);
        }
        if (out.expert_replicas > out.expert_replicas_requested) {
            out.notes.push_back("every tensor fits replicated, so the routed experts are replicated "
                    "too (r = N = nodes); --expert-replicas is not the limit in this plan");
        }
    } else if (out.expert_replicas_requested > 1) {
        out.notes.push_back("no routed experts in this model: --expert-replicas does not apply");
    }
    if (!out.feasible) {
        out.warnings.push_back("plan does not fit: " + fmt_bytes(out.over_budget_bytes) +
                " over the per-node budget");
    }
    out.items = items;
    return true;
}

//
// JSON dump
//

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

static std::string json_quoted(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

static std::string json_u64_list(const std::vector<uint64_t> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            out += ",";
        }
        out += std::to_string(v[i]);
    }
    out += "]";
    return out;
}

static std::string json_i32_list(const std::vector<int32_t> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            out += ",";
        }
        out += std::to_string(v[i]);
    }
    out += "]";
    return out;
}

std::string llama_numa_plan_to_json(const llama_numa_plan & plan) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"schema\": " << plan.schema << ",\n";
    o << "  \"kind\": \"numa-plan\",\n";
    o << "  \"model\": {\"arch\": " << json_quoted(plan.model_arch)
      << ", \"label\": " << json_quoted(plan.model_label)
      << ", \"tensors\": " << plan.items.size()
      << ", \"bytes\": " << plan.model_bytes << "},\n";

    o << "  \"machine\": {\n";
    o << "    \"n_nodes\": " << plan.n_nodes << ",\n";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", plan.budget_frac);
    o << "    \"budget_frac\": " << buf << ",\n";
    o << "    \"headroom_bytes\": " << plan.headroom_bytes << ",\n";
    o << "    \"kv_bytes_per_node\": " << plan.kv_bytes_per_node << ",\n";
    o << "    \"n_ctx\": " << plan.n_ctx << ",\n";
    o << "    \"nodes\": [";
    for (int i = 0; i < plan.n_nodes; ++i) {
        if (i) {
            o << ", ";
        }
        o << "{\"id\": " << plan.node_ids[i]
          << ", \"mem_bytes\": " << plan.node_mem_bytes[i]
          << ", \"budget_bytes\": " << plan.node_budget_bytes[i]
          << ", \"used_bytes\": " << plan.node_used_bytes[i]
          << ", \"free_bytes\": " << plan.node_free_bytes[i] << "}";
    }
    o << "]";
    if (!plan.distance.empty()) {
        o << ",\n    \"distance\": [";
        for (size_t i = 0; i < plan.distance.size(); ++i) {
            if (i) {
                o << ", ";
            }
            o << json_i32_list(plan.distance[i]);
        }
        o << "]";
    }
    o << "\n  },\n";

    o << "  \"feasible\": " << (plan.feasible ? "true" : "false") << ",\n";
    o << "  \"over_budget_bytes\": " << plan.over_budget_bytes << ",\n";
    o << "  \"totals\": {\"model_bytes\": " << plan.model_bytes
      << ", \"replicated_bytes\": " << plan.replicated_bytes
      << ", \"sharded_bytes\": " << plan.sharded_bytes
      << ", \"interleaved_bytes\": " << plan.interleaved_bytes
      << ", \"expert_imbalance_bp\": " << plan.expert_imbalance_bp << "},\n";
    o << "  \"tg_bytes_per_token\": {\"local\": " << json_u64_list(plan.node_tg_local_bytes)
      << ", \"cross\": {\"experts\": " << plan.tg_expert_cross_bytes
      << ", \"engram\": " << plan.tg_engram_cross_bytes
      << ", \"reduce\": " << plan.tg_reduce_bytes
      << ", \"total\": " << (plan.tg_expert_cross_bytes + plan.tg_engram_cross_bytes + plan.tg_reduce_bytes)
      << "}},\n";

    // task 024: expert replication and routing (schema 2)
    o << "  \"expert_placement\": {\"routing\": " << json_quoted(llama_numa_routing_name(plan.routing))
      << ", \"replicas\": " << plan.expert_replicas
      << ", \"replicas_requested\": " << plan.expert_replicas_requested
      << ", \"expert_bytes\": " << plan.expert_bytes
      << ", \"node_bytes\": " << json_u64_list(plan.node_expert_bytes)
      << ", \"node_tg_bytes\": " << json_u64_list(plan.node_expert_tg_bytes)
      << ", \"balance_bp\": " << plan.expert_balance_bp
      << ", \"bytes_per_token_emax\": " << plan.tg_expert_emax_bytes << "},\n";

    o << "  \"expert_layers\": [";
    for (size_t i = 0; i < plan.expert_layers.size(); ++i) {
        const llama_numa_expert_layer & l = plan.expert_layers[i];
        char emax[64];
        std::snprintf(emax, sizeof(emax), "%.4f", l.emax_experts);
        o << (i ? ",\n" : "\n");
        o << "    {\"layer\": " << json_quoted(l.key)
          << ", \"n\": " << l.n_experts
          << ", \"top_k\": " << l.top_k
          << ", \"copies\": " << l.copies
          << ", \"bytes\": " << l.bytes
          << ", \"emax\": " << emax
          << ", \"emax_method\": " << json_quoted(l.emax_method)
          << ", \"emax_bytes\": " << l.emax_bytes << "}";
    }
    o << (plan.expert_layers.empty() ? "" : "\n  ") << "],\n";

    o << "  \"tensors\": [\n";
    for (size_t t = 0; t < plan.items.size(); ++t) {
        const llama_numa_plan_item & it = plan.items[t];
        o << "    {\"name\": " << json_quoted(it.name)
          << ", \"role\": " << json_quoted(llama_numa_role_name(it.role))
          << ", \"placement\": " << json_quoted(llama_numa_placement_name(it.placement))
          << ", \"bytes\": " << it.bytes
          << ", \"copies\": " << it.copies
          << ", \"node_bytes\": " << json_u64_list(it.node_bytes)
          << ", \"node_tg_bytes\": " << json_u64_list(it.node_tg_bytes);
        // routed experts: holders and routing, whatever the placement (replicated experts carry
        // every node as a holder, so the executor can route a token's active experts the same way)
        if (it.role == LLAMA_NUMA_ROLE_EXPERT && it.expert_copies > 0) {
            o << ", \"experts\": {\"n\": " << it.n_experts
              << ", \"top_k\": " << it.top_k
              << ", \"copies\": " << it.expert_copies
              << ", \"owner\": " << json_i32_list(it.expert_owner)
              << ", \"holders\": ";
            const int r = it.expert_copies > 0 ? (int) it.expert_copies : 1;
            o << "[";
            for (size_t e = 0; e < (size_t) it.n_experts; ++e) {
                if (e) {
                    o << ",";
                }
                o << "[";
                for (int j = 0; j < r; ++j) {
                    if (j) {
                        o << ",";
                    }
                    const size_t idx = e * (size_t) r + (size_t) j;
                    o << (idx < it.expert_holders.size() ? it.expert_holders[idx] : -1);
                }
                o << "]";
            }
            o << "]}";
        }
        if (it.placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
            o << ", \"rows\": {\"first\": " << json_u64_list(it.first_row)
              << ", \"n\": " << json_u64_list(it.n_rows) << "}";
        }
        if (!it.note.empty()) {
            o << ", \"note\": " << json_quoted(it.note);
        }
        o << "}";
        if (t + 1 < plan.items.size()) {
            o << ",";
        }
        o << "\n";
    }
    o << "  ],\n";

    o << "  \"notes\": [";
    for (size_t i = 0; i < plan.notes.size(); ++i) {
        o << (i ? ", " : "") << json_quoted(plan.notes[i]);
    }
    o << "],\n  \"warnings\": [";
    for (size_t i = 0; i < plan.warnings.size(); ++i) {
        o << (i ? ", " : "") << json_quoted(plan.warnings[i]);
    }
    o << "]\n}\n";
    return o.str();
}

//
// text summary
//

std::string llama_numa_plan_to_text(const llama_numa_plan & plan) {
    std::ostringstream o;
    o << "numa plan (schema " << plan.schema << ")\n";
    o << "model: " << plan.model_label;
    if (!plan.model_arch.empty()) {
        o << " [" << plan.model_arch << "]";
    }
    o << ", " << plan.items.size() << " tensors, " << fmt_bytes(plan.model_bytes) << "\n";
    o << "machine: " << plan.n_nodes << " nodes, budget = "
      << fmt_pct((uint64_t) (plan.budget_frac * 10000.0), 10000)
      << " of RAM - " << fmt_bytes(plan.kv_bytes_per_node) << " KV/node (ctx " << plan.n_ctx << ") - "
      << fmt_bytes(plan.headroom_bytes) << " headroom\n";

    for (int i = 0; i < plan.n_nodes; ++i) {
        char line[512];
        std::snprintf(line, sizeof(line),
                "  node %d: %s RAM, budget %s, used %s (%s), free %s, tg %s/token\n",
                (int) plan.node_ids[i],
                fmt_bytes(plan.node_mem_bytes[i]).c_str(),
                fmt_bytes(plan.node_budget_bytes[i]).c_str(),
                fmt_bytes(plan.node_used_bytes[i]).c_str(),
                fmt_pct(plan.node_used_bytes[i], plan.node_budget_bytes[i]).c_str(),
                fmt_bytes(plan.node_free_bytes[i]).c_str(),
                fmt_bytes(i < (int) plan.node_tg_local_bytes.size() ? plan.node_tg_local_bytes[i] : 0).c_str());
        o << line;
    }

    const uint64_t cross = plan.tg_expert_cross_bytes + plan.tg_engram_cross_bytes + plan.tg_reduce_bytes;
    o << "placement: replicate " << fmt_bytes(plan.replicated_bytes)
      << ", shard-experts/rows " << fmt_bytes(plan.sharded_bytes)
      << ", interleave " << fmt_bytes(plan.interleaved_bytes) << "\n";
    if (!plan.expert_layers.empty()) {
        const llama_numa_expert_layer & l0 = plan.expert_layers[0];
        o << "experts: x" << plan.expert_replicas << " copies"
          << (plan.expert_replicas == 0 ? " (interleaved: rows striped over all nodes)" : "")
          << ", routing "
          << llama_numa_routing_name(plan.routing) << ", "
          << fmt_bytes(plan.expert_bytes) << " one copy, "
          << fmt_bytes(plan.node_expert_bytes.empty() ? 0 : *std::max_element(
                 plan.node_expert_bytes.begin(), plan.node_expert_bytes.end()))
          << "/node (max), E[max] ";
        char emax[64];
        std::snprintf(emax, sizeof(emax), "%.2f", l0.emax_experts);
        o << emax << " of top-" << l0.top_k << " active experts per node per layer,\n"
          << "         busiest node reads " << fmt_bytes(plan.tg_expert_emax_bytes)
          << "/token of expert weights (E[max] x per-expert bytes, costmodel v2 math)\n";
    }
    o << "cross-node traffic: " << fmt_bytes(cross) << "/token (experts " <<
            fmt_bytes(plan.tg_expert_cross_bytes) << " + engram " << fmt_bytes(plan.tg_engram_cross_bytes) <<
            " + replicated partial reduce " << fmt_bytes(plan.tg_reduce_bytes) << ")\n";
    if (plan.expert_imbalance_bp > 0) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "expert bytes/token spread over nodes: %.2f %%\n",
                plan.expert_imbalance_bp / 100.0);
        o << buf;
    }
    o << "feasible: " << (plan.feasible ? "yes" : "NO");
    if (!plan.feasible) {
        o << " (over budget by " << fmt_bytes(plan.over_budget_bytes) << ")";
    }
    o << "\n";
    for (size_t i = 0; i < plan.notes.size(); ++i) {
        o << "note: " << plan.notes[i] << "\n";
    }
    for (size_t i = 0; i < plan.warnings.size(); ++i) {
        o << "warning: " << plan.warnings[i] << "\n";
    }
    return o.str();
}
