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
};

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

        // ---- phase 3: routed experts, balanced by expected bytes per token ----------------------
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
            if (in.ne[0] > 0) {
                g.n_embd = std::max<uint64_t>(g.n_embd, (uint64_t) in.ne[0]);
            }
        }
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

            // longest-processing-time first, ties by expert index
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
            std::vector<uint64_t> trial_load = expert_load;
            std::vector<int32_t>  owners((size_t) ne, -1);

            int    unplaced   = 0;
            uint64_t overflow = 0;
            for (int k = 0; k < ne; ++k) {
                const int e = order[k];
                // primary objective: least expected bytes per token; ties broken by least
                // capacity used (so a degenerate routing prior cannot pile everything on one
                // node) and then by node index, which keeps the result deterministic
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

            if (unplaced == 0) {
                used        = trial_used;
                expert_load = trial_load;
                for (size_t k = 0; k < g.tensor_idx.size(); ++k) {
                    llama_numa_plan_item & it = items[g.tensor_idx[k]];
                    it.placement    = LLAMA_NUMA_PLACE_SHARD_EXPERTS;
                    it.copies       = 1;
                    it.expert_owner = owners;
                    for (int e = 0; e < ne; ++e) {
                        const uint64_t base = it.bytes / (uint64_t) ne;
                        const uint64_t rem  = it.bytes % (uint64_t) ne;
                        it.node_bytes[owners[e]] += base + ((uint64_t) e < rem ? 1 : 0);
                    }
                }
                char buf[256];
                std::snprintf(buf, sizeof(buf), "shard-experts: %d experts, top-%u of %d per token, "
                        "owner chosen by expected bytes per token", ne, (unsigned) g.top_k, ne);
                for (size_t k = 0; k < g.tensor_idx.size(); ++k) {
                    items[g.tensor_idx[k]].note = buf;
                }
            } else {
                // last resort: the whole group is striped, no expert stays on a single node
                for (size_t k = 0; k < g.tensor_idx.size(); ++k) {
                    interleave_item(items[g.tensor_idx[k]],
                            "expert group does not fit sharded: rows striped over all nodes");
                }
                out.warnings.push_back(g.key + ": " + std::to_string(unplaced) + " of " + std::to_string(ne) +
                        " experts do not fit on any node (" + fmt_bytes(overflow) +
                        "): group interleaved, one expert no longer lives on one node");
            }
        }

        // ---- phase 4: Engram table: replicate if it fits, else shard by rows --------------------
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
                for (size_t k = 0; k < it.expert_owner.size(); ++k) {
                    const int owner = it.expert_owner[k];
                    const uint64_t base = it.bytes / (uint64_t) it.n_experts;
                    const uint64_t rem  = it.bytes % (uint64_t) it.n_experts;
                    const uint64_t eb   = base + ((uint64_t) k < rem ? 1 : 0);
                    const double p = tensors[t].expert_prob.size() == it.expert_owner.size()
                            ? (double) tensors[t].expert_prob[k]
                            : (double) it.top_k / (double) it.n_experts;
                    add_tg(it, owner, (uint64_t) std::llround((double) eb * p));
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
        if (it.placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
            o << ", \"experts\": {\"n\": " << it.n_experts
              << ", \"top_k\": " << it.top_k
              << ", \"owner\": " << json_i32_list(it.expert_owner) << "}";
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
