// Unit test for the NUMA placement planner (task 010, expert replication in task 024).
//
// Builds synthetic DSV4.1-shaped and GLM-5.3-shaped tensor lists from docs/research/models.md
// (no model files, no tensor data) and checks the plan on a fake 4 x 256 GB target profile, a
// 4 x 64 GB profile that forces the fallbacks, and a 1-node profile.
//
// Invariants checked for every plan:
//   - every tensor is placed exactly once (sharded / interleaved), once per node (replicated) or
//     `copies` times (replicated routed experts: one holder entry per node of the holder set)
//   - no node is over its budget when the plan is feasible
//   - the expected expert bytes per token are balanced within 2 % when experts are sharded
//   - every expert of a sharded group sits on exactly `copies` distinct nodes, the primary first
//   - repeated runs produce byte-identical JSON (determinism)
//   - task 024: --expert-replicas 1 reproduces the task-010 numbers, r = 2 keeps every node's
//     expert bytes balanced and E[max] equal to tools/costmodel.py v2

#include "llama-numa-plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } \
} while (0)

#define CHECKF(cond, ...) do { \
    if (!(cond)) { \
        std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
        ++g_fail; \
    } \
} while (0)

// -------------------------------------------------------------------------------------------------
// synthetic tensor lists
// -------------------------------------------------------------------------------------------------

static uint64_t tensor_bytes(double n_elems, double bpw) {
    return (uint64_t) std::llround(n_elems * bpw / 8.0);
}

static void add_hot(std::vector<llama_numa_tensor> & v, const std::string & name,
        int64_t ne0, int64_t ne1, double bpw) {
    llama_numa_tensor t;
    t.name  = name;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.bytes = tensor_bytes((double) ne0 * (double) ne1, bpw);
    v.push_back(t);
}

static void add_experts(std::vector<llama_numa_tensor> & v, const std::string & name,
        int64_t ne0, int64_t ne1, uint32_t n_expert, uint32_t top_k, double bpw) {
    llama_numa_tensor t;
    t.name      = name;
    t.ne[0]     = ne0;
    t.ne[1]     = ne1;
    t.ne[2]     = n_expert;
    t.n_experts = n_expert;
    t.top_k     = top_k;
    t.bytes     = tensor_bytes((double) ne0 * (double) ne1 * (double) n_expert, bpw);
    v.push_back(t);
}

// expert tensor with an exact byte size per expert (for budget/degrade fixtures)
static void add_experts_sized(std::vector<llama_numa_tensor> & v, const std::string & name,
        int64_t n_embd, uint32_t n_expert, uint32_t top_k, uint64_t per_expert_bytes) {
    llama_numa_tensor t;
    t.name      = name;
    t.ne[0]     = n_embd;
    t.ne[1]     = 1;
    t.ne[2]     = n_expert;
    t.n_experts = n_expert;
    t.top_k     = top_k;
    t.bytes     = per_expert_bytes * (uint64_t) n_expert;
    v.push_back(t);
}

static void add_engram_table(std::vector<llama_numa_tensor> & v, uint64_t rows, uint64_t row_bytes, double bpw) {
    llama_numa_tensor t;
    t.name      = "per_layer_token_embd.weight";
    t.ne[0]     = (int64_t) (row_bytes * 8 / bpw);
    t.ne[1]     = (int64_t) rows;
    t.rows      = rows;
    t.row_bytes = row_bytes;
    t.bytes     = rows * row_bytes;
    v.push_back(t);
}

// DeepSeek-V4.1-Flash-1017 at its native dtypes (docs/research/models.md 1.3): 40 layers, all MoE,
// 384 routed experts top-6, FP8 attention + shared expert, MXFP4 routed experts, BF16 embd/head,
// FP8 Engram n-gram table with 256 B rows.
static std::vector<llama_numa_tensor> make_dsv41(bool with_engram, double bpw_experts = 4.25,
        double bpw_dense = 8.0, uint64_t engram_row_bytes = 256) {
    std::vector<llama_numa_tensor> v;
    const uint32_t n_expert = 384;
    const uint32_t top_k    = 6;
    const double bpw_fp8  = bpw_dense;   // 8.0 = native FP8 blocks, 8.5 = the D26 q8_0 profile
    const double bpw_f32  = 32.0;
    const double bpw_bf16 = 16.0;
    const double bpw_mxfp4 = bpw_experts;

    add_hot(v, "token_embd.weight",   5120, 129280, bpw_bf16);   // lookup
    add_hot(v, "output_norm.weight",  5120, 1, bpw_f32);
    add_hot(v, "output.weight",       5120, 129280, bpw_bf16);

    for (int l = 0; l < 40; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_hot(v, p + "attn_norm.weight",   5120, 1, bpw_f32);
        add_hot(v, p + "attn_sinks.weight",  64,   1, bpw_f32);
        add_hot(v, p + "attn_q_a.weight",    5120, 1280, bpw_fp8);
        add_hot(v, p + "attn_q_a_norm.weight", 1280, 1, bpw_f32);
        add_hot(v, p + "attn_q_b.weight",    1280, 32768, bpw_fp8);
        add_hot(v, p + "attn_kv.weight",     5120, 512, bpw_fp8);
        add_hot(v, p + "attn_output_a.weight", 4096, 8192, bpw_fp8);
        add_hot(v, p + "attn_output_b.weight", 8192, 5120, bpw_fp8);
        add_hot(v, p + "hc_attn_fn.weight",  20480, 24, bpw_f32);
        add_hot(v, p + "hc_attn_base.weight", 24, 1, bpw_f32);
        add_hot(v, p + "hc_attn_scale.weight", 3, 1, bpw_f32);
        add_hot(v, p + "hc_ffn_fn.weight",   20480, 24, bpw_f32);
        add_hot(v, p + "hc_ffn_base.weight", 24, 1, bpw_f32);
        add_hot(v, p + "hc_ffn_scale.weight", 3, 1, bpw_f32);
        add_hot(v, p + "ffn_norm.weight",    5120, 1, bpw_f32);
        add_hot(v, p + "ffn_gate_inp.weight", 5120, n_expert, bpw_bf16);
        add_hot(v, p + "ffn_exp_probs_b.bias", n_expert, 1, bpw_f32);
        add_hot(v, p + "ffn_exp_probs_b_vl.bias", n_expert, 1, bpw_f32);
        add_hot(v, p + "ffn_gate_shexp.weight", 5120, 2304, bpw_fp8);
        add_hot(v, p + "ffn_up_shexp.weight",   5120, 2304, bpw_fp8);
        add_hot(v, p + "ffn_down_shexp.weight", 2304, 5120, bpw_fp8);
        add_experts(v, p + "ffn_gate_exps.weight", 5120, 2304, n_expert, top_k, bpw_mxfp4);
        add_experts(v, p + "ffn_up_exps.weight",   5120, 2304, n_expert, top_k, bpw_mxfp4);
        add_experts(v, p + "ffn_down_exps.weight", 2304, 5120, n_expert, top_k, bpw_mxfp4);
        if (l >= 2 && l <= 19) {
            add_hot(v, p + "attn_compressor_kv.weight",   5120, 512, bpw_bf16);
            add_hot(v, p + "attn_compressor_norm.weight", 512, 1, bpw_f32);
        }
        if (l == 2 || l == 8 || l == 14 || l == 20) {
            add_hot(v, p + "indexer.attn_q_b.weight", 1280, 4096, bpw_fp8);
            add_hot(v, p + "indexer.attn_k.weight",   512, 128, bpw_bf16);
            add_hot(v, p + "indexer.k_norm.weight",   128, 1, bpw_f32);
            add_hot(v, p + "indexer.proj.weight",     5120, 32, bpw_f32);
        }
        if (l == 1 || l == 14) {
            add_hot(v, p + "engram_kv.weight",   6144, 25600, bpw_fp8);
            add_hot(v, p + "engram_gate.weight", 5120, 4, bpw_f32);
        }
    }
    if (with_engram) {
        // 2 tables of 384.0M rows x 256 B FP8 = 196.6 GB, plus scales -> ~201 GB in one GGUF tensor
        // (D26 stores the table at mxfp8, i.e. 258 B per row including the block scale)
        add_engram_table(v, 786432000ULL, engram_row_bytes, bpw_fp8);
    }
    return v;
}

// GLM-5.3 shapes (docs/research/models.md 2.3) at a Q4_K-ish mix: attention / dense / shared at
// Q8_0, routed experts at Q4_K, head at Q6_K, embeddings BF16. 78 layers = 3 dense + 75 MoE,
// 256 routed experts top-8.
static std::vector<llama_numa_tensor> make_glm53() {
    std::vector<llama_numa_tensor> v;
    const uint32_t n_expert = 256;
    const uint32_t top_k    = 8;
    const double bpw_q8   = 8.5;
    const double bpw_q4k  = 4.5;
    const double bpw_q6k  = 6.5;
    const double bpw_bf16 = 16.0;
    const double bpw_f32  = 32.0;

    add_hot(v, "token_embd.weight",  6144, 154880, bpw_bf16);
    add_hot(v, "output_norm.weight", 6144, 1, bpw_f32);
    add_hot(v, "output.weight",      6144, 154880, bpw_q6k);

    for (int l = 0; l < 78; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_hot(v, p + "attn_norm.weight", 6144, 1, bpw_f32);
        add_hot(v, p + "attn_q_a.weight",  6144, 2048, bpw_q8);
        add_hot(v, p + "attn_q_a_norm.weight", 2048, 1, bpw_f32);
        add_hot(v, p + "attn_q_b.weight", 2048, 16384, bpw_q8);
        add_hot(v, p + "attn_kv_a_mqa.weight", 6144, 576, bpw_q8);
        add_hot(v, p + "attn_kv_a_norm.weight", 512, 1, bpw_f32);
        add_hot(v, p + "attn_k_b.weight", 512, 28672, bpw_q8);
        add_hot(v, p + "attn_output.weight", 16384, 6144, bpw_q8);
        if (l < 21) { // 21 layers run the indexer
            add_hot(v, p + "indexer.attn_q_b.weight", 2048, 4096, bpw_q8);
            add_hot(v, p + "indexer.attn_k.weight",   6144, 128, bpw_q8);
            add_hot(v, p + "indexer.k_norm.weight",   128, 1, bpw_f32);
            add_hot(v, p + "indexer.proj.weight",     6144, 32, bpw_f32);
        }
        if (l < 3) {
            add_hot(v, p + "ffn_gate.weight", 6144, 12288, bpw_q8);
            add_hot(v, p + "ffn_up.weight",   6144, 12288, bpw_q8);
            add_hot(v, p + "ffn_down.weight", 12288, 6144, bpw_q8);
        } else {
            add_hot(v, p + "ffn_gate_inp.weight", 6144, n_expert, bpw_bf16);
            add_hot(v, p + "ffn_exp_probs_b.bias", n_expert, 1, bpw_f32);
            add_hot(v, p + "ffn_gate_shexp.weight", 6144, 2048, bpw_q8);
            add_hot(v, p + "ffn_up_shexp.weight",   6144, 2048, bpw_q8);
            add_hot(v, p + "ffn_down_shexp.weight", 2048, 6144, bpw_q8);
            add_experts(v, p + "ffn_gate_exps.weight", 6144, 2048, n_expert, top_k, bpw_q4k);
            add_experts(v, p + "ffn_up_exps.weight",   6144, 2048, n_expert, top_k, bpw_q4k);
            add_experts(v, p + "ffn_down_exps.weight", 2048, 6144, n_expert, top_k, bpw_q4k);
        }
    }
    return v;
}

// small dense-ish model that fits replicated everywhere
static std::vector<llama_numa_tensor> make_small() {
    std::vector<llama_numa_tensor> v;
    add_hot(v, "token_embd.weight", 4096, 65536, 16.0);
    add_hot(v, "output.weight",     4096, 65536, 16.0);
    for (int l = 0; l < 8; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_hot(v, p + "attn_norm.weight", 4096, 1, 32.0);
        add_hot(v, p + "attn_q.weight", 4096, 4096, 8.5);
        add_hot(v, p + "attn_k.weight", 4096, 1024, 8.5);
        add_hot(v, p + "attn_v.weight", 4096, 1024, 8.5);
        add_hot(v, p + "attn_output.weight", 4096, 4096, 8.5);
        add_hot(v, p + "ffn_norm.weight", 4096, 1, 32.0);
        add_hot(v, p + "ffn_gate.weight", 4096, 11008, 8.5);
        add_hot(v, p + "ffn_up.weight",   4096, 11008, 8.5);
        add_hot(v, p + "ffn_down.weight", 11008, 4096, 8.5);
    }
    return v;
}

// -------------------------------------------------------------------------------------------------
// fake profiles
// -------------------------------------------------------------------------------------------------

static std::vector<llama_numa_profile_node> make_nodes(int n, uint64_t mem_bytes) {
    std::vector<llama_numa_profile_node> nodes;
    for (int i = 0; i < n; ++i) {
        llama_numa_profile_node node;
        node.id = i;
        node.mem_bytes = mem_bytes;
        nodes.push_back(node);
    }
    return nodes;
}

static std::vector<std::vector<int32_t> > make_distance(int n) {
    std::vector<std::vector<int32_t> > d((size_t) n, std::vector<int32_t>((size_t) n, 20));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            if (i == k) {
                d[i][k] = 10;
            } else if (std::abs(i - k) == 2) {
                d[i][k] = 30;  // the diagonal socket pair is two QPI hops away
            }
        }
    }
    return d;
}

// -------------------------------------------------------------------------------------------------
// invariants
// -------------------------------------------------------------------------------------------------

static void check_invariants(const llama_numa_plan & plan, const char * what, int n_nodes, uint64_t model_bytes) {
    CHECK(plan.n_nodes == n_nodes);
    CHECK(plan.model_bytes == model_bytes);
    CHECK(plan.items.size() > 0);

    uint64_t capacity = 0;
    for (size_t t = 0; t < plan.items.size(); ++t) {
        const llama_numa_plan_item & it = plan.items[t];
        CHECK(it.node_bytes.size() == (size_t) n_nodes);
        CHECK(it.node_tg_bytes.size() == (size_t) n_nodes);
        uint64_t sum = 0;
        for (int i = 0; i < n_nodes; ++i) {
            sum += it.node_bytes[i];
        }
        if (it.placement == LLAMA_NUMA_PLACE_REPLICATE) {
            CHECKF(it.copies == (uint32_t) n_nodes, "%s: %s copies %u", what, it.name.c_str(), it.copies);
            CHECKF(sum == it.bytes * (uint64_t) n_nodes, "%s: %s replicated bytes", what, it.name.c_str());
            for (int i = 0; i < n_nodes; ++i) {
                CHECKF(it.node_bytes[i] == it.bytes, "%s: %s node %d", what, it.name.c_str(), i);
            }
        } else if (it.placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
            // task 024: each expert lives on exactly `copies` nodes, the primary holder first
            CHECKF(it.copies >= 1, "%s: %s copies %u", what, it.name.c_str(), it.copies);
            CHECKF(it.expert_copies == it.copies, "%s: %s expert_copies %u", what, it.name.c_str(),
                    it.expert_copies);
            CHECKF(sum == it.bytes * (uint64_t) it.copies, "%s: %s placed %u times: %llu of %llu bytes",
                    what, it.name.c_str(), it.copies, (unsigned long long) sum,
                    (unsigned long long) (it.bytes * (uint64_t) it.copies));
            CHECK(it.expert_owner.size() == (size_t) it.n_experts);
            CHECK(it.expert_holders.size() == (size_t) it.n_experts * (size_t) it.expert_copies);
            for (size_t e = 0; e < (size_t) it.n_experts && it.expert_copies > 0; ++e) {
                for (uint32_t j = 0; j < it.expert_copies; ++j) {
                    const int32_t node = it.expert_holders[e * (size_t) it.expert_copies + (size_t) j];
                    CHECKF(node >= 0 && node < n_nodes, "%s: %s expert %zu holder %d", what,
                            it.name.c_str(), e, node);
                    for (uint32_t k = 0; k < j; ++k) {
                        CHECKF(it.expert_holders[e * (size_t) it.expert_copies + (size_t) k] != node,
                                "%s: %s expert %zu has node %d twice", what, it.name.c_str(), e, node);
                    }
                    if (j == 0) {
                        CHECKF(it.expert_owner[e] == node, "%s: %s expert %zu owner", what,
                                it.name.c_str(), e);
                    }
                }
            }
        } else {
            CHECKF(it.copies == 1, "%s: %s copies %u", what, it.name.c_str(), it.copies);
            CHECKF(sum == it.bytes, "%s: %s placed once: %llu of %llu bytes", what, it.name.c_str(),
                    (unsigned long long) sum, (unsigned long long) it.bytes);
        }
        if (it.placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
            uint64_t rows = 0;
            for (int i = 0; i < n_nodes; ++i) {
                CHECK(it.first_row[i] == rows);
                rows += it.n_rows[i];
            }
            CHECK(rows == it.n_rows_of_table);
        }
        capacity += sum;
    }

    uint64_t used = 0;
    for (int i = 0; i < n_nodes; ++i) {
        used += plan.node_used_bytes[i];
        if (plan.feasible) {
            CHECKF(plan.node_used_bytes[i] <= plan.node_budget_bytes[i], "%s: node %d over budget: %llu > %llu",
                    what, i, (unsigned long long) plan.node_used_bytes[i],
                    (unsigned long long) plan.node_budget_bytes[i]);
        }
        CHECK(plan.node_used_bytes[i] + plan.node_free_bytes[i] >= plan.node_budget_bytes[i] ||
              plan.node_used_bytes[i] > plan.node_budget_bytes[i]);
    }
    CHECKF(used == capacity, "%s: used %llu != capacity %llu", what, (unsigned long long) used,
            (unsigned long long) capacity);
    // replicated experts add (copies - 1) extra copies on top of one of every tensor
    uint64_t extra_copies = 0;
    for (size_t t = 0; t < plan.items.size(); ++t) {
        const llama_numa_plan_item & it = plan.items[t];
        if (it.placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS && it.copies > 1) {
            extra_copies += (uint64_t) (it.copies - 1) * it.bytes;
        }
    }
    CHECKF(capacity == model_bytes + (uint64_t) (n_nodes - 1) * plan.replicated_bytes + extra_copies,
            "%s: capacity %llu != model %llu + %d x replicated %llu + %llu", what,
            (unsigned long long) capacity, (unsigned long long) model_bytes, n_nodes - 1,
            (unsigned long long) plan.replicated_bytes, (unsigned long long) extra_copies);
    CHECK(plan.replicated_bytes + plan.sharded_bytes + plan.interleaved_bytes == plan.model_bytes);
    CHECK(plan.feasible == (plan.over_budget_bytes == 0));

    if (plan.sharded_bytes > 0) {
        CHECKF(plan.expert_imbalance_bp <= 200, "%s: expert imbalance %u bp", what, plan.expert_imbalance_bp);
    }
    if (n_nodes == 1) {
        CHECK(plan.tg_expert_cross_bytes == 0);
        CHECK(plan.tg_engram_cross_bytes == 0);
        CHECK(plan.tg_reduce_bytes == 0);
    }
}

static const llama_numa_plan_item * find_item(const llama_numa_plan & plan, const std::string & name) {
    for (size_t i = 0; i < plan.items.size(); ++i) {
        if (plan.items[i].name == name) {
            return &plan.items[i];
        }
    }
    return nullptr;
}

static double gb(uint64_t v) {
    return (double) v / 1e9;
}

static bool near_rel(double a, double b, double rel) {
    return std::fabs(a - b) <= rel * std::fabs(b);
}

static uint64_t max_of(const std::vector<uint64_t> & v) {
    uint64_t m = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        m = std::max(m, v[i]);
    }
    return m;
}

static bool has_note(const llama_numa_plan & plan, const char * needle) {
    for (size_t i = 0; i < plan.notes.size(); ++i) {
        if (plan.notes[i].find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

// -------------------------------------------------------------------------------------------------
// tests
// -------------------------------------------------------------------------------------------------

static void plan_or_die(const std::vector<llama_numa_profile_node> &  nodes,
                        const std::vector<std::vector<int32_t> > &    distance,
                        const std::vector<llama_numa_tensor> &        tensors,
                        const llama_numa_plan_params &                params,
                        llama_numa_plan &                             plan) {
    std::string err;
    const bool ok = llama_numa_plan_compute(nodes, distance, tensors, params, plan, err);
    CHECKF(ok, "planner failed: %s", err.c_str());
    if (!ok) {
        std::exit(1);
    }
}

static uint64_t total_bytes(const std::vector<llama_numa_tensor> & t) {
    uint64_t n = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        n += t[i].bytes;
    }
    return n;
}

static void print_compact(const char * what, const llama_numa_plan & plan) {
    uint64_t used_max = 0;
    std::string per_node;
    char buf[96];
    for (int i = 0; i < plan.n_nodes; ++i) {
        used_max = std::max(used_max, plan.node_used_bytes[i]);
        std::snprintf(buf, sizeof(buf), "%s%.1f", i ? "/" : "",
                100.0 * (double) plan.node_used_bytes[i] / (double) plan.node_budget_bytes[i]);
        per_node += buf;
    }
    std::printf("  %-42s %7.1f GiB model, %7.1f GiB/node (max), replicated %6.1f%%, node fill %s%%  %s\n",
            what, (double) plan.model_bytes / (1024.0 * 1024.0 * 1024.0),
            (double) used_max / (1024.0 * 1024.0 * 1024.0),
            100.0 * (double) plan.replicated_bytes / (double) plan.model_bytes,
            per_node.c_str(), plan.feasible ? "fits" : "DOES NOT FIT");
}

// D26 as stated (~150 GB file) and the question the planner has to answer: can everything be
// replicated? Only without the 202.8 GB Engram table.
static void test_dsv41_replication_limit() {
    const std::vector<llama_numa_tensor> backbone150 = make_dsv41(false, 2.06);  // ~150 GB backbone
    const std::vector<llama_numa_tensor> full150     = make_dsv41(true,  2.06);  // + Engram table
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 3200;
    params.n_ctx = 131072;
    params.expert_replicas = 1;   // the v1 plan of task 010

    std::printf("\nDSV4.1 replication limit, target profile (4 x 256 GB), ctx 131072:\n");

    llama_numa_plan p_backbone;
    plan_or_die(nodes, dist, backbone150, params, p_backbone);
    check_invariants(p_backbone, "dsv41-backbone150/4x256", 4, total_bytes(backbone150));
    CHECK(p_backbone.feasible);
    CHECK(p_backbone.replicated_bytes == p_backbone.model_bytes);   // four copies fit
    // a fully replicated MoE still reads only the top-k experts per token: the modelled traffic
    // must be a small fraction of the model, not one full copy per token
    uint64_t backbone_tg = 0;
    for (size_t i = 0; i < p_backbone.node_tg_local_bytes.size(); ++i) {
        backbone_tg += p_backbone.node_tg_local_bytes[i];
    }
    CHECKF(backbone_tg * 4 < p_backbone.model_bytes, "replicated expert traffic is too high: %llu of %llu",
            (unsigned long long) backbone_tg, (unsigned long long) p_backbone.model_bytes);
    print_compact("backbone ~150 GB, no Engram table", p_backbone);

    llama_numa_plan p_full;
    plan_or_die(nodes, dist, full150, params, p_full);
    check_invariants(p_full, "dsv41-full150/4x256", 4, total_bytes(full150));
    CHECK(p_full.feasible);
    CHECK(p_full.replicated_bytes < p_full.model_bytes);
    const llama_numa_plan_item * tab = find_item(p_full, "per_layer_token_embd.weight");
    CHECK(tab != nullptr && tab->placement == LLAMA_NUMA_PLACE_SHARD_ROWS);
    print_compact("backbone ~150 GB + 202.8 GB Engram table", p_full);
}


static void test_classify() {
    const int64_t ne_exps[4]  = {5120, 2304, 384, 1};
    const int64_t ne_shexp[4] = {5120, 2304, 1, 1};
    const int64_t ne_tab[4]   = {256, 786432000, 1, 1};

    CHECK(llama_numa_classify("blk.7.ffn_gate_exps.weight", ne_exps)  == LLAMA_NUMA_ROLE_EXPERT);
    CHECK(llama_numa_classify("blk.7.ffn_up_exps.weight",   ne_exps)  == LLAMA_NUMA_ROLE_EXPERT);
    CHECK(llama_numa_classify("blk.7.ffn_down_exps.weight", ne_exps)  == LLAMA_NUMA_ROLE_EXPERT);
    CHECK(llama_numa_classify("blk.7.ffn_up_shexp.weight",  ne_shexp) == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("blk.7.ffn_gate_chexps.weight", ne_exps) == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("per_layer_token_embd.weight", ne_tab)  == LLAMA_NUMA_ROLE_ENGRAM_TABLE);
    CHECK(llama_numa_classify("blk.7.engram_kv.weight", ne_shexp)     == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("blk.7.hc_attn_fn.weight", ne_shexp)    == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("blk.7.indexer.proj.weight", ne_shexp)  == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("token_embd.weight", ne_shexp)          == LLAMA_NUMA_ROLE_HOT);
    CHECK(llama_numa_classify("output.weight", ne_shexp)              == LLAMA_NUMA_ROLE_HOT);
    std::printf("classify: ok\n");
}

static void test_dsv41_target(const std::vector<llama_numa_tensor> & tensors) {
    uint64_t model_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        model_bytes += tensors[i].bytes;
    }

    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 3200;
    params.n_ctx   = 131072;
    params.model_arch  = "deepseek41";
    params.model_label = "DSV4.1-shaped (native dtypes)";
    params.expert_replicas = 1;   // v1 plan; the x2 plan is test_expert_replication()

    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "dsv41/4x256", 4, model_bytes);

    CHECK(plan.feasible);
    CHECK(plan.replicated_bytes > 0);
    CHECK(plan.replicated_bytes < plan.model_bytes / 2);
    CHECK(plan.sharded_bytes > 0);
    CHECK(plan.interleaved_bytes == 0);
    CHECK(plan.expert_imbalance_bp <= 200);

    const llama_numa_plan_item * exps = find_item(plan, "blk.3.ffn_gate_exps.weight");
    CHECK(exps != nullptr);
    if (exps != nullptr) {
        CHECK(exps->placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS);
        CHECK(exps->n_experts == 384);
        CHECK(exps->top_k == 6);
    }
    const llama_numa_plan_item * attn = find_item(plan, "blk.3.attn_q_b.weight");
    CHECK(attn != nullptr && attn->placement == LLAMA_NUMA_PLACE_REPLICATE);
    const llama_numa_plan_item * shexp = find_item(plan, "blk.3.ffn_down_shexp.weight");
    CHECK(shexp != nullptr && shexp->placement == LLAMA_NUMA_PLACE_REPLICATE);
    const llama_numa_plan_item * tab = find_item(plan, "per_layer_token_embd.weight");
    CHECK(tab != nullptr);
    if (tab != nullptr) {
        // the 201 GB table cannot be replicated next to 72 GB of experts: it is row-sharded
        CHECK(tab->placement == LLAMA_NUMA_PLACE_SHARD_ROWS);
        CHECK(tab->n_rows[0] == tab->n_rows_of_table / 4);
        CHECK(has_note(plan, "random"));
    }

    // two identical runs must produce byte-identical JSON
    llama_numa_plan plan2;
    plan_or_die(nodes, dist, tensors, params, plan2);
    CHECKF(llama_numa_plan_to_json(plan) == llama_numa_plan_to_json(plan2), "dsv41/4x256 not deterministic");

    std::printf("\n=== DSV4.1-shaped, target profile (4 x 256 GB), ctx 131072 ===\n%s",
            llama_numa_plan_to_text(plan).c_str());
}

static void test_dsv41_small_profile(const std::vector<llama_numa_tensor> & tensors) {
    uint64_t model_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        model_bytes += tensors[i].bytes;
    }
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 64000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 3200;
    params.n_ctx = 131072;
    params.model_label = "DSV4.1-shaped on 4 x 64 GB";
    params.expert_replicas = 1;

    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "dsv41/4x64", 4, model_bytes);

    // nothing fits: sharding works for a while, then the interleave fallback, and it is reported
    CHECK(!plan.feasible);
    CHECK(plan.over_budget_bytes > 0);
    CHECK(plan.interleaved_bytes > 0);
    CHECK(!plan.warnings.empty());
}

static void test_glm_target(const std::vector<llama_numa_tensor> & tensors) {
    uint64_t model_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        model_bytes += tensors[i].bytes;
    }
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 97587;   // GLM-5.3 MLA latent + indexer K in BF16
    params.n_ctx = 131072;
    params.model_arch  = "glm-dsa";
    params.model_label = "GLM-5.3-shaped (Q8 dense, Q4_K experts)";
    params.expert_replicas = 1;   // v1 plan; the x2 plan is test_expert_replication();

    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "glm/4x256", 4, model_bytes);

    CHECK(plan.feasible);
    CHECK(plan.replicated_bytes > 0);
    CHECK(plan.sharded_bytes > plan.replicated_bytes * 10);  // experts dominate
    CHECK(plan.interleaved_bytes == 0);
    CHECK(plan.expert_imbalance_bp <= 200);
    CHECK(has_note(plan, "KV reservation"));

    const llama_numa_plan_item * exps = find_item(plan, "blk.40.ffn_down_exps.weight");
    CHECK(exps != nullptr);
    if (exps != nullptr) {
        CHECK(exps->placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS);
        CHECK(exps->n_experts == 256);
        CHECK(exps->top_k == 8);
        // 256 experts over 4 nodes: 64 each, expected bytes identical
        int owners[4] = {0, 0, 0, 0};
        for (size_t e = 0; e < exps->expert_owner.size(); ++e) {
            owners[exps->expert_owner[e]]++;
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(owners[i] == 64);
        }
    }
    const llama_numa_plan_item * dense = find_item(plan, "blk.1.ffn_gate.weight");
    CHECK(dense != nullptr && dense->placement == LLAMA_NUMA_PLACE_REPLICATE);

    // shard-experts-first must reach the same placement here (replication does not fit anyway)
    llama_numa_plan_params p2 = params;
    p2.preference = LLAMA_NUMA_PREFER_SHARD_EXPERTS;
    llama_numa_plan plan_shard;
    plan_or_die(nodes, dist, tensors, p2, plan_shard);
    CHECK(plan_shard.feasible);
    CHECK(plan_shard.node_used_bytes == plan.node_used_bytes);
    CHECK(llama_numa_plan_to_json(plan_shard).size() > 0);

    std::printf("\n=== GLM-5.3-shaped, target profile (4 x 256 GB), ctx 131072 ===\n%s",
            llama_numa_plan_to_text(plan).c_str());
}

static void test_glm_small_profile(const std::vector<llama_numa_tensor> & tensors) {
    uint64_t model_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        model_bytes += tensors[i].bytes;
    }
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 64000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 97587;
    params.n_ctx = 131072;
    params.model_label = "GLM-5.3-shaped on 4 x 64 GB";
    params.expert_replicas = 1;

    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "glm/4x64", 4, model_bytes);
    CHECK(!plan.feasible);
    CHECK(plan.over_budget_bytes > 0);
}

static void test_small_models() {
    const std::vector<llama_numa_tensor> tensors = make_small();
    uint64_t model_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        model_bytes += tensors[i].bytes;
    }

    // 4 x 64 GB: everything replicated
    {
        const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 64000000000ULL);
        const std::vector<std::vector<int32_t> >   dist  = make_distance(4);
        llama_numa_plan_params params;
        params.kv_bytes_per_token = 3200;
        params.n_ctx = 131072;
        params.model_label = "small model on 4 x 64 GB";

        llama_numa_plan plan;
        plan_or_die(nodes, dist, tensors, params, plan);
        check_invariants(plan, "small/4x64", 4, model_bytes);
        CHECK(plan.feasible);
        CHECK(plan.replicated_bytes == plan.model_bytes);
        CHECK(plan.sharded_bytes == 0);
        CHECK(plan.interleaved_bytes == 0);
        CHECK(has_note(plan, "fits replicated"));
        for (size_t t = 0; t < plan.items.size(); ++t) {
            CHECK(plan.items[t].placement == LLAMA_NUMA_PLACE_REPLICATE);
            CHECK(plan.items[t].copies == 4);
        }
        // the embedding lookup must not be charged as a full table read per token
        const llama_numa_plan_item * embd = find_item(plan, "token_embd.weight");
        CHECK(embd != nullptr && embd->bytes / 1000 > embd->node_tg_bytes[0]);
    }

    // 1 x 256 GB: everything local, no cross-node traffic, every tensor on node 0
    {
        const std::vector<llama_numa_profile_node> nodes = make_nodes(1, 256000000000ULL);
        const std::vector<std::vector<int32_t> >   dist  = make_distance(1);
        llama_numa_plan_params params;
        params.model_label = "small model on 1 node";

        llama_numa_plan plan;
        plan_or_die(nodes, dist, tensors, params, plan);
        check_invariants(plan, "small/1x256", 1, model_bytes);
        CHECK(plan.feasible);
        CHECK(plan.node_used_bytes.size() == 1);
        for (size_t t = 0; t < plan.items.size(); ++t) {
            const llama_numa_plan_item & it = plan.items[t];
            CHECK(it.node_bytes[0] == it.bytes);
            CHECK(it.copies == 1);
        }
        CHECK(plan.tg_expert_cross_bytes == 0);
        CHECK(plan.tg_engram_cross_bytes == 0);
        CHECK(plan.tg_reduce_bytes == 0);
    }

    // 1 node with a MoE model: experts shard onto the only node, crosstalk stays zero
    {
        std::vector<llama_numa_tensor> moe;
        add_hot(moe, "token_embd.weight", 4096, 32000, 16.0);
        add_hot(moe, "output.weight",     4096, 32000, 16.0);
        for (int l = 0; l < 4; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add_hot(moe, p + "ffn_gate_inp.weight", 4096, 64, 16.0);
            add_experts(moe, p + "ffn_gate_exps.weight", 4096, 512, 64, 4, 4.5);
            add_experts(moe, p + "ffn_up_exps.weight",   4096, 512, 64, 4, 4.5);
            add_experts(moe, p + "ffn_down_exps.weight", 512, 4096, 64, 4, 4.5);
        }
        uint64_t bytes = 0;
        for (size_t i = 0; i < moe.size(); ++i) {
            bytes += moe[i].bytes;
        }
        const std::vector<llama_numa_profile_node> nodes = make_nodes(1, 256000000000ULL);
        llama_numa_plan_params params;
        params.model_label = "MoE on 1 node";
        llama_numa_plan plan;
        plan_or_die(nodes, make_distance(1), moe, params, plan);
        check_invariants(plan, "moe/1x256", 1, bytes);
        CHECK(plan.feasible);
        const llama_numa_plan_item * exps = find_item(plan, "blk.2.ffn_up_exps.weight");
        CHECK(exps != nullptr);
        if (exps != nullptr) {
            for (size_t e = 0; e < exps->expert_owner.size(); ++e) {
                CHECK(exps->expert_owner[e] == 0);
            }
        }
    }
}

static void test_expert_prior() {
    // measured routing prior hook: all probability on expert 0 must put its bytes on one node
    std::vector<llama_numa_tensor> tensors;
    add_hot(tensors, "token_embd.weight", 4096, 1000, 16.0);
    for (int l = 0; l < 8; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_experts(tensors, p + "ffn_gate_exps.weight", 4096, 2048, 16, 1, 4.5);
        add_experts(tensors, p + "ffn_up_exps.weight",   4096, 2048, 16, 1, 4.5);
        add_experts(tensors, p + "ffn_down_exps.weight", 2048, 4096, 16, 1, 4.5);
    }
    // expert 0 is always picked, the others never: probability vector sums to top_k = 1
    for (size_t t = 0; t < tensors.size(); ++t) {
        if (tensors[t].n_experts == 16) {
            tensors[t].expert_prob.assign(16, 0.0f);
            tensors[t].expert_prob[0] = 1.0f;
        }
    }
    uint64_t bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        bytes += tensors[i].bytes;
    }

    // small nodes: experts cannot be replicated, they have to be sharded
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 2000000000ULL);
    llama_numa_plan_params params;
    params.model_label = "expert prior hook";
    params.expert_replicas = 1;   // one holder per expert: the prior decides the node
    llama_numa_plan plan;
    plan_or_die(nodes, make_distance(4), tensors, params, plan);
    check_invariants(plan, "prior/4x256", 4, bytes);

    const llama_numa_plan_item * exps = find_item(plan, "blk.0.ffn_gate_exps.weight");
    CHECK(exps != nullptr);
    if (exps != nullptr && exps->placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
        // the hot expert is on exactly one node and takes the whole expected traffic
        const uint64_t per_expert = exps->bytes / exps->n_experts;
        const uint64_t hot_node = exps->expert_owner[0];
        CHECK(exps->node_tg_bytes[hot_node] == per_expert);
        for (int i = 0; i < 4; ++i) {
            if (i != (int) hot_node) {
                CHECK(exps->node_tg_bytes[i] == 0);
            }
        }
    }
}


// KV reservation sensitivity (D2: 128K-256K must stay fast). Same model, growing context: the
// budget shrinks by kv_bytes_per_token * n_ctx on every node because attention is replicated.
static void test_context_sensitivity(const std::vector<llama_numa_tensor> & dsv41,
                                     const std::vector<llama_numa_tensor> & glm53) {
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);
    const int64_t ctxs[4] = {0, 131072, 262144, 1048576};

    std::printf("\nKV reservation sensitivity (4 x 256 GB):\n");
    for (int c = 0; c < 4; ++c) {
        llama_numa_plan_params params;
        params.n_ctx = ctxs[c];
        params.model_label = "DSV4.1-shaped";
        params.kv_bytes_per_token = 3200;
        params.expert_replicas = 1;
        llama_numa_plan plan;
        plan_or_die(nodes, dist, dsv41, params, plan);
        check_invariants(plan, "dsv41/ctx", 4, total_bytes(dsv41));
        CHECK(plan.feasible);
        std::string tag = "DSV4.1-shaped, ctx " + std::to_string(ctxs[c]);
        print_compact(tag.c_str(), plan);

        params.model_label = "GLM-5.3-shaped";
        params.kv_bytes_per_token = 97587;
        llama_numa_plan plan_glm;
        plan_or_die(nodes, dist, glm53, params, plan_glm);
        check_invariants(plan_glm, "glm/ctx", 4, total_bytes(glm53));
        CHECK(plan_glm.feasible);
        tag = "GLM-5.3-shaped,   ctx " + std::to_string(ctxs[c]);
        print_compact(tag.c_str(), plan_glm);
    }

    // task 024: what does expert replication x2 cost at a longer context? The KV reservation is per
    // node, so it competes with the second expert copy.
    std::printf("\nKV sensitivity of the x2 expert plan (4 x 256 GB, least-loaded):\n");
    for (int c = 0; c < 4; ++c) {
        for (int m = 0; m < 2; ++m) {
            llama_numa_plan_params params;
            params.n_ctx = ctxs[c];
            params.model_label = m == 0 ? "DSV4.1-shaped" : "GLM-5.3-shaped";
            params.kv_bytes_per_token = m == 0 ? 3200 : 97587;
            llama_numa_plan plan;
            plan_or_die(nodes, dist, m == 0 ? dsv41 : glm53, params, plan);
            check_invariants(plan, "x2/ctx", 4, total_bytes(m == 0 ? dsv41 : glm53));
            CHECK(plan.feasible);
            uint32_t at_hi = 0;
            uint32_t at_lo = 0;
            for (size_t li = 0; li < plan.expert_layers.size(); ++li) {
                if (plan.expert_layers[li].copies == plan.expert_replicas) {
                    ++at_hi;
                } else {
                    ++at_lo;
                }
            }
            char line[160];
            std::snprintf(line, sizeof(line),
                    "  %-16s ctx %7lld  x%u (%u layers at x%u, %u lower)  %.1f GiB/node  %.1f%% fill",
                    m == 0 ? "DSV4.1-shaped" : "GLM-5.3-shaped", (long long) ctxs[c],
                    plan.expert_replicas, at_hi, plan.expert_replicas, at_lo,
                    (double) max_of(plan.node_used_bytes) / (1024.0 * 1024.0 * 1024.0),
                    100.0 * (double) max_of(plan.node_used_bytes) / (double) plan.node_budget_bytes[0]);
            std::printf("%s\n", line);
        }
    }
}

// -------------------------------------------------------------------------------------------------
// task 024: expert replication x r, routing policies, E[max] cross-check against costmodel v2
// -------------------------------------------------------------------------------------------------

// Reference values from tools/costmodel.py v2 (merged #10), i.e. the model that recommended the
// x2 + least-loaded target configuration. Exact E[max] enumeration:
//   python tools/costmodel.py --model dsv41 --profile d26  --ctx 131072 --expert-replicas R --routing P
//   python tools/costmodel.py --model glm53 --profile q4k  --ctx 131072 --expert-replicas R --routing P
// `bytes_experts_per_node` is the busiest node's expected expert read per token (E[max] x per-expert
// bytes); the r=2 local-first values are the README's E[max] table.
static const double CM_DSV41_EMAX_R1         = 2.806624;
static const double CM_DSV41_EMAX_R2         = 2.086218;
static const double CM_DSV41_EMAX_R2_LOCAL   = 3.4579;
static const double CM_DSV41_EXPERT_GB_R1    = 2.1107;
static const double CM_DSV41_EXPERT_GB_R2    = 1.5689;
static const double CM_DSV41_SIZE_GB_R1      = 132.74;   // profile `native` ram/node (KV/N)
static const double CM_DSV41_SIZE_GB_R2      = 204.94;

static const double CM_GLM_EMAX_R1           = 3.512226;
static const double CM_GLM_EMAX_R2           = 2.646171;
static const double CM_GLM_EMAX_R2_LOCAL     = 4.4223;
static const double CM_GLM_EXPERT_GB_R1      = 5.5933;
static const double CM_GLM_EXPERT_GB_R2      = 4.2141;

// one expert group of a layer (the three projections share one holder design)
static const llama_numa_plan_item * find_expert_item(const llama_numa_plan & plan, const std::string & prefix) {
    for (size_t t = 0; t < plan.items.size(); ++t) {
        const llama_numa_plan_item & it = plan.items[t];
        if (it.role == LLAMA_NUMA_ROLE_EXPERT && it.name.compare(0, prefix.size(), prefix) == 0) {
            return &it;
        }
    }
    return nullptr;
}

// task 024: every expert on exactly `copies` distinct nodes, holders balanced over the nodes, and
// each of the two copies of an expert pair lives one QPI hop from the other where the profile knows
// the distance (the cyclic holder design of src/llama-numa-plan.cpp and tools/costmodel.py)
static void check_expert_layout(const llama_numa_plan & plan, const char * what, int n_nodes,
        uint32_t copies) {
    CHECKF(plan.expert_replicas == copies, "%s: plan replicas %u, expected %u", what,
            plan.expert_replicas, copies);
    CHECK(plan.expert_layers.size() > 0);

    for (size_t li = 0; li < plan.expert_layers.size(); ++li) {
        const llama_numa_expert_layer & l = plan.expert_layers[li];
        CHECKF(l.copies == copies, "%s: layer %s has x%u", what, l.key.c_str(), l.copies);
        CHECK(l.emax_experts > 0.0);
        CHECKF(l.emax_bytes > 0, "%s: layer %s emax_bytes 0", what, l.key.c_str());
    }

    // holder counts per node and pair sharing, from the first expert tensor of each layer
    std::map<std::string, std::vector<int32_t> > seen;
    for (size_t t = 0; t < plan.items.size(); ++t) {
        const llama_numa_plan_item & it = plan.items[t];
        if (it.role != LLAMA_NUMA_ROLE_EXPERT || it.copies < 2 || it.expert_holders.empty()) {
            continue;
        }
        const std::string key = it.name.substr(0, it.name.find('.', 4));
        if (seen.count(key) > 0) {
            continue;
        }
        seen[key] = it.expert_holders;

        const uint32_t r = it.expert_copies;
        CHECKF(it.expert_holders.size() == (size_t) it.n_experts * r, "%s: %s holders size", what,
                it.name.c_str());
        std::vector<uint64_t> per_node((size_t) n_nodes, 0);
        std::vector<std::vector<uint64_t> > shared((size_t) n_nodes,
                std::vector<uint64_t>((size_t) n_nodes, 0));
        for (size_t e = 0; e < (size_t) it.n_experts; ++e) {
            for (uint32_t j = 0; j < r; ++j) {
                const int32_t node = it.expert_holders[e * (size_t) r + (size_t) j];
                CHECK(node >= 0 && node < n_nodes);
                per_node[(size_t) node] += 1;
                for (uint32_t k = 0; k < j; ++k) {
                    const int32_t other = it.expert_holders[e * (size_t) r + (size_t) k];
                    shared[(size_t) node][(size_t) other] += 1;
                    shared[(size_t) other][(size_t) node] += 1;
                }
            }
        }
        // byte balance: every node holds r * E / N experts of the layer
        for (int i = 0; i < n_nodes; ++i) {
            const uint64_t expect = (uint64_t) r * (uint64_t) it.n_experts / (uint64_t) n_nodes;
            CHECKF(per_node[(size_t) i] >= expect && per_node[(size_t) i] <= expect + 1,
                    "%s: %s node %d holds %llu experts, expected %llu", what, it.name.c_str(), i,
                    (unsigned long long) per_node[(size_t) i], (unsigned long long) expect);
        }
        // pair balance: the sharing graph is the N-cycle, every edge carries E / N experts and only
        // adjacent nodes share (so every replica pair is one QPI hop apart on the target)
        if (r == 2) {
            const uint64_t expect = (uint64_t) it.n_experts / (uint64_t) n_nodes;
            for (int i = 0; i < n_nodes; ++i) {
                for (int k = 0; k < n_nodes; ++k) {
                    if (i == k) {
                        continue;
                    }
                    const bool adjacent = (i + 1) % n_nodes == k || (k + 1) % n_nodes == i;
                    CHECKF(shared[(size_t) i][(size_t) k] == (adjacent ? expect : 0),
                            "%s: %s nodes %d,%d share %llu experts (expected %llu)", what,
                            it.name.c_str(), i, k, (unsigned long long) shared[(size_t) i][(size_t) k],
                            (unsigned long long) (adjacent ? expect : 0));
                }
            }
        }
    }
    CHECK(seen.size() >= (size_t) plan.expert_layers.size());
}

// one synthetic model per call, so the printout below can be read as the section 7 table of
// docs/research/numa-plan.md
struct repl_case {
    const char *                     what;
    const std::vector<llama_numa_tensor> * tensors;
    uint64_t                         kv_per_token;
    const char *                     arch;
    double                           cm_emax_r1;
    double                           cm_emax_r2;
    double                           cm_expert_gb_r1;
    double                           cm_expert_gb_r2;
    double                           cm_size_gb_r1;
    double                           cm_size_gb_r2;
};

static void run_repl_case(const repl_case & c,
        const std::vector<llama_numa_profile_node> & nodes,
        const std::vector<std::vector<int32_t> > &   dist) {
    const uint64_t model_bytes = total_bytes(*c.tensors);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = c.kv_per_token;
    params.n_ctx        = 131072;
    params.model_arch   = c.arch;
    params.model_label  = c.what;

    // ---- r = 1: exactly the task-010 plan, E[max] and per-expert bytes of costmodel v2 ----
    llama_numa_plan_params p1 = params;
    p1.expert_replicas = 1;
    llama_numa_plan plan1;
    plan_or_die(nodes, dist, *c.tensors, p1, plan1);
    check_invariants(plan1, "repl/r1", 4, model_bytes);
    CHECK(plan1.feasible);
    CHECK(plan1.expert_replicas == 1);
    CHECKF(near_rel(plan1.tg_expert_emax_bytes / 1e9, c.cm_expert_gb_r1, 0.01),
            "%s r1: E[max] expert bytes/token %.4f GB, costmodel %.4f", c.what,
            plan1.tg_expert_emax_bytes / 1e9, c.cm_expert_gb_r1);
    for (size_t li = 0; li < plan1.expert_layers.size(); ++li) {
        CHECKF(near_rel(plan1.expert_layers[li].emax_experts, c.cm_emax_r1, 1e-6),
                "%s r1 layer %s: E[max] %.6f, costmodel %.6f", c.what,
                plan1.expert_layers[li].key.c_str(), plan1.expert_layers[li].emax_experts,
                c.cm_emax_r1);
        CHECK(plan1.expert_layers[li].copies == 1);
    }
    for (size_t t = 0; t < plan1.items.size(); ++t) {
        const llama_numa_plan_item & it = plan1.items[t];
        if (it.role == LLAMA_NUMA_ROLE_EXPERT && it.placement != LLAMA_NUMA_PLACE_INTERLEAVE) {
            CHECKF(it.expert_copies == 1, "%s r1: %s x%u", c.what, it.name.c_str(), it.expert_copies);
            CHECK(it.expert_holders.size() == (size_t) it.n_experts);
            for (size_t e = 0; e < it.expert_holders.size(); ++e) {
                CHECK(it.expert_holders[e] == it.expert_owner[e]);
            }
        }
    }
    // with one holder per expert every routing policy is the same plan
    llama_numa_plan_params p1o = p1;
    p1o.routing = LLAMA_NUMA_ROUTE_OWNER;
    llama_numa_plan_params p1l = p1;
    p1l.routing = LLAMA_NUMA_ROUTE_LOCAL_FIRST;
    llama_numa_plan plan1o;
    llama_numa_plan plan1l;
    plan_or_die(nodes, dist, *c.tensors, p1o, plan1o);
    plan_or_die(nodes, dist, *c.tensors, p1l, plan1l);
    CHECK(plan1o.node_used_bytes == plan1.node_used_bytes);
    CHECK(plan1l.node_used_bytes == plan1.node_used_bytes);
    CHECK(plan1o.tg_expert_emax_bytes == plan1.tg_expert_emax_bytes);
    CHECK(plan1l.tg_expert_emax_bytes == plan1.tg_expert_emax_bytes);
    CHECK(plan1l.node_expert_bytes == plan1.node_expert_bytes);

    // ---- r = 2 least-loaded: the recommended configuration of costmodel v2 ----
    llama_numa_plan plan2;
    plan_or_die(nodes, dist, *c.tensors, params, plan2);
    check_invariants(plan2, "repl/r2", 4, model_bytes);
    CHECK(plan2.feasible);
    CHECK(plan2.routing == LLAMA_NUMA_ROUTE_LEAST_LOADED);
    check_expert_layout(plan2, "repl/r2", 4, 2);
    CHECKF(near_rel(plan2.tg_expert_emax_bytes / 1e9, c.cm_expert_gb_r2, 0.01),
            "%s r2: E[max] expert bytes/token %.4f GB, costmodel %.4f", c.what,
            plan2.tg_expert_emax_bytes / 1e9, c.cm_expert_gb_r2);
    for (size_t li = 0; li < plan2.expert_layers.size(); ++li) {
        CHECKF(near_rel(plan2.expert_layers[li].emax_experts, c.cm_emax_r2, 1e-6),
                "%s r2 layer %s: E[max] %.6f, costmodel %.6f", c.what,
                plan2.expert_layers[li].key.c_str(), plan2.expert_layers[li].emax_experts,
                c.cm_emax_r2);
        CHECKF(std::string(plan2.expert_layers[li].emax_method) == "exact-sequence",
                "%s r2 layer %s: E[max] method %s", c.what, plan2.expert_layers[li].key.c_str(),
                plan2.expert_layers[li].emax_method.c_str());
    }
    // every node holds r * E / N experts -> identical expert bytes on all nodes, and the per-node
    // expert bytes are r/N of the one-copy total
    CHECKF(plan2.expert_balance_bp == 0, "%s r2: expert balance %u bp", c.what, plan2.expert_balance_bp);
    const uint64_t expect_expert_bytes = 2 * plan2.expert_bytes / 4;
    for (int i = 0; i < plan2.n_nodes; ++i) {
        CHECKF(near_rel(gb(plan2.node_expert_bytes[(size_t) i]), gb(expect_expert_bytes), 0.001),
                "%s r2: node %d expert bytes %.3f GB, expected %.3f", c.what, i,
                gb(plan2.node_expert_bytes[(size_t) i]), gb(expect_expert_bytes));
    }
    // the cost model charges KV/N, the planner a full KV copy per node (attention is replicated)
    const double expect_r2 = c.cm_size_gb_r2 + 0.75 * (double) plan2.kv_bytes_per_node / 1e9;
    CHECKF(near_rel(gb(max_of(plan2.node_used_bytes)), expect_r2, 0.03),
            "%s r2: per node %.2f GB, costmodel %.2f GB", c.what,
            gb(max_of(plan2.node_used_bytes)), expect_r2);
    const double expect_r1 = c.cm_size_gb_r1 + 0.75 * (double) plan1.kv_bytes_per_node / 1e9;
    CHECKF(near_rel(gb(max_of(plan1.node_used_bytes)), expect_r1, 0.03),
            "%s r1: per node %.2f GB, costmodel %.2f GB", c.what,
            gb(max_of(plan1.node_used_bytes)), expect_r1);

    // determinism, and both routing and replica count are visible in the JSON
    llama_numa_plan plan2b;
    plan_or_die(nodes, dist, *c.tensors, params, plan2b);
    const std::string json = llama_numa_plan_to_json(plan2);
    CHECK(json == llama_numa_plan_to_json(plan2b));
    CHECK(json.find("\"routing\": \"least-loaded\"") != std::string::npos);
    CHECK(json.find("\"holders\"") != std::string::npos);
    CHECK(json.find("\"emax\"") != std::string::npos);

    std::printf("  %-46s r1: %6.2f GB/node, %6.2f%% fill, E[max] %.3f, %5.3f GB/token experts\n",
            c.what, gb(max_of(plan1.node_used_bytes)),
            100.0 * (double) max_of(plan1.node_used_bytes) / (double) plan1.node_budget_bytes[0],
            plan1.expert_layers.empty() ? 0.0 : plan1.expert_layers[0].emax_experts,
            plan1.tg_expert_emax_bytes / 1e9);
    std::printf("  %-46s r2: %6.2f GB/node, %6.2f%% fill, E[max] %.3f, %5.3f GB/token experts\n",
            "", gb(max_of(plan2.node_used_bytes)),
            100.0 * (double) max_of(plan2.node_used_bytes) / (double) plan2.node_budget_bytes[0],
            plan2.expert_layers.empty() ? 0.0 : plan2.expert_layers[0].emax_experts,
            plan2.tg_expert_emax_bytes / 1e9);
}

static void test_expert_replication(const std::vector<llama_numa_tensor> & dsv41_native,
                                    const std::vector<llama_numa_tensor> & dsv41_d26,
                                    const std::vector<llama_numa_tensor> & glm53) {
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    std::printf("\nexpert replication, target profile (4 x 256 GB), ctx 131072:\n");
    const repl_case cases[3] = {
        { "DSV4.1 native (MXFP4 experts, FP8 dense)", &dsv41_native, 3200, "deepseek41",
          CM_DSV41_EMAX_R1, CM_DSV41_EMAX_R2, CM_DSV41_EXPERT_GB_R1, CM_DSV41_EXPERT_GB_R2,
          CM_DSV41_SIZE_GB_R1, CM_DSV41_SIZE_GB_R2 },
        { "DSV4.1 D26 (q8 dense, MXFP4 experts)", &dsv41_d26, 3200, "deepseek41",
          CM_DSV41_EMAX_R1, CM_DSV41_EMAX_R2, CM_DSV41_EXPERT_GB_R1, CM_DSV41_EXPERT_GB_R2,
          CM_DSV41_SIZE_GB_R1, CM_DSV41_SIZE_GB_R2 },
        { "GLM-5.3 (Q8 dense, Q4_K experts)", &glm53, 97587, "glm-dsa",
          CM_GLM_EMAX_R1, CM_GLM_EMAX_R2, CM_GLM_EXPERT_GB_R1, CM_GLM_EXPERT_GB_R2,
          115.73, 217.65 },
    };
    for (int i = 0; i < 3; ++i) {
        run_repl_case(cases[i], nodes, dist);
    }
}

// routing policies and a replica count that the budget does not allow (target profile)
static void test_expert_policies(const std::vector<llama_numa_tensor> & dsv41) {
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);
    const uint64_t model_bytes = total_bytes(dsv41);

    llama_numa_plan_params params;
    params.kv_bytes_per_token = 3200;
    params.n_ctx = 131072;
    params.model_label = "DSV4.1-shaped, policies";

    // owner: replication is not used, so E[max] stays at the r = 1 value and the bytes are the same
    llama_numa_plan p_owner;
    params.routing = LLAMA_NUMA_ROUTE_OWNER;
    plan_or_die(nodes, dist, dsv41, params, p_owner);
    check_invariants(p_owner, "policy/owner", 4, model_bytes);
    CHECK(p_owner.expert_replicas == 2);
    for (size_t li = 0; li < p_owner.expert_layers.size(); ++li) {
        CHECKF(near_rel(p_owner.expert_layers[li].emax_experts, CM_DSV41_EMAX_R1, 1e-6),
                "owner layer %s: E[max] %.6f", p_owner.expert_layers[li].key.c_str(),
                p_owner.expert_layers[li].emax_experts);
        CHECK(std::string(p_owner.expert_layers[li].emax_method) == "exact-owner");
    }

    // local-first: the token's home node takes what it holds, which overloads the primaries -
    // worse than owner at x2 (costmodel README E[max] table), so the plan warns about it
    llama_numa_plan p_local;
    params.routing = LLAMA_NUMA_ROUTE_LOCAL_FIRST;
    plan_or_die(nodes, dist, dsv41, params, p_local);
    check_invariants(p_local, "policy/local", 4, model_bytes);
    CHECKF(near_rel(p_local.expert_layers[0].emax_experts, CM_DSV41_EMAX_R2_LOCAL, 0.01),
            "local-first r2: E[max] %.4f, costmodel %.4f", p_local.expert_layers[0].emax_experts,
            CM_DSV41_EMAX_R2_LOCAL);
    bool warned = false;
    for (size_t i = 0; i < p_local.warnings.size(); ++i) {
        if (p_local.warnings[i].find("local-first") != std::string::npos) {
            warned = true;
        }
    }
    CHECK(warned);

    // x4 requested on the target: the budget only allows x2, and the plan says so (no x3/x2 mix)
    llama_numa_plan p_four;
    params.routing = LLAMA_NUMA_ROUTE_LEAST_LOADED;
    params.expert_replicas = 4;
    plan_or_die(nodes, dist, dsv41, params, p_four);
    check_invariants(p_four, "policy/x4", 4, model_bytes);
    CHECK(p_four.feasible);
    CHECK(p_four.expert_replicas_requested == 4);
    CHECKF(p_four.expert_replicas == 2, "x4 requested: plan replicas %u", p_four.expert_replicas);
    CHECK(p_four.routing == LLAMA_NUMA_ROUTE_LEAST_LOADED);
    check_expert_layout(p_four, "policy/x4", 4, 2);
    CHECK(p_four.node_used_bytes == p_owner.node_used_bytes);   // same placement bytes
}

// few experts and a huge Engram table: r = N fits, so every node holds every expert and the
// natural implementation row-splits an active expert (E[max] = top_k / N, costmodel `row-split`)
static std::vector<llama_numa_tensor> make_wide_engram() {
    std::vector<llama_numa_tensor> v;
    add_hot(v, "token_embd.weight",  4096, 32000, 16.0);
    add_hot(v, "output.weight",      4096, 32000, 16.0);
    add_hot(v, "blk.0.attn_output.weight", 100000, 75000, 32.0);  // 30 GB replicated
    add_engram_table(v, 1562500000ULL, 256, 8.0);                 // 400 GB, row-sharded
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_hot(v, p + "ffn_gate_inp.weight", 4096, 64, 16.0);
        add_experts_sized(v, p + "ffn_gate_exps.weight", 4096, 64, 4, 320000000ULL);  // 20.5 GB
        add_experts_sized(v, p + "ffn_up_exps.weight",   4096, 64, 4, 320000000ULL);  // 20.5 GB
    }
    return v;
}

static void test_expert_replicas_all_nodes() {
    const std::vector<llama_numa_tensor> tensors = make_wide_engram();
    const uint64_t model_bytes = total_bytes(tensors);
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 256000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.model_label      = "every node holds every expert";
    params.expert_replicas  = 4;   // the budget allows r = N here -> experts replicated

    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "wide/r4", 4, model_bytes);
    CHECK(plan.feasible);
    CHECKF(plan.expert_replicas == 4, "r = nodes plan: replicas %u", plan.expert_replicas);

    const llama_numa_plan_item * exps = find_item(plan, "blk.0.ffn_gate_exps.weight");
    CHECK(exps != nullptr);
    if (exps != nullptr) {
        CHECK(exps->placement == LLAMA_NUMA_PLACE_REPLICATE);
        CHECK(exps->copies == 4);
        CHECK(exps->expert_copies == 4);
        CHECK(exps->expert_holders.size() == (size_t) exps->n_experts * 4);
        for (size_t e = 0; e < (size_t) exps->n_experts; ++e) {
            int holders = 0;
            for (int j = 0; j < 4; ++j) {
                holders |= 1 << exps->expert_holders[e * 4 + (size_t) j];
            }
            CHECKF(holders == 0xF, "expert %zu holders %d", e, holders);
        }
    }
    CHECK(plan.expert_layers.size() == 2);
    for (size_t li = 0; li < plan.expert_layers.size(); ++li) {
        CHECK(plan.expert_layers[li].copies == 4);
        CHECKF(near_rel(plan.expert_layers[li].emax_experts, 1.0, 1e-6),
                "row-split E[max] %.4f, expected top_k / nodes = 4 / 4 = 1",
                plan.expert_layers[li].emax_experts);
        CHECK(std::string(plan.expert_layers[li].emax_method) == "row-split");
    }
    for (int i = 0; i < plan.n_nodes; ++i) {
        CHECK(plan.node_expert_bytes[(size_t) i] == plan.expert_bytes);
    }

    // local-first with every node holding every expert puts the whole top-k on the token's home
    // node: E[max] = top_k (costmodel v2 r=4 local-first = 6.0 for DSV4.1)
    llama_numa_plan_params p_local = params;
    p_local.routing = LLAMA_NUMA_ROUTE_LOCAL_FIRST;
    llama_numa_plan plan_local;
    plan_or_die(nodes, dist, tensors, p_local, plan_local);
    CHECKF(near_rel(plan_local.expert_layers[0].emax_experts, 4.0, 1e-6),
            "local-first row-split E[max] %.4f", plan_local.expert_layers[0].emax_experts);
    CHECK(plan_local.node_used_bytes == plan.node_used_bytes);
}

// 4 x 64 GB: one expert copy fits, two do not fit everywhere -> per-layer degrade (largest first)
static std::vector<llama_numa_tensor> make_moe_ladder() {
    std::vector<llama_numa_tensor> v;
    add_hot(v, "token_embd.weight", 4096, 16000, 16.0);
    add_hot(v, "output.weight",     4096, 16000, 16.0);
    for (int l = 0; l < 6; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_hot(v, p + "attn_norm.weight", 4096, 1, 32.0);
        // blk.0/blk.1 are 50 GB per layer (one copy), blk.2..blk.5 10 GB
        const uint64_t per_expert = l < 2 ? 260000000ULL : 52000000ULL;
        add_experts_sized(v, p + "ffn_gate_exps.weight", 4096, 64, 4, per_expert);
        add_experts_sized(v, p + "ffn_up_exps.weight",   4096, 64, 4, per_expert);
        add_experts_sized(v, p + "ffn_down_exps.weight", 4096, 64, 4, per_expert);
    }
    return v;
}

static void test_expert_degrade() {
    const std::vector<llama_numa_tensor> tensors = make_moe_ladder();
    const uint64_t model_bytes = total_bytes(tensors);
    const std::vector<llama_numa_profile_node> nodes = make_nodes(4, 64000000000ULL);
    const std::vector<std::vector<int32_t> >   dist  = make_distance(4);

    llama_numa_plan_params params;
    params.model_label = "expert replication on 4 x 64 GB";

    // r = 1 fits everywhere (the baseline of task 010)
    llama_numa_plan_params p1 = params;
    p1.expert_replicas = 1;
    llama_numa_plan plan1;
    plan_or_die(nodes, dist, tensors, p1, plan1);
    check_invariants(plan1, "ladder/r1", 4, model_bytes);
    CHECK(plan1.feasible);
    CHECK(plan1.interleaved_bytes == 0);

    // r = 2 does not fit every layer: the largest layers are upgraded first, the rest degrades to x1
    llama_numa_plan plan;
    plan_or_die(nodes, dist, tensors, params, plan);
    check_invariants(plan, "ladder/r2", 4, model_bytes);
    CHECK(plan.feasible);
    CHECK(plan.expert_replicas == 2);
    CHECK(!plan.expert_layers.empty());

    uint32_t at_two = 0;
    uint32_t at_one = 0;
    for (size_t li = 0; li < plan.expert_layers.size(); ++li) {
        if (plan.expert_layers[li].copies == 2) {
            ++at_two;
        } else if (plan.expert_layers[li].copies == 1) {
            ++at_one;
        }
    }
    CHECKF(at_two > 0 && at_one > 0, "ladder: %u layers at x2, %u at x1 (expected a mix)",
            at_two, at_one);
    // the first (largest) layer wins the upgrade; the second large layer cannot fit a copy
    CHECK(plan.expert_layers[0].copies == 2);
    CHECK(plan.expert_layers[1].copies == 1);
    bool warned = false;
    for (size_t i = 0; i < plan.warnings.size(); ++i) {
        if (plan.warnings[i].find("does not fit every layer") != std::string::npos) {
            warned = true;
        }
    }
    CHECK(warned);
    // every node still fits and the expert bytes stay balanced
    for (int i = 0; i < plan.n_nodes; ++i) {
        CHECK(plan.node_used_bytes[(size_t) i] <= plan.node_budget_bytes[(size_t) i]);
    }
    CHECK(plan.expert_balance_bp <= 200);
    CHECK(plan.expert_imbalance_bp <= 200);

    // deterministic
    llama_numa_plan plan2;
    plan_or_die(nodes, dist, tensors, params, plan2);
    CHECK(llama_numa_plan_to_json(plan) == llama_numa_plan_to_json(plan2));

    std::printf("\nexpert replication degrade, 4 x 64 GB: %u layers at x2, %u at x1, %6.2f GiB/node\n",
            at_two, at_one, (double) max_of(plan.node_used_bytes) / (1024.0 * 1024.0 * 1024.0));
}

static void test_bad_input() {
    std::string err;
    llama_numa_plan plan;
    std::vector<llama_numa_tensor> tensors;
    add_hot(tensors, "token_embd.weight", 16, 16, 32.0);
    llama_numa_plan_params params;

    CHECK(!llama_numa_plan_compute({}, {}, tensors, params, plan, err));
    CHECK(!err.empty());

    err.clear();
    CHECK(!llama_numa_plan_compute(make_nodes(4, 1024), make_distance(4), {}, params, plan, err));
    CHECK(!err.empty());

    err.clear();
    llama_numa_plan_params bad;
    bad.budget_frac = 1.5;
    CHECK(!llama_numa_plan_compute(make_nodes(4, 1024), make_distance(4), tensors, bad, plan, err));
    CHECK(!err.empty());
    std::printf("bad input: ok\n");
}

static void test_load_budget() {
    int64_t expert_ne[4] = {128, 192, 8, 1};
    CHECK(llama_numa_load_preference("blk.0.ffn_up_exps.weight", expert_ne) ==
          LLAMA_NUMA_PLACE_SHARD_ROWS);
    CHECK(llama_numa_load_preference("token_embd.weight", nullptr) == LLAMA_NUMA_PLACE_INTERLEAVE);
    // task 076: the Engram/PLE table is row-split by node (CPU_NUMA_ROWS), not interleaved
    CHECK(llama_numa_load_preference("per_layer_token_embd.weight", nullptr) == LLAMA_NUMA_PLACE_SHARD_ROWS);
    CHECK(llama_numa_load_class_of("per_layer_token_embd.weight", nullptr) == LLAMA_NUMA_LOAD_ENGRAM);
    CHECK(llama_numa_load_class_of("blk.0.ffn_up_exps.weight", expert_ne) == LLAMA_NUMA_LOAD_EXPERTS);
    CHECK(llama_numa_load_class_of("token_embd.weight", nullptr) == LLAMA_NUMA_LOAD_LOOKUP);
    CHECK(llama_numa_load_class_of("output.weight", nullptr) == LLAMA_NUMA_LOAD_HEAD);
    CHECK(llama_numa_load_class_of("blk.0.attn_q.weight", nullptr) == LLAMA_NUMA_LOAD_DENSE);
    CHECK(llama_numa_load_preference("output.weight", nullptr) == LLAMA_NUMA_PLACE_SHARD_ROWS);
    CHECK(llama_numa_load_preference("blk.0.attn_q.weight", nullptr) == LLAMA_NUMA_PLACE_REPLICATE);
    const std::vector<llama_numa_profile_node> nodes = {{0, 100000}, {1, 200000}};
    const std::vector<llama_numa_load_item> items = {
        {"blk.0.attn_q.weight", LLAMA_NUMA_PLACE_REPLICATE, {10000, 10000}},
        {"blk.0.ffn_up_exps.weight", LLAMA_NUMA_PLACE_SHARD_ROWS, {4096, 8192}, LLAMA_NUMA_LOAD_EXPERTS},
        {"token_embd.weight", LLAMA_NUMA_PLACE_INTERLEAVE, {1000, 1000}, LLAMA_NUMA_LOAD_LOOKUP},
        {"per_layer_token_embd.weight", LLAMA_NUMA_PLACE_SHARD_ROWS, {4096, 0}, LLAMA_NUMA_LOAD_ENGRAM},
    };
    const auto pass = llama_numa_load_check(nodes, items, 10000);
    CHECK(pass.feasible);
    CHECK(pass.budget[0] == 85000 && pass.budget[1] == 180000);
    CHECK(pass.used[0] == 19192 && pass.used[1] == 19192);
    CHECK(pass.by_placement[LLAMA_NUMA_PLACE_SHARD_ROWS][0] == 8192 && pass.by_placement[LLAMA_NUMA_PLACE_SHARD_ROWS][1] == 8192);
    CHECK(pass.by_class[LLAMA_NUMA_LOAD_LOOKUP][0] == 1000);
    CHECK(pass.by_class[LLAMA_NUMA_LOAD_EXPERTS][1] == 8192 && pass.by_class[LLAMA_NUMA_LOAD_ENGRAM][0] == 4096 &&
          pass.by_class[LLAMA_NUMA_LOAD_ENGRAM][1] == 0);
    CHECK(pass.kv_per_node == 10000);
    CHECK(llama_numa_load_summary(nodes, pass).find("engram-rows=4096") != std::string::npos);
    CHECK(!llama_numa_load_check({{0, 12000}, {1, 200000}}, items, 0).feasible);
    CHECK(!llama_numa_load_check(nodes, items, 200000).feasible);
    CHECK(!llama_numa_load_check({}, items, 0).feasible);
    CHECK(!llama_numa_load_check({{0, 100000}}, items, 0).feasible);
    // A fresh free-RAM reading may already reflect the target. Cap it independently at the
    // original plan's remaining capacity. Test both limiting nodes and the last byte of KV.
    const auto draft = llama_numa_load_check(nodes, items, 10000, {100000, 29192});
    CHECK(draft.feasible && draft.available[0] == 95000 && draft.available[1] == 29192);
    CHECK(!llama_numa_load_check(nodes, items, 10000, {100000, 29191}).feasible);
    CHECK(!llama_numa_load_check(nodes, {}, 10000, {100000, 9999}).feasible);
    CHECK(!llama_numa_load_check(nodes, items, 0, {100000}).feasible);
    const auto overflow = llama_numa_load_check(nodes, {
        {"a", LLAMA_NUMA_PLACE_REPLICATE, {UINT64_MAX, UINT64_MAX}},
        {"b", LLAMA_NUMA_PLACE_REPLICATE, {1, 1}}}, 0);
    CHECK(!overflow.feasible && overflow.used[0] == UINT64_MAX);
    for (const int n : {2, 4}) {
        for (const uint64_t row_bytes : {5440, 5040}) { // Q8_0 DSV4.1 and Q6_K GLM-5.3
            const uint64_t balanced = row_bytes * 32768;
            std::vector<llama_numa_load_item> with_head = {
                {"output.weight", LLAMA_NUMA_PLACE_SHARD_ROWS, std::vector<uint64_t>(n, balanced), LLAMA_NUMA_LOAD_HEAD},
            };
            // A whole page-aligned group at the tail makes the last node's head larger.
            const uint64_t tail = 4 * 1024 * 1024;
            with_head[0].node_bytes.back() += tail;
            const auto topology = make_nodes(n, 2ULL << 30);
            const auto roomy = llama_numa_load_check(topology, with_head, 0);
            CHECK(roomy.feasible && roomy.by_class[LLAMA_NUMA_LOAD_HEAD].back() == balanced + tail);
            const std::vector<uint64_t> remaining(n, balanced + tail / n);
            CHECK(!llama_numa_load_check(topology, with_head, 0, remaining).feasible);
            with_head[0].placement = LLAMA_NUMA_PLACE_INTERLEAVE;
            with_head[0].node_bytes = remaining;
            CHECK(llama_numa_load_check(topology, with_head, 0, remaining).feasible);
        }
    }
    std::printf("load plan: Q8_0 and Q6_K head budgets at 2/4 nodes, tied lookup, and over-budget interleave OK\n");
    std::printf("load plan: placement, padded unequal shards, Engram row split, per-node refusal, KV reservation OK\n");
}

static void test_load_target_shapes(const char * label, const std::vector<llama_numa_tensor> & tensors,
                                   uint64_t kv_bytes_per_token) {
    const auto nodes = make_nodes(4, 256ULL * 1000 * 1000 * 1000);
    std::vector<llama_numa_load_item> items;
    for (const auto & t : tensors) {
        const auto placement = llama_numa_load_preference(t.name.c_str(), t.ne);
        llama_numa_load_item item{t.name, placement, std::vector<uint64_t>(4),
                                  llama_numa_load_class_of(t.name.c_str(), t.ne)};
        for (int i = 0; i < 4; ++i) {
            if (placement == LLAMA_NUMA_PLACE_REPLICATE) {
                item.node_bytes[i] = t.bytes;
            } else if (placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
                const uint64_t r0 = i == 0 ? 0 : (i * t.ne[1] / 4) / 64 * 64;
                const uint64_t r1 = i == 3 ? t.ne[1] : ((i + 1) * t.ne[1] / 4) / 64 * 64;
                const uint64_t part = t.bytes / t.ne[1] * (r1 - r0);
                item.node_bytes[i] = (part + 4095) / 4096 * 4096;
            } else {
                constexpr uint64_t stripe = 2 * 1024 * 1024;
                item.node_bytes[i] = std::min((t.bytes + 4095) / 4096 * 4096,
                        (t.bytes / stripe + 5) / 4 * stripe);
            }
        }
        items.push_back(std::move(item));
    }
    // Same KV reservation as load: one full cache copy per node (CPU_NUMA_KV replicas, task 076).
    const auto result = llama_numa_load_check(nodes, items, kv_bytes_per_token * 131072);
    CHECK(result.feasible);
    // task 076: no node holds more than ~1/4 of the Engram table (+ one row-granule / page of slop)
    uint64_t engram_total = 0;
    for (int i = 0; i < 4; ++i) {
        engram_total += result.by_class[LLAMA_NUMA_LOAD_ENGRAM][i];
    }
    for (int i = 0; i < 4; ++i) {
        CHECK(result.by_class[LLAMA_NUMA_LOAD_ENGRAM][i] <= engram_total / 4 + engram_total / 1000 + 4096);
    }
    std::printf("\n%s (128K, synthetic tensor shapes, no model data):\n%s",
        label, llama_numa_load_summary(nodes, result).c_str());
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("test-numa-plan: NUMA placement planner\n");

    test_classify();
    test_bad_input();
    test_load_budget();

    const std::vector<llama_numa_tensor> dsv41      = make_dsv41(true);          // native dtypes
    const std::vector<llama_numa_tensor> dsv41_d26  = make_dsv41(true, 4.25, 8.5, 258);  // D26 profile
    const std::vector<llama_numa_tensor> glm53      = make_glm53();

    test_load_target_shapes("DSV4.1 d26", dsv41_d26, 3200);
    test_load_target_shapes("GLM-5.3 q4k", glm53, 97587);
    test_dsv41_target(dsv41);
    test_dsv41_small_profile(dsv41);
    test_dsv41_replication_limit();
    test_glm_target(glm53);
    test_glm_small_profile(glm53);
    test_small_models();
    test_expert_prior();
    test_context_sensitivity(dsv41, glm53);

    // task 024: expert replication x r and routing
    test_expert_replication(dsv41, dsv41_d26, glm53);
    test_expert_policies(dsv41);
    test_expert_replicas_all_nodes();
    test_expert_degrade();

    if (g_fail != 0) {
        std::printf("\nFAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("\nOK: all checks passed\n");
    return 0;
}
