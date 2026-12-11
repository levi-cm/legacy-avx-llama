// Unit test for the NUMA placement planner (task 010).
//
// Builds synthetic DSV4.1-shaped and GLM-5.3-shaped tensor lists from docs/research/models.md
// (no model files, no tensor data) and checks the plan on a fake 4 x 256 GB target profile, a
// 4 x 64 GB profile that forces the fallbacks, and a 1-node profile.
//
// Invariants checked for every plan:
//   - every tensor is placed exactly once (sharded / interleaved) or once per node (replicated)
//   - no node is over its budget when the plan is feasible
//   - the expected expert bytes per token are balanced within 2 % when experts are sharded
//   - repeated runs produce byte-identical JSON (determinism)

#include "llama-numa-plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
static std::vector<llama_numa_tensor> make_dsv41(bool with_engram, double bpw_experts = 4.25) {
    std::vector<llama_numa_tensor> v;
    const uint32_t n_expert = 384;
    const uint32_t top_k    = 6;
    const double bpw_fp8  = 8.0;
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
        add_engram_table(v, 786432000ULL, 256, bpw_fp8);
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
        } else {
            CHECKF(it.copies == 1, "%s: %s copies %u", what, it.name.c_str(), it.copies);
            CHECKF(sum == it.bytes, "%s: %s placed once: %llu of %llu bytes", what, it.name.c_str(),
                    (unsigned long long) sum, (unsigned long long) it.bytes);
        }
        if (it.placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
            CHECK(it.expert_owner.size() == (size_t) it.n_experts);
            for (size_t e = 0; e < it.expert_owner.size(); ++e) {
                CHECK(it.expert_owner[e] >= 0 && it.expert_owner[e] < n_nodes);
            }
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
    CHECK(capacity == model_bytes + (uint64_t) (n_nodes - 1) * plan.replicated_bytes);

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

int main() {
    std::printf("test-numa-plan: NUMA placement planner\n");

    test_classify();
    test_bad_input();

    const std::vector<llama_numa_tensor> dsv41 = make_dsv41(true);
    const std::vector<llama_numa_tensor> glm53 = make_glm53();

    test_dsv41_target(dsv41);
    test_dsv41_small_profile(dsv41);
    test_dsv41_replication_limit();
    test_glm_target(glm53);
    test_glm_small_profile(glm53);
    test_small_models();
    test_expert_prior();
    test_context_sensitivity(dsv41, glm53);

    if (g_fail != 0) {
        std::printf("\nFAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("\nOK: all checks passed\n");
    return 0;
}
