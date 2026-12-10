#pragma once

// NUMA placement planner (task 010): pure logic, no syscalls, no weight allocation.
//
// Given a tensor list (name, shape, bytes; e.g. read from a GGUF header) and a machine profile
// (llama-snb-tune profile JSON schema v1: nodes, per-node RAM, distance / bandwidth matrices)
// decide where every tensor lives:
//
//   replicate    a full copy on every node; every token touches it (attention, shared expert,
//                router/gate, norms, embeddings, head, mHC, indexer, Engram wkv)
//   shard        routed experts split across nodes, balanced by expected bytes per token
//                (top-k uniform routing prior by default); one expert lives entirely on one node
//   shard-rows   row-addressed tables (DSV4.1 Engram) split by contiguous row ranges
//   interleave   fallback when the tensor does not fit: rows spread evenly over all nodes
//
// The caller owns the profile parsing and the GGUF reading; this module only sees numbers.

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_NUMA_PLAN_SCHEMA 1

typedef struct llama_numa_plan llama_numa_plan;

// what a tensor is used for, derived from its GGUF name + shape (see llama_numa_classify)
enum llama_numa_role {
    LLAMA_NUMA_ROLE_HOT         = 0, // touched by every token -> replicate
    LLAMA_NUMA_ROLE_EXPERT      = 1, // routed expert group (3-D, dim 2 = n_expert) -> shard
    LLAMA_NUMA_ROLE_ENGRAM_TABLE = 2, // row-addressed n-gram table -> replicate / shard rows
    LLAMA_NUMA_ROLE_COUNT,
};

enum llama_numa_placement {
    LLAMA_NUMA_PLACE_REPLICATE     = 0, // N copies
    LLAMA_NUMA_PLACE_SHARD_EXPERTS = 1, // one copy, expert -> node
    LLAMA_NUMA_PLACE_SHARD_ROWS    = 2, // one copy, contiguous row ranges -> node
    LLAMA_NUMA_PLACE_INTERLEAVE    = 3, // one copy, rows striped over all nodes
    LLAMA_NUMA_PLACE_COUNT,
};

// "everything replicated if it fits" is the spec default (task 010); shard-experts-first is the
// bandwidth-optimal variant that docs/research/numa-plan.md compares against.
enum llama_numa_preference {
    LLAMA_NUMA_PREFER_REPLICATE     = 0,
    LLAMA_NUMA_PREFER_SHARD_EXPERTS = 1,
};

struct llama_numa_profile_node {
    int32_t  id        = 0;
    uint64_t mem_bytes = 0;
};

// one tensor of the model; fields not filled by the reader keep their defaults
struct llama_numa_tensor {
    std::string name;
    uint64_t    bytes = 0;                  // physical bytes (ggml_nbytes)
    int64_t     ne[4] = {1, 1, 1, 1};       // ggml ne
    uint32_t    n_experts = 0;              // routed experts in this tensor (0 => not an expert group)
    uint32_t    top_k     = 0;              // experts used per token for this group
    uint64_t    rows      = 0;              // row-addressed table: n_rows
    uint64_t    row_bytes = 0;              // row-addressed table: bytes per row
    // optional measured routing prior: probability that expert e is among the top-k of a token
    // (sums to top_k); empty => uniform top_k / n_experts. Hook for instrumented runs later.
    std::vector<float> expert_prob;

    int role_override = -1;                 // -1 => classify from the name; else llama_numa_role
};

struct llama_numa_plan_params {
    llama_numa_preference preference = LLAMA_NUMA_PREFER_REPLICATE;

    double   budget_frac    = 0.95;               // D20: ~95 % of RAM dedicated to the model
    uint64_t headroom_bytes = 1ULL << 30;         // per node, on top of budget_frac
    uint64_t kv_bytes_per_token = 0;              // from docs/research/models.md for the arch
    int64_t  n_ctx              = 0;              // 0 => no KV reservation
    bool     kv_replicated      = true;           // attention replicated => full KV on every node

    double   act_bytes = 4.0;                     // bytes per activation element (fp32) for cross-node model
    uint32_t engram_rows_per_token = 48;          // DSV4.1: 48 random 256 B rows per token
    uint32_t embed_rows_per_token  = 1;           // per-token embedding lookups (approx)

    // metadata copied into the dump; the planner never uses it for decisions
    std::string model_arch;
    std::string model_label;
};

struct llama_numa_plan_item {
    std::string         name;
    llama_numa_role     role      = LLAMA_NUMA_ROLE_HOT;
    llama_numa_placement placement = LLAMA_NUMA_PLACE_REPLICATE;
    uint64_t            bytes     = 0;
    uint32_t            copies    = 1;            // N for replicate, 1 otherwise

    std::vector<uint64_t> node_bytes;             // capacity bytes per node
    std::vector<uint64_t> node_tg_bytes;          // expected bytes read per token, per node

    bool     lookup        = false;               // embedding lookup: reads a few rows, not the table
    uint64_t n_rows_of_table = 0;                 // row-addressed table: rows
    uint64_t row_bytes       = 0;                 // row-addressed table: bytes per row

    // LLAMA_NUMA_PLACE_SHARD_EXPERTS
    uint32_t             n_experts = 0;
    uint32_t             top_k     = 0;
    std::vector<int32_t> expert_owner;            // [n_experts] -> node index

    // LLAMA_NUMA_PLACE_SHARD_ROWS
    std::vector<uint64_t> first_row;              // [n_nodes] first row of the contiguous range
    std::vector<uint64_t> n_rows;                 // [n_nodes] rows in that range

    std::string note;                             // human-readable placement rationale
};

struct llama_numa_plan {
    int schema = LLAMA_NUMA_PLAN_SCHEMA;

    std::string model_arch;
    std::string model_label;

    bool feasible = false;
    int  n_nodes  = 0;

    std::vector<int32_t>                          node_ids;
    std::vector<uint64_t>                         node_mem_bytes;
    std::vector<uint64_t>                         node_budget_bytes; // after KV + headroom
    std::vector<uint64_t>                         node_used_bytes;
    std::vector<uint64_t>                         node_free_bytes;
    std::vector<std::vector<int32_t> >            distance;

    uint64_t kv_bytes_per_node = 0;
    uint64_t headroom_bytes    = 0;
    double   budget_frac       = 0.0;
    int64_t  n_ctx             = 0;

    uint64_t model_bytes       = 0;               // sum of tensor bytes (one copy of each)
    uint64_t replicated_bytes  = 0;               // tensor bytes placed replicated (one copy)
    uint64_t sharded_bytes     = 0;               // tensor bytes placed shard-experts / shard-rows
    uint64_t interleaved_bytes = 0;
    uint64_t over_budget_bytes = 0;               // > 0 => !feasible

    // modelled token generation traffic (expected values, uniform routing prior unless overridden)
    std::vector<uint64_t> node_tg_local_bytes;    // per node, bytes read per token
    uint64_t tg_expert_cross_bytes = 0;           // expert input/output activations across QPI
    uint64_t tg_engram_cross_bytes = 0;           // remote Engram rows
    uint64_t tg_reduce_bytes       = 0;           // partial-sum reduce of replicated matmuls (estimate)

    // balance of the expected expert bytes per token across nodes (basis points, 200 = 2 %)
    uint32_t expert_imbalance_bp = 0;

    std::vector<std::string> notes;
    std::vector<std::string> warnings;

    std::vector<llama_numa_plan_item> items;
};

// role of a tensor, from its GGUF name and shape
llama_numa_role llama_numa_classify(const char * name, const int64_t ne[4]);

// human-readable names
const char * llama_numa_role_name     (llama_numa_role role);
const char * llama_numa_placement_name(llama_numa_placement placement);

// compute the plan; returns false and fills err on invalid input (no nodes, inconsistent tensors)
bool llama_numa_plan_compute(
        const std::vector<llama_numa_profile_node> &  nodes,
        const std::vector<std::vector<int32_t> > &    distance,
        const std::vector<llama_numa_tensor> &        tensors,
        const llama_numa_plan_params &                params,
        llama_numa_plan &                             out,
        std::string &                                 err);

// deterministic JSON dump of the plan (machine-readable, stable key order, no timestamps)
std::string llama_numa_plan_to_json(const llama_numa_plan & plan);

// human-readable summary (per-node bytes, placement totals, modelled bytes per token)
std::string llama_numa_plan_to_text(const llama_numa_plan & plan);
