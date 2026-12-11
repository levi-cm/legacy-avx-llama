#pragma once

// NUMA placement planner (task 010, expert replication in task 024): pure logic, no syscalls, no
// weight allocation.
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
// v2 (task 024): a routed expert may live on r = 1..N nodes (holder set), chosen by a balanced
// deterministic design, with the largest r <= --expert-replicas that fits the per-node budget
// (dense replication and the Engram table come first). The plan also carries the routing policy
// (owner / least-loaded / local-first) and, per layer, E[max #active experts on one node] under
// uniform routing - the same math as tools/costmodel.py v2 (`exact_policy_max_load`).
//
// The caller owns the profile parsing and the GGUF reading; this module only sees numbers.

#include <cstdint>
#include <string>
#include <vector>

#define LLAMA_NUMA_PLAN_SCHEMA 2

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

// who computes an active expert (runtime policy, decided per token by the executor; the planner
// only needs it to model E[max] and the expected bytes per node). Same names as costmodel v2.
enum llama_numa_routing {
    LLAMA_NUMA_ROUTE_OWNER        = 0, // always the primary holder; replication is not used
    LLAMA_NUMA_ROUTE_LEAST_LOADED = 1, // least-loaded holder, greedy in draw order (default)
    LLAMA_NUMA_ROUTE_LOCAL_FIRST  = 2, // the token's home node if it holds a copy, else primary
    LLAMA_NUMA_ROUTE_COUNT,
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

    // task 024: copies per routed expert (1 = v1 behaviour, N = every node holds every expert).
    // The planner takes the largest r <= this that fits after dense replication and the Engram
    // table, and degrades a layer to r = 1 (largest layers first) when it does not fit.
    uint32_t          expert_replicas = 2;
    llama_numa_routing routing        = LLAMA_NUMA_ROUTE_LEAST_LOADED;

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

    // routed experts (SHARD_EXPERTS, or REPLICATE when every node holds every expert)
    uint32_t             n_experts     = 0;
    uint32_t             top_k         = 0;
    uint32_t             expert_copies = 0;       // r: nodes holding one expert (0 => not an expert group)
    std::vector<int32_t> expert_owner;            // [n_experts] primary holder -> node index
    std::vector<int32_t> expert_holders;          // [n_experts * expert_copies] holders, primary first

    // LLAMA_NUMA_PLACE_SHARD_ROWS
    std::vector<uint64_t> first_row;              // [n_nodes] first row of the contiguous range
    std::vector<uint64_t> n_rows;                 // [n_nodes] rows in that range

    std::string note;                             // human-readable placement rationale
};

// per-layer expert load model (task 024): E[max] is the largest number of active experts of this
// layer that one node is expected to hold, under uniform top-k routing and the plan's policy.
struct llama_numa_expert_layer {
    std::string key;                 // layer key, e.g. "blk.12"
    uint32_t    n_experts  = 0;
    uint32_t    top_k      = 0;
    uint32_t    copies     = 0;      // r of this layer (0 => the group is interleaved)
    uint64_t    bytes      = 0;      // one copy of this layer's expert tensors (all projections)
    double      emax_experts = 0.0;  // E[max active experts on one node]
    uint64_t    emax_bytes   = 0;    // emax_experts x bytes / n_experts (bytes the busiest node reads)
    std::string emax_method;         // exact-sequence | exact-owner | row-split | unavailable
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

    // ---- task 024: expert replication and routing --------------------------------------------
    llama_numa_routing    routing                   = LLAMA_NUMA_ROUTE_LEAST_LOADED;
    uint32_t              expert_replicas           = 0; // copies used by the plan (max over layers)
    uint32_t              expert_replicas_requested = 0; // --expert-replicas
    uint64_t              expert_bytes              = 0; // one copy of all routed-expert tensors
    std::vector<uint64_t> node_expert_bytes;             // capacity bytes of routed experts per node
    std::vector<uint64_t> node_expert_tg_bytes;          // expected routed-expert bytes read per node
    uint32_t              expert_balance_bp        = 0; // spread of node_expert_bytes (200 = 2 %)
    // expected bytes the busiest node reads per token: sum over layers of E[max] x per-expert bytes
    // (costmodel v2 `bytes_experts_per_node`)
    uint64_t              tg_expert_emax_bytes     = 0;
    std::vector<llama_numa_expert_layer> expert_layers;

    std::vector<std::string> notes;
    std::vector<std::string> warnings;

    std::vector<llama_numa_plan_item> items;
};

// role of a tensor, from its GGUF name and shape
llama_numa_role llama_numa_classify(const char * name, const int64_t ne[4]);

// human-readable names
const char * llama_numa_role_name     (llama_numa_role role);
const char * llama_numa_placement_name(llama_numa_placement placement);
const char * llama_numa_routing_name  (llama_numa_routing routing);

// compute the plan; returns false and fills err on invalid input (no nodes, inconsistent tensors)
bool llama_numa_plan_compute(
        const std::vector<llama_numa_profile_node> &  nodes,
        const std::vector<std::vector<int32_t> > &    distance,
        const std::vector<llama_numa_tensor> &        tensors,
        const llama_numa_plan_params &                params,
        llama_numa_plan &                             out,
        std::string &                                 err);

// Design B load-time policy (tasks 067 + 076): dense weights replicated, routed expert rows sharded
// (CPU_NUMA_SHARD), the Engram/PLE table row-split by node with node-local fetch (CPU_NUMA_ROWS),
// the output head row-split by node, and token embeddings single-copy interleaved. KV caches: one full copy per node
// (CPU_NUMA_KV), reserved per node by the caller of llama_numa_load_check.
llama_numa_placement llama_numa_load_preference(const char * name, const int64_t ne[4]);

// Tensor classes of the load plan (rows of the dry-run summary).
enum llama_numa_load_class {
    LLAMA_NUMA_LOAD_DENSE   = 0, // replicated per node
    LLAMA_NUMA_LOAD_EXPERTS = 1, // routed expert rows sharded per node
    LLAMA_NUMA_LOAD_ENGRAM  = 2, // Engram/PLE table, row range per node
    LLAMA_NUMA_LOAD_LOOKUP  = 3, // token embeddings, single-copy interleaved
    LLAMA_NUMA_LOAD_HEAD    = 4, // standalone output head, row-split or interleaved
    LLAMA_NUMA_LOAD_CLASS_COUNT,
};
llama_numa_load_class llama_numa_load_class_of(const char * name, const int64_t ne[4]);
const char * llama_numa_load_class_name(llama_numa_load_class cls);

// The loader supplies the actual allocation sizes after its compatibility probes. In contrast to
// the hypothetical planner, there is no fallback to placements the executor cannot implement.
struct llama_numa_load_item {
    std::string name;
    llama_numa_placement placement; // what the chosen buffer type does
    std::vector<uint64_t> node_bytes;
    llama_numa_load_class cls = LLAMA_NUMA_LOAD_DENSE;
};
struct llama_numa_load_budget {
    std::vector<uint64_t> available; // after margin and any co-resident model, before this load's KV
    std::vector<uint64_t> budget;
    std::vector<uint64_t> used;
    std::vector<std::vector<uint64_t>> by_placement;
    std::vector<std::vector<uint64_t>> by_class; // indexed by llama_numa_load_class
    uint64_t kv_per_node = 0;                    // KV reserve held on every node (one replica each)
    bool feasible = false;
};
llama_numa_load_budget llama_numa_load_check(
        const std::vector<llama_numa_profile_node> & nodes,
        const std::vector<llama_numa_load_item> & items,
        uint64_t kv_reserve_per_node,
        const std::vector<uint64_t> & target_remaining = {});
std::string llama_numa_load_summary(const std::vector<llama_numa_profile_node> & nodes,
        const llama_numa_load_budget & budget);

// deterministic JSON dump of the plan (machine-readable, stable key order, no timestamps)
std::string llama_numa_plan_to_json(const llama_numa_plan & plan);

// human-readable summary (per-node bytes, placement totals, modelled bytes per token)
std::string llama_numa_plan_to_text(const llama_numa_plan & plan);
