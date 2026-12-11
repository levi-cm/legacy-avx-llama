#pragma once

// Machine profile reader + tuning policy (task 033).
//
// `llama-snb-tune` measures the box and writes a profile JSON (tools/snb-tune/PROFILE.md,
// currently schema v2). This module reads that file and turns it into the settings the engine
// can actually use: thread counts for TG/PP, the NUMA strategy, the threadpool barrier and the
// MXFP4 GEMV prefetch distance.
//
// Two rules shape the API:
//   * pure: no syscalls, no getenv, no file I/O below `llama_tune_profile_load`, so the policy
//     is unit-tested on profile fixtures (tests/test-tune-profile.cpp) without a model or a box;
//   * explicit user flags always win: the caller passes what the user set and only the gaps are
//     filled. Every decision comes with a `notes` line saying what was applied and why.
//
// The reader accepts schema v1 (no `tuning` section) and v2; unknown fields are ignored and a
// higher schema number is not an error, so an older engine still loads a newer profile.

#include <cstdint>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------------------------
// profile (what was measured)
// ---------------------------------------------------------------------------------------------

struct llama_tune_profile_node {
    int32_t              id        = 0;
    std::vector<int32_t> cpus;                 // online logical CPUs of the node
    uint64_t             mem_bytes = 0;        // 0 = unknown
};

struct llama_tune_profile_tg_point {
    int32_t node        = 0;
    int32_t threads     = 0;                   // threads used for this point
    int32_t columns     = 1;                   // activation columns (1 = TG, 4 = PP proxy)
    bool    ht          = false;               // the threads used both siblings of a core
    double  weights_per_s = 0.0;
    double  gbs         = 0.0;
};

struct llama_tune_profile {
    // load status
    bool        ok = false;
    std::string error;                         // why !ok
    std::string path;

    int32_t     schema         = 0;
    std::string tool_version;
    std::string timestamp;
    std::string mode;                          // "quick" | "dev"
    std::string host_os;
    std::string cpu_model;

    // topology
    int32_t     n_nodes           = 0;
    int32_t     packages          = 0;
    int32_t     cores             = 0;         // physical cores on the box
    int32_t     threads_per_core  = 1;
    bool        distance_known    = false;
    std::vector<llama_tune_profile_node>     nodes;
    std::vector<std::vector<int32_t>>        distance;

    // bandwidth summary, 0 = not measured (mean over nodes / over 1-hop remote cells)
    double      bw_local_gbs  = 0.0;
    double      bw_remote_gbs = 0.0;

    // `tuning` section (schema 2, absent in v1 profiles and in --no-bench runs)
    bool        has_tuning        = false;
    int32_t     threads_per_node  = 0;         // chosen threads per NUMA node for TG
    int32_t     ht_tg             = -1;        // 1 on, 0 off, -1 unknown
    int32_t     ht_pp             = -1;
    int32_t     pp_threads_per_node = 0;     // 0 = derive from ht_pp and threads_per_node
    std::string numa_mode;                     // "distribute" | "replicate" | ""
    std::string barrier;                       // "flat" | "hier" | ""
    int32_t     prefetch_bytes    = -1;        // -1 unknown, 0 off, > 0 bytes ahead
    std::vector<llama_tune_profile_tg_point> tg_points;
    std::vector<std::string> tuning_why;
};

// Reads and parses a profile file. On failure `out.ok` is false and `out.error` says why.
bool llama_tune_profile_load(const std::string & path, llama_tune_profile & out);

// Same, from an in-memory JSON text (used by the tests).
bool llama_tune_profile_parse(const std::string & text, llama_tune_profile & out);

// ---------------------------------------------------------------------------------------------
// policy (what the engine applies)
// ---------------------------------------------------------------------------------------------

// What the user set explicitly (command line flags / environment). Anything set here is left
// alone by the policy.
struct llama_tune_user {
    int32_t n_threads            = -1;  // -1 = not set by the user
    int32_t n_threads_batch      = -1;
    bool    numa_set             = false;
    bool    cpumask_set          = false; // -C / -Cr / --cpu-strict
    bool    barrier_set          = false; // GGML_BARRIER already in the environment
    bool    prefetch_set         = false; // GGML_MXFP4_SNB_PREFETCH already in the environment
    int32_t logical_cpus         = 0;     // 0 = unknown (no clamp)
};

struct llama_tune_env {
    std::string name;
    std::string value;
    std::string why;
};

struct llama_tune_plan {
    int32_t     n_threads       = -1;  // -1 = leave the engine default
    int32_t     n_threads_batch = -1;
    std::string numa;                  // "" = leave, else "distribute" | "replicate"
    std::string pin;                   // "per-node" | "none"
    std::vector<llama_tune_env>   env; // GGML_BARRIER, GGML_MXFP4_SNB_PREFETCH
    std::vector<std::string>      notes; // one line per decision, for the log
};

// Fills the gaps in `user` from `profile`. Pure: same inputs -> same plan.
llama_tune_plan llama_tune_plan_compute(const llama_tune_profile & profile, const llama_tune_user & user);

// Fraction of the local bandwidth a remote (one hop) read still gets; 0 when not measured.
double llama_tune_profile_remote_ratio(const llama_tune_profile & profile);
