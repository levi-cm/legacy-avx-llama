// llama-numa-plan: print the NUMA placement plan for a GGUF model on a llama-snb-tune profile.
//
// Reads only the GGUF header (no tensor data, gguf_init_from_file with no_alloc) and the profile
// JSON (schema v1, see tools/snb-tune/PROFILE.md). The decision logic lives in src/llama-numa-plan.

#include "llama-numa-plan.h"

#include "ggml.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct tool_args {
    std::string model;
    std::string ple;              // optional Engram table (separate GGUF, header only)
    std::string profile;
    std::string dump;             // write the plan JSON here
    int64_t  ctx    = 0;
    uint64_t kv_bytes_per_token = 0;  // 0 => arch table
    int64_t  headroom = -1;           // < 0 => 1 GiB
    double   budget_frac = 0.95;
    bool     json_only = false;
    bool     list = false;
    llama_numa_preference preference = LLAMA_NUMA_PREFER_REPLICATE;
    uint32_t expert_replicas = 2;
    llama_numa_routing routing = LLAMA_NUMA_ROUTE_LEAST_LOADED;
};

static void usage(const char * prog) {
    std::printf(
        "usage: %s --model MODEL.gguf --profile PROFILE.json [options]\n"
        "\n"
        "Decides per tensor whether it is replicated on every NUMA node, sharded across nodes\n"
        "(routed experts by expected bytes per token, Engram table by rows) or interleaved.\n"
        "\n"
        "options:\n"
        "  -m, --model FILE       GGUF model; only the header is read\n"
        "      --ple FILE         Engram table as a separate GGUF (header only), counted in the plan\n"
        "  -p, --profile FILE     llama-snb-tune profile JSON (schema v1)\n"
        "      --ctx N            context length for the KV reservation (default 0 = none)\n"
        "      --kv-bytes-per-token N   override the KV bytes per token of the arch table\n"
        "      --budget-frac F    RAM fraction for the model (default 0.95, D20)\n"
        "      --headroom BYTES   per-node headroom on top of --budget-frac (default 1 GiB)\n"
        "      --prefer MODE      replicate (default, spec) | shard-experts\n"
        "      --expert-replicas N  max nodes holding one routed expert (default 2, 1 = task 010\n"
        "                         behaviour). The planner takes the largest r <= N that fits after\n"
        "                         dense replication and the Engram table and degrades a layer to r=1\n"
        "                         when it does not fit (largest layers first).\n"
        "      --routing POLICY   how an active expert picks one of its holders: least-loaded\n"
        "                         (default), owner, local-first. Only changes the modelled E[max],\n"
        "                         the placement is the same.\n"
        "      --list             also print one line per tensor\n"
        "      --json             print the plan as JSON instead of the text summary\n"
        "      --dump FILE        write the plan JSON to FILE\n"
        "  -h, --help             this text\n"
        "\n"
        "exit codes: 0 plan fits, 5 plan does not fit, 2 usage/parse error\n",
        prog);
}

static bool parse_u64(const char * s, uint64_t & out) {
    char * end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') {
        return false;
    }
    out = (uint64_t) v;
    return true;
}

static bool parse_args(int argc, char ** argv, tool_args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "llama-numa-plan: %s needs a value\n", what);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            return false;
        } else if (arg == "-m" || arg == "--model") {
            const char * v = next("--model"); if (!v) return false; a.model = v;
        } else if (arg == "--ple") {
            const char * v = next("--ple"); if (!v) return false; a.ple = v;
        } else if (arg == "-p" || arg == "--profile") {
            const char * v = next("--profile"); if (!v) return false; a.profile = v;
        } else if (arg == "--ctx") {
            const char * v = next("--ctx"); if (!v) return false;
            uint64_t n = 0;
            if (!parse_u64(v, n)) { std::fprintf(stderr, "llama-numa-plan: bad --ctx\n"); return false; }
            a.ctx = (int64_t) n;
        } else if (arg == "--kv-bytes-per-token") {
            const char * v = next("--kv-bytes-per-token"); if (!v) return false;
            if (!parse_u64(v, a.kv_bytes_per_token)) {
                std::fprintf(stderr, "llama-numa-plan: bad --kv-bytes-per-token\n");
                return false;
            }
        } else if (arg == "--budget-frac") {
            const char * v = next("--budget-frac"); if (!v) return false;
            a.budget_frac = std::atof(v);
        } else if (arg == "--headroom") {
            const char * v = next("--headroom"); if (!v) return false;
            uint64_t n = 0;
            if (!parse_u64(v, n)) { std::fprintf(stderr, "llama-numa-plan: bad --headroom\n"); return false; }
            a.headroom = (int64_t) n;
        } else if (arg == "--prefer") {
            const char * v = next("--prefer"); if (!v) return false;
            const std::string mode = v;
            if (mode == "replicate") {
                a.preference = LLAMA_NUMA_PREFER_REPLICATE;
            } else if (mode == "shard-experts") {
                a.preference = LLAMA_NUMA_PREFER_SHARD_EXPERTS;
            } else {
                std::fprintf(stderr, "llama-numa-plan: --prefer must be replicate or shard-experts\n");
                return false;
            }
        } else if (arg == "--expert-replicas") {
            const char * v = next("--expert-replicas"); if (!v) return false;
            uint64_t n = 0;
            if (!parse_u64(v, n) || n < 1 || n > 64) {
                std::fprintf(stderr, "llama-numa-plan: --expert-replicas must be 1..64\n");
                return false;
            }
            a.expert_replicas = (uint32_t) n;
        } else if (arg == "--routing") {
            const char * v = next("--routing"); if (!v) return false;
            const std::string pol = v;
            if (pol == "least-loaded") {
                a.routing = LLAMA_NUMA_ROUTE_LEAST_LOADED;
            } else if (pol == "owner") {
                a.routing = LLAMA_NUMA_ROUTE_OWNER;
            } else if (pol == "local-first") {
                a.routing = LLAMA_NUMA_ROUTE_LOCAL_FIRST;
            } else {
                std::fprintf(stderr, "llama-numa-plan: --routing must be least-loaded, owner or local-first\n");
                return false;
            }
        } else if (arg == "--list") {
            a.list = true;
        } else if (arg == "--json") {
            a.json_only = true;
        } else if (arg == "--dump") {
            const char * v = next("--dump"); if (!v) return false; a.dump = v;
        } else {
            std::fprintf(stderr, "llama-numa-plan: unknown argument '%s'\n", arg.c_str());
            return false;
        }
    }
    if (a.model.empty() || a.profile.empty()) {
        std::fprintf(stderr, "llama-numa-plan: --model and --profile are required\n");
        return false;
    }
    return true;
}

// per-token KV bytes of the main models, from docs/research/models.md:
//  DSV4.1: 890 B/token native FP4, 2.5 latents x 512 + index K -> ~3.2 KB/token in F16
//          (+ a 2.6 MB F16 SWA ring per sequence, not included here)
//  GLM-5.3: MLA latent 576 x 78 layers + indexer K 128 x 21 = 95.3 KB/token in BF16
static uint64_t default_kv_bytes_per_token(const std::string & arch) {
    if (arch == "deepseek41" || arch == "deepseek4") {
        return 3200;
    }
    if (arch == "glm-dsa") {
        return 97587; // 89.9 KB latent + 5.4 KB indexer, decimal KB from models.md 2.5
    }
    return 0;
}

struct model_meta {
    std::string arch;
    int64_t n_tensors = 0;
    uint64_t bytes = 0;
    int32_t n_expert = 0;
    int32_t n_expert_used = 0;
};

// read only the GGUF header: kV metadata + tensor table, never tensor data
static bool read_gguf_header(
        const std::string & path,
        std::vector<llama_numa_tensor> & tensors,
        model_meta & meta,
        bool want_engram_only,
        std::string & err) {
    ggml_context * ctx_data = nullptr;
    gguf_init_params params = { /*no_alloc =*/ true, &ctx_data };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (ctx == nullptr) {
        err = "cannot read GGUF header of " + path;
        return false;
    }

    const int64_t kid_arch = gguf_find_key(ctx, "general.architecture");
    const std::string arch = kid_arch >= 0 ? gguf_get_val_str(ctx, kid_arch) : "";
    if (!meta.arch.empty() && !arch.empty() && meta.arch != arch) {
        err = path + ": arch " + arch + " does not match " + meta.arch;
        gguf_free(ctx);
        ggml_free(ctx_data);
        return false;
    }
    if (meta.arch.empty()) {
        meta.arch = arch;
        const std::string key_used = arch + ".expert_used_count";
        const std::string key_n    = arch + ".expert_count";
        const int64_t kid_used = gguf_find_key(ctx, key_used.c_str());
        const int64_t kid_n    = gguf_find_key(ctx, key_n.c_str());
        if (kid_used >= 0) {
            meta.n_expert_used = gguf_get_val_u32(ctx, kid_used);
        }
        if (kid_n >= 0) {
            meta.n_expert = gguf_get_val_u32(ctx, kid_n);
        }
    }

    int64_t n_read = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_data); t != nullptr; t = ggml_get_next_tensor(ctx_data, t)) {
        llama_numa_tensor nt;
        nt.name  = ggml_get_name(t);
        nt.bytes = (uint64_t) ggml_nbytes(t);
        for (int d = 0; d < 4; ++d) {
            nt.ne[d] = t->ne[d];
        }
        nt.row_bytes = (uint64_t) ggml_row_size(t->type, t->ne[0]);
        nt.rows      = (uint64_t) t->ne[1];

        const llama_numa_role role = llama_numa_classify(nt.name.c_str(), nt.ne);
        if (role == LLAMA_NUMA_ROLE_EXPERT) {
            nt.n_experts = (uint32_t) t->ne[2];
            nt.top_k     = (uint32_t) (meta.n_expert_used > 0 ? meta.n_expert_used : 1);
        }
        if (role == LLAMA_NUMA_ROLE_ENGRAM_TABLE) {
            nt.rows      = (uint64_t) t->ne[1];  // [ple_head_dim, n_rows]
            nt.row_bytes = (uint64_t) ggml_row_size(t->type, t->ne[0]);
        }
        if (want_engram_only && role != LLAMA_NUMA_ROLE_ENGRAM_TABLE) {
            continue;
        }
        tensors.push_back(nt);
        meta.bytes += nt.bytes;
        ++n_read;
    }
    meta.n_tensors += n_read;
    gguf_free(ctx);
    ggml_free(ctx_data);
    return true;
}

// profile JSON schema v1 (tools/snb-tune/PROFILE.md): topology.nodes[].mem_bytes and
// topology.distance; bw_gbs.matrix is optional and only used for the roofline printout.
struct profile {
    std::vector<llama_numa_profile_node>  nodes;
    std::vector<std::vector<int32_t> >    distance;
    std::vector<double>                   bw_local;   // GB/s, per node (matrix[i][i])
    double                                bw_remote_min = 0.0;
};

static bool read_profile(const std::string & path, profile & p, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open profile " + path;
        return false;
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception & e) {
        err = path + ": not valid JSON (" + e.what() + ")";
        return false;
    }

    const auto it_schema = j.find("schema");
    if (it_schema == j.end() || !it_schema->is_number_integer() || it_schema->get<int>() != 1) {
        std::fprintf(stderr, "llama-numa-plan: warning: %s is not profile schema 1\n", path.c_str());
    }
    const auto topo = j.find("topology");
    if (topo == j.end()) {
        err = path + ": missing \"topology\"";
        return false;
    }
    const auto nodes = topo->find("nodes");
    if (nodes == topo->end() || !nodes->is_array() || nodes->empty()) {
        err = path + ": missing \"topology.nodes\"";
        return false;
    }
    for (size_t i = 0; i < nodes->size(); ++i) {
        const nlohmann::json & n = (*nodes)[i];
        llama_numa_profile_node node;
        node.id = n.contains("id") && n["id"].is_number_integer() ? n["id"].get<int32_t>() : (int32_t) i;
        if (!n.contains("mem_bytes") || !n["mem_bytes"].is_number_unsigned()) {
            err = path + ": topology.nodes[" + std::to_string(i) + "].mem_bytes missing";
            return false;
        }
        node.mem_bytes = n["mem_bytes"].get<uint64_t>();
        p.nodes.push_back(node);
    }

    const auto dist = topo->find("distance");
    if (dist != topo->end() && dist->is_array() && dist->size() == p.nodes.size()) {
        for (const auto & row : *dist) {
            std::vector<int32_t> r;
            if (row.is_array()) {
                for (const auto & v : row) {
                    r.push_back(v.is_number_integer() ? v.get<int32_t>() : 10);
                }
            }
            p.distance.push_back(r);
        }
    }

    const auto bw = j.find("bw_gbs");
    if (bw != j.end()) {
        const auto mat = bw->find("matrix");
        if (mat != bw->end() && mat->is_array() && mat->size() == p.nodes.size()) {
            std::vector<std::vector<double> > m;
            for (const auto & row : *mat) {
                std::vector<double> r;
                if (row.is_array()) {
                    for (const auto & v : row) {
                        r.push_back(v.is_number() ? v.get<double>() : 0.0);
                    }
                }
                m.push_back(r);
            }
            bool square = true;
            for (size_t i = 0; i < m.size(); ++i) {
                if (m[i].size() != m.size()) {
                    square = false;
                }
            }
            if (square) {
                p.bw_local.resize(m.size(), 0.0);
                p.bw_remote_min = 0.0;
                for (size_t i = 0; i < m.size(); ++i) {
                    p.bw_local[i] = m[i][i];
                    for (size_t k = 0; k < m.size(); ++k) {
                        if (i == k || m[i][k] <= 0.0) {
                            continue;
                        }
                        p.bw_remote_min = p.bw_remote_min == 0.0 ? m[i][k] : std::min(p.bw_remote_min, m[i][k]);
                    }
                }
            }
        }
    }
    return true;
}

static std::string fmt_gib(uint64_t v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f GiB", (double) v / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    tool_args args;
    if (!parse_args(argc, argv, args)) {
        usage(argv[0]);
        return 2;
    }

    std::vector<llama_numa_tensor> tensors;
    model_meta meta;
    std::string err;
    if (!read_gguf_header(args.model, tensors, meta, false, err)) {
        std::fprintf(stderr, "llama-numa-plan: %s\n", err.c_str());
        return 2;
    }
    if (!args.ple.empty()) {
        if (!read_gguf_header(args.ple, tensors, meta, true, err)) {
            std::fprintf(stderr, "llama-numa-plan: %s\n", err.c_str());
            return 2;
        }
    }

    profile prof;
    if (!read_profile(args.profile, prof, err)) {
        std::fprintf(stderr, "llama-numa-plan: %s\n", err.c_str());
        return 2;
    }
    if (prof.nodes.empty()) {
        std::fprintf(stderr, "llama-numa-plan: the profile has no NUMA nodes\n");
        return 2;
    }

    llama_numa_plan_params params;
    params.preference    = args.preference;
    params.expert_replicas = args.expert_replicas;
    params.routing       = args.routing;
    params.budget_frac   = args.budget_frac;
    params.headroom_bytes = args.headroom >= 0 ? (uint64_t) args.headroom : (1ULL << 30);
    params.kv_bytes_per_token = args.kv_bytes_per_token != 0
            ? args.kv_bytes_per_token
            : default_kv_bytes_per_token(meta.arch);
    params.n_ctx         = args.ctx;
    params.model_arch    = meta.arch;
    params.model_label   = args.model;

    llama_numa_plan plan;
    if (!llama_numa_plan_compute(prof.nodes, prof.distance, tensors, params, plan, err)) {
        std::fprintf(stderr, "llama-numa-plan: %s\n", err.c_str());
        return 2;
    }

    const std::string json = llama_numa_plan_to_json(plan);
    if (!args.dump.empty()) {
        std::ofstream out(args.dump);
        if (!out) {
            std::fprintf(stderr, "llama-numa-plan: cannot write %s\n", args.dump.c_str());
            return 2;
        }
        out << json;
    }

    if (args.json_only) {
        std::printf("%s", json.c_str());
    } else {
        std::printf("%s", llama_numa_plan_to_text(plan).c_str());

        // bandwidth roofline from the profile: a ceiling, not a prediction
        if (args.ctx == 0) {
            std::printf("note: --ctx 0, no KV cache reserved\n");
        }
        if (args.kv_bytes_per_token == 0 && params.kv_bytes_per_token == 0) {
            std::printf("note: no KV bytes/token known for arch '%s'; pass --kv-bytes-per-token\n",
                    meta.arch.c_str());
        }
        if (!prof.bw_local.empty()) {
            const uint64_t cross = plan.tg_expert_cross_bytes + plan.tg_engram_cross_bytes + plan.tg_reduce_bytes;
            double slowest = 0.0;
            for (size_t i = 0; i < plan.node_tg_local_bytes.size() && i < prof.bw_local.size(); ++i) {
                if (prof.bw_local[i] <= 0.0) {
                    slowest = 0.0;
                    break;
                }
                const double s = (double) plan.node_tg_local_bytes[i] / (prof.bw_local[i] * 1e9);
                slowest = std::max(slowest, s);
            }
            if (slowest > 0.0 && prof.bw_remote_min > 0.0 && cross > 0) {
                slowest += (double) cross / (prof.bw_remote_min * 1e9);
            }
            if (slowest > 0.0) {
                std::printf("modelled TG ceiling: %.2f t/s (BW roofline only: local BW ", 1.0 / slowest);
                for (size_t i = 0; i < prof.bw_local.size(); ++i) {
                    std::printf("%s%.1f", i ? "/" : "", prof.bw_local[i]);
                }
                std::printf(" GB/s local, %.1f GB/s remote min; excludes compute, sync and attention)\n",
                        prof.bw_remote_min);
            }
        }

        if (args.list) {
            std::printf("tensors:\n");
            for (size_t t = 0; t < plan.items.size(); ++t) {
                const llama_numa_plan_item & it = plan.items[t];
                std::printf("  %-44s %-14s %10s", it.name.c_str(),
                        llama_numa_placement_name(it.placement), fmt_gib(it.bytes).c_str());
                if (it.placement == LLAMA_NUMA_PLACE_SHARD_EXPERTS) {
                    std::printf("  %u experts top-%u, x%u", it.n_experts, it.top_k, it.expert_copies);
                }
                if (it.placement == LLAMA_NUMA_PLACE_SHARD_ROWS) {
                    std::printf("  %" PRIu64 " rows x %" PRIu64 " B", it.n_rows_of_table, it.row_bytes);
                }
                std::printf("\n");
            }
        }
    }
    return plan.feasible ? 0 : 5;
}
