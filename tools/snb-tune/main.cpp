// llama-snb-tune: measures the machine and writes a profile JSON (schema v1)
// that the engine loads. See PROFILE.md.
//
//   llama-snb-tune --quick --out profile.json        # field kit, <= 5 min on target
//   llama-snb-tune --dev --max-threads 2 --out p.json # dev host, tiny buffers
//   llama-snb-tune --no-bench --sysfs-root DIR ...    # topology/knobs only (fixture tests)
#include "bench.h"
#include "json.h"
#include "platform.h"
#include "snb_tune.h"
#include "tgbench.h"
#include "tuning.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct Options {
    bool help = false;
    bool deep = false;
    bool dev = false;
    bool no_bench = false;
    bool no_tg = false;
    int max_threads = 0;
    std::uint64_t tg_bytes = 0;
    double max_seconds = 0.0;
    std::string out = "snb-profile.json";
    std::string sysfs_root;
    std::uint64_t seed = 0x5EED1234ull;
};

void print_usage(void) {
    std::printf(
        "llama-snb-tune %s (profile schema v%d)\n"
        "\n"
        "Measures NUMA topology, memory bandwidth, latency and barrier cost and writes a\n"
        "profile JSON the engine can load. Sandy Bridge (AVX1) only; no libnuma.\n"
        "\n"
        "usage: llama-snb-tune [--quick | --dev | --deep] [options]\n"
        "\n"
        "  --quick              full quick pass, <= 5 min on the target (default)\n"
        "  --dev                tiny buffers/rounds for dev hosts (default --max-threads 2)\n"
        "  --deep               placeholder, not implemented yet (prints and exits 0)\n"
        "  --no-bench           topology + kernel knobs only (no microbenchmarks)\n"
        "  --no-tg              skip the TG kernel / thread count sweep\n"
        "  --tg-bytes N         synthetic MXFP4 weights per node for the TG sweep (bytes)\n"
        "  --max-threads N      cap worker threads (quick: all logical CPUs, dev: 2)\n"
        "  --max-seconds S      whole-run budget in seconds (quick default 240, dev 20)\n"
        "  --out PATH           profile JSON output path, '-' for stdout\n"
        "  --sysfs-root DIR     fake sysfs tree (tests); default /sys on Linux\n"
        "  --seed N             latency permutation seed (default 0x5EED1234)\n"
        "  --help               this text\n",
        snbtune::k_tool_version, snbtune::k_schema_version);
}

std::string iso_timestamp(void) {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buf);
}

bool parse_args(int argc, char ** argv, Options & opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_value = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "llama-snb-tune: %s needs a value\n", what);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
        } else if (arg == "--quick") {
            opt.dev = false;
        } else if (arg == "--deep") {
            opt.deep = true;
        } else if (arg == "--dev") {
            opt.dev = true;
        } else if (arg == "--no-bench") {
            opt.no_bench = true;
        } else if (arg == "--no-tg") {
            opt.no_tg = true;
        } else if (arg == "--tg-bytes") {
            const char * v = next_value("--tg-bytes");
            if (v == nullptr) {
                return false;
            }
            char * end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 0);
            if (end == v || *end != '\0' || n < (1ull << 20)) {
                std::fprintf(stderr, "llama-snb-tune: bad --tg-bytes '%s' (want >= 1 MiB)\n", v);
                return false;
            }
            opt.tg_bytes = n;
        } else if (arg == "--max-threads") {
            const char * v = next_value("--max-threads");
            if (v == nullptr) {
                return false;
            }
            char * end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (end == v || *end != '\0' || n < 1) {
                std::fprintf(stderr, "llama-snb-tune: bad --max-threads '%s'\n", v);
                return false;
            }
            opt.max_threads = static_cast<int>(n);
        } else if (arg == "--max-seconds") {
            const char * v = next_value("--max-seconds");
            if (v == nullptr) {
                return false;
            }
            char * end = nullptr;
            const double s = std::strtod(v, &end);
            if (end == v || *end != '\0' || !(s > 0.0)) {
                std::fprintf(stderr, "llama-snb-tune: bad --max-seconds '%s'\n", v);
                return false;
            }
            opt.max_seconds = s;
        } else if (arg == "--out") {
            const char * v = next_value("--out");
            if (v == nullptr) {
                return false;
            }
            opt.out = v;
        } else if (arg == "--sysfs-root") {
            const char * v = next_value("--sysfs-root");
            if (v == nullptr) {
                return false;
            }
            opt.sysfs_root = v;
        } else if (arg == "--seed") {
            const char * v = next_value("--seed");
            if (v == nullptr) {
                return false;
            }
            char * end = nullptr;
            const unsigned long long s = std::strtoull(v, &end, 0);
            if (end == v || *end != '\0') {
                std::fprintf(stderr, "llama-snb-tune: bad --seed '%s'\n", v);
                return false;
            }
            opt.seed = s;
        } else {
            std::fprintf(stderr, "llama-snb-tune: unknown argument '%s'\n", arg.c_str());
            return false;
        }
    }
    return true;
}

void write_1d_int(snbtune::JsonWriter & w, const std::vector<int> & v) {
    w.begin_array();
    for (const int x : v) {
        w.value_int(x);
    }
    w.end_array();
}

void write_2d_int(snbtune::JsonWriter & w, const std::vector<std::vector<int>> & m) {
    w.begin_array();
    for (const std::vector<int> & row : m) {
        write_1d_int(w, row);
    }
    w.end_array();
}

void write_2d_double(snbtune::JsonWriter & w, const std::vector<std::vector<double>> & m) {
    w.begin_array();
    for (const std::vector<double> & row : m) {
        w.begin_array();
        for (const double x : row) {
            w.value_double(x);
        }
        w.end_array();
    }
    w.end_array();
}

void write_optional_string(snbtune::JsonWriter & w, const std::string & key,
                           const std::optional<std::string> & v) {
    w.key(key);
    if (v) {
        w.value_string(*v);
    } else {
        w.value_null();
    }
}

void write_barrier_group(snbtune::JsonWriter & w, const std::string & key,
                         const snbtune::BarrierGroup & group, bool with_node, long requested_rounds) {
    w.key(key);
    w.begin_object();
    w.member_int("rounds", requested_rounds);
    w.key("points");
    w.begin_array();
    for (const snbtune::BarrierPoint & p : group.points) {
        w.begin_object();
        if (with_node) {
            w.member_int("node", p.node);
        }
        w.member_int("threads", p.threads);
        w.member_int("nodes", p.nodes);
        w.member_int("threads_per_core", p.threads_per_core);
        w.member_int("rounds", p.rounds);
        w.member_double("ns_per_round", p.ns_per_round);
        w.end_object();
    }
    w.end_array();
    w.end_object();
}

// `tuning`: what the engine should do on this box (schema v2). Every choice comes with the numbers
// it was made from; `why` repeats them as one human sentence per line (the engine logs them).
void write_tuning_section(snbtune::JsonWriter & w, const snbtune::TuningDecision & tuning,
                          const snbtune::TgResults & tg, const std::string & measured_at) {
    using snbtune::JsonWriter;
    w.key("tuning");
    w.begin_object();
    w.member_string("timestamp", measured_at);
    w.member_int("threads_per_node", tuning.threads_per_node);
    w.member_int("ht_tg", tuning.ht_tg);
    w.member_int("ht_pp", tuning.ht_pp);
    if (tuning.pp_threads_per_node > 0) {
        w.member_int("pp_threads_per_node", tuning.pp_threads_per_node);
    }
    if (tuning.numa_mode.empty()) {
        w.member_null("numa_mode");
    } else {
        w.member_string("numa_mode", tuning.numa_mode);
    }
    if (tuning.barrier.empty()) {
        w.member_null("barrier");
    } else {
        w.member_string("barrier", tuning.barrier);
    }
    w.member_int("prefetch_bytes", tuning.prefetch_bytes);

    w.key("tg");
    w.begin_object();
    w.member_uint("weights_bytes", tg.weights_bytes);
    w.member_int("k", tg.nb_blocks > 0 ? tg.nb_blocks * 32 : 0);
    w.key("columns");
    write_1d_int(w, tg.columns);
    w.key("thread_counts");
    write_1d_int(w, tg.thread_counts);
    w.member_bool("kernel_selftest_ok", tg.kernel_ok);
    w.key("points");
    w.begin_array();
    for (const snbtune::TgPoint & p : tg.points) {
        w.begin_object();
        w.member_int("node", p.node);
        w.member_int("threads", p.threads);
        w.member_int("cores", p.cores);
        w.member_bool("ht", p.ht);
        w.member_int("columns", p.columns);
        w.member_int("reps", p.reps);
        w.member_double("weights_per_s", p.weights_per_s);
        w.member_double("gbs", p.gbs);
        w.member_double("seconds", p.seconds);
        w.member_uint("weights", p.weights);
        w.member_uint("bytes", p.bytes);
        w.end_object();
    }
    w.end_array();
    if (tg.all_nodes_done) {
        w.key("all_nodes");
        w.begin_object();
        w.member_int("threads", tg.all_nodes.threads);
        w.member_int("threads_per_node", tg.all_nodes.threads_per_node);
        w.member_bool("ht", tg.all_nodes.ht);
        w.member_int("columns", tg.all_nodes.columns);
        w.member_double("weights_per_s", tg.all_nodes.weights_per_s);
        w.member_double("gbs", tg.all_nodes.gbs);
        w.member_double("seconds", tg.all_nodes.seconds);
        w.member_uint("weights", tg.all_nodes.weights);
        w.member_uint("bytes", tg.all_nodes.bytes);
        w.end_object();
    }
    w.end_object();

    // flat vs hierarchical barrier at the thread count the engine will run with
    if (tuning.barrier_at.threads > 0) {
        w.key("barrier_at");
        w.begin_object();
        w.member_int("threads", tuning.barrier_at.threads);
        w.member_double("flat_ns", tuning.barrier_at.flat_ns);
        w.member_double("hier_ns", tuning.barrier_at.hier_ns);
        w.end_object();
    }

    w.key("prefetch");
    w.begin_object();
    w.member_bool("swept", tg.prefetch_done);
    w.member_int("best_bytes", tuning.prefetch_bytes);
    w.key("points");
    w.begin_array();
    for (const snbtune::TgPrefetchPoint & p : tg.prefetch) {
        w.begin_object();
        w.member_int("bytes", p.bytes);
        w.member_double("weights_per_s", p.weights_per_s);
        w.member_double("gbs", p.gbs);
        w.end_object();
    }
    w.end_array();
    w.end_object();

    w.key("why");
    w.begin_array();
    for (const std::string & line : tuning.why) {
        w.value_string(line);
    }
    w.end_array();

    w.end_object();
}

struct TuningInput {
    bool                     present  = false;   // the TG sweep ran
    bool                     tg_ok    = true;    // TG kernel selftest passed
    std::string              measured_at;        // ISO timestamp of the tuning measurements
    snbtune::TuningDecision  decision;
    snbtune::TgResults       tg;
};

std::string build_profile(const Options & opt, const snbtune::HostInfo & host,
                          const snbtune::Topology & topo, const snbtune::KernelKnobs & knobs,
                          const snbtune::BenchParams & params, const snbtune::SelfTest & selftest,
                          const snbtune::BenchResults & res, const TuningInput & tuning,
                          double total_seconds, const std::string & sysfs_root,
                          const std::vector<std::string> & warnings) {
    using snbtune::JsonWriter;
    JsonWriter w;
    w.begin_object();
    w.member_int("schema", snbtune::k_schema_version);
    w.member_string("tool_version", snbtune::k_tool_version);
    w.member_string("timestamp", iso_timestamp());
    w.member_string("mode", opt.dev ? "dev" : "quick");

    w.key("config");
    w.begin_object();
    w.member_int("max_threads", params.max_threads);
    w.member_double("max_seconds", params.max_seconds);
    w.member_uint("buffer_bytes", params.buffer_bytes);
    w.member_uint("latency_region_bytes", params.latency_region_bytes);
    w.member_uint("latency_stride_bytes", params.latency_stride_bytes);
    w.member_int("barrier_rounds", params.barrier_rounds);
    w.member_int("bw_reps_local", params.bw_reps_local);
    w.member_int("bw_reps_matrix", params.bw_reps_matrix);
    w.member_uint("seed", params.seed);
    if (sysfs_root.empty()) {
        w.member_null("sysfs_root");
    } else {
        w.member_string("sysfs_root", sysfs_root);
    }
    w.member_bool("benchmarks", !opt.no_bench);
    w.end_object();

    w.key("host");
    w.begin_object();
    w.member_string("hostname", host.hostname);
    w.member_string("os", host.os);
    w.member_string("kernel", host.kernel);
    w.member_string("cpu_model", host.cpu_model);
    w.member_string("arch", host.arch);
    w.member_int("logical_cpus", host.logical_cpus);
    w.member_string("flags_source", host.flags_source);
    w.member_bool("flags_ok", host.flags_ok());
    w.key("flags");
    w.begin_object();
    w.member_bool("avx", host.avx);
    w.member_bool("avx2", host.avx2);
    w.member_bool("fma", host.fma);
    w.member_bool("f16c", host.f16c);
    w.member_bool("avx512f", host.avx512f);
    w.member_bool("bmi1", host.bmi1);
    w.member_bool("bmi2", host.bmi2);
    w.member_bool("lzcnt", host.lzcnt);
    w.member_bool("ssse3", host.ssse3);
    w.member_bool("sse4_2", host.sse42);
    w.member_bool("popcnt", host.popcnt);
    w.end_object();
    w.end_object();

    w.key("topology");
    w.begin_object();
    w.member_string("source", topo.source);
    w.member_int("packages", topo.packages);
    w.member_int("cores", topo.cores);
    w.member_int("threads_per_core", topo.threads_per_core);
    w.member_bool("distance_known", topo.distance_known);
    w.member_uint("l3_bytes_total", topo.l3_bytes_total);
    w.key("nodes");
    w.begin_array();
    for (const snbtune::NumaNode & n : topo.nodes) {
        w.begin_object();
        w.member_int("id", n.id);
        w.key("cpus");
        write_1d_int(w, n.cpus);
        if (n.mem_known) {
            w.member_uint("mem_bytes", n.mem_bytes);
        } else {
            w.member_null("mem_bytes");
        }
        w.end_object();
    }
    w.end_array();
    w.key("distance");
    write_2d_int(w, topo.distance);
    w.key("caches");
    w.begin_array();
    for (const snbtune::CacheInfo & c : topo.caches) {
        w.begin_object();
        w.member_int("level", c.level);
        w.member_string("type", c.type);
        w.member_uint("size_bytes", c.size_bytes);
        w.member_uint("line_bytes", c.line_bytes);
        w.member_int("ways", c.ways);
        w.key("shared_cpus");
        write_1d_int(w, c.shared_cpus);
        w.end_object();
    }
    w.end_array();
    w.end_object();

    w.key("kernel_knobs");
    w.begin_object();
    write_optional_string(w, "numa_balancing", knobs.numa_balancing);
    write_optional_string(w, "thp_enabled", knobs.thp_enabled);
    write_optional_string(w, "thp_defrag", knobs.thp_defrag);
    write_optional_string(w, "cpufreq_governor", knobs.cpufreq_governor);
    write_optional_string(w, "intel_idle_max_cstate", knobs.intel_idle_max_cstate);
    write_optional_string(w, "zone_reclaim_mode", knobs.zone_reclaim_mode);
    w.end_object();

    w.key("placement");
    if (opt.no_bench) {
        w.value_null();
    } else {
        w.begin_object();
        w.member_string("mbind", res.mbind);
        w.member_bool("madvise_hugepage", res.madvise_hugepage);
        if (res.thp_granted < 0) {
            w.member_null("thp_granted");
        } else {
            w.member_bool("thp_granted", res.thp_granted > 0);
        }
        w.end_object();
    }

    if (!opt.no_bench && res.bw_done) {
        w.key("bw_gbs");
        w.begin_object();
        w.key("local");
        w.begin_array();
        for (const snbtune::NodeBw & nb : res.local) {
            w.begin_object();
            w.member_int("node", nb.node);
            w.key("results");
            w.begin_array();
            for (const snbtune::BwPoint & p : nb.points) {
                w.begin_object();
                w.member_int("threads", p.threads);
                w.member_double("read", p.read_gbs);
                w.member_double("nt_store", p.nt_store_gbs);
                w.member_double("read_seconds", p.read_seconds);
                w.member_double("store_seconds", p.store_seconds);
                w.member_uint("read_bytes", p.read_bytes);
                w.member_uint("store_bytes", p.store_bytes);
                w.end_object();
            }
            w.end_array();
            w.end_object();
        }
        w.end_array();
        w.key("matrix");
        write_2d_double(w, res.matrix.read);
        w.key("matrix_1t");
        write_2d_double(w, res.matrix.read_1t);
        w.key("matrix_nt_store");
        write_2d_double(w, res.matrix.nt_store);
        w.key("matrix_threads");
        write_1d_int(w, res.matrix.threads);
        w.end_object();
    }

    if (!opt.no_bench && res.latency_done) {
        w.key("latency_ns");
        write_2d_double(w, res.latency.ns);
        w.key("latency_meta");
        w.begin_object();
        w.member_uint("region_bytes", res.latency.region_bytes);
        w.member_uint("stride_bytes", res.latency.stride_bytes);
        w.member_int("hops", res.latency.hops);
        w.member_bool("permutation_ok", res.latency.permutation_ok);
        w.key("thp_granted");
        write_2d_int(w, res.latency.thp);
        w.end_object();
    }

    if (!opt.no_bench && res.barrier_done) {
        w.key("barrier_ns");
        w.begin_object();
        write_barrier_group(w, "flat", res.barrier.flat, false, params.barrier_rounds);
        write_barrier_group(w, "hier", res.barrier.hier, false, params.barrier_rounds);
        write_barrier_group(w, "pernode", res.barrier.pernode, true, params.barrier_rounds);
        w.end_object();
    }

    if (tuning.present && !opt.no_bench) {
        write_tuning_section(w, tuning.decision, tuning.tg, tuning.measured_at);
    }

    w.key("selftest");
    w.begin_object();
    w.member_string("read_reduce", selftest.read_reduce ? "ok" : "fail");
    w.member_string("barrier_rounds", selftest.barrier_rounds ? "ok" : "fail");
    if (tuning.present && !opt.no_bench) {
        w.member_string("tg_kernel", tuning.tg_ok ? "ok" : "fail");
    }
    w.end_object();

    w.key("timing");
    w.begin_object();
    w.member_double("total_seconds", total_seconds);
    w.member_double("budget_seconds", params.max_seconds);
    w.end_object();

    w.key("warnings");
    w.begin_array();
    for (const std::string & s : warnings) {
        w.value_string(s);
    }
    w.end_array();

    w.end_object();
    return w.text() + "\n";
}

}  // namespace

int main(int argc, char ** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage();
        return 2;
    }
    if (opt.help) {
        print_usage();
        return 0;
    }
    if (opt.deep) {
        std::printf("llama-snb-tune: --deep is not implemented yet (planned for Wave B); use --quick.\n");
        return 0;
    }

    const double t_start = snbtune::platform::now_seconds();
    std::vector<std::string> warnings;

    snbtune::HostInfo host;
    snbtune::probe_host(host, warnings);

    snbtune::Topology topo;
#if defined(_WIN32)
    const std::string sysfs_root = opt.sysfs_root;
    const bool topo_ok = !sysfs_root.empty() ? snbtune::probe_topology_sysfs(sysfs_root, topo, warnings)
                                             : snbtune::probe_topology_windows(topo, warnings);
#else
    const std::string sysfs_root = opt.sysfs_root.empty() ? "/sys" : opt.sysfs_root;
    const bool topo_ok = snbtune::probe_topology_sysfs(sysfs_root, topo, warnings);
#endif
    if (!topo_ok) {
        std::fprintf(stderr, "llama-snb-tune: cannot determine the NUMA topology\n");
        for (const std::string & w : warnings) {
            std::fprintf(stderr, "  warning: %s\n", w.c_str());
        }
        return 1;
    }

    snbtune::KernelKnobs knobs;
    (void) snbtune::probe_kernel_knobs(knobs, sysfs_root, warnings);

    // task 056: a restricted affinity (taskset, numactl -C/-N, cgroup cpuset) makes every pin to the other
    // CPUs fail; those threads then float and the per-node numbers in the profile are not per node
    if (opt.sysfs_root.empty()) {
        std::vector<int> all;
        for (const snbtune::CpuInfo & c : topo.cpus) {
            all.push_back(c.id);
        }
        const std::vector<int> outside = snbtune::platform::cpus_outside_affinity(all);
        if (!outside.empty()) {
            warnings.push_back("NUMA-CHECK WARN tune affinity: " + std::to_string(outside.size()) + " of " +
                               std::to_string(all.size()) + " CPUs are outside this process's affinity (taskset/numactl/"
                               "cgroup, first: cpu " + std::to_string(outside.front()) + "): pins to them fail and the "
                               "per-node measurements are unreliable - run llama-snb-tune without CPU restrictions");
        }
    }

    const int logical = std::max(1, static_cast<int>(topo.cpus.size()));
    snbtune::BenchParams params;
    params.seed = opt.seed;
    if (opt.max_threads > 0) {
        params.max_threads = std::min(opt.max_threads, logical);
    } else {
        params.max_threads = opt.dev ? std::min(2, logical) : logical;
    }
    if (opt.max_seconds > 0.0) {
        params.max_seconds = opt.max_seconds;
    } else {
        params.max_seconds = opt.dev ? 20.0 : 240.0;
    }

    if (opt.dev) {
        params.buffer_bytes = 4ull << 20;
        params.latency_region_bytes = 2ull << 20;
        params.barrier_rounds = 200;
        params.bw_reps_local = 2;
        params.bw_reps_matrix = 1;
        params.measure_max_seconds = 0.5;
        warnings.push_back("dev mode: tiny buffers (< L3) and short runs; bandwidth numbers are a "
                           "sanity check only, never target performance");
    } else {
        const std::uint64_t l3 = topo.l3_bytes_total > 0 ? topo.l3_bytes_total : (32ull << 20);
        std::uint64_t buf = l3 * 4;
        if (buf < (256ull << 20)) {
            buf = 256ull << 20;
        }
        if (buf > (1ull << 30)) {
            buf = 1ull << 30;  // hard limit: <= 1 GB per node in --quick
        }
        params.buffer_bytes = static_cast<std::size_t>(buf);
        params.latency_region_bytes = 32ull << 20;
        params.barrier_rounds = 2000;
        params.bw_reps_local = 4;
        params.bw_reps_matrix = 2;
        params.measure_max_seconds = 3.0;
    }
    params.run_bw = !opt.no_bench;
    params.run_latency = !opt.no_bench;
    params.run_barrier = !opt.no_bench;

    // TG kernel / thread count sweep (task 033): the measurements the engine's thread, HT, NUMA,
    // barrier and prefetch choices are made from. `--quick` keeps the whole run under 5 min.
    snbtune::TgParams tg_params;
    tg_params.seed = opt.seed;
    tg_params.max_threads = params.max_threads;
    tg_params.reps = 1;
    if (opt.dev) {
        tg_params.weights_bytes = 8ull << 20;
        tg_params.min_seconds = 0.2;
        tg_params.measure_max_seconds = 1.0;
        tg_params.prefetch_sweep = {0, 512, 1024, 2048};
    } else {
        const std::uint64_t node_l3 = topo.l3_bytes_total / std::max<std::size_t>(1, topo.nodes.size());
        std::uint64_t wb = 2 * node_l3;
        if (wb < (64ull << 20)) {
            wb = 64ull << 20;   // >= 3x the node L3 of an E5-4650 (20 MB): a DRAM stream, not L3
        }
        if (wb > (256ull << 20)) {
            wb = 256ull << 20;
        }
        tg_params.weights_bytes = static_cast<std::size_t>(wb);
        tg_params.measure_max_seconds = 3.0;
        tg_params.prefetch_sweep = {0, 512, 1024, 2048, 4096};
    }
    if (opt.tg_bytes > 0) {
        tg_params.weights_bytes = static_cast<std::size_t>(opt.tg_bytes);
    }
    if (opt.dev && params.max_threads < 2) {
        params.max_threads = std::max(params.max_threads, 1);
    }

    if (params.max_threads < logical) {
        warnings.push_back("running with max_threads=" + std::to_string(params.max_threads) + " of " +
                           std::to_string(logical) + " logical CPUs; per-node peaks may be partial");
    }
    if (!opt.dev &&
        params.buffer_bytes < 4ull * (topo.l3_bytes_total / std::max<std::size_t>(1, topo.nodes.size()))) {
        warnings.push_back("buffer is smaller than 4x the node L3; bandwidth may be cache-influenced");
    }

    const snbtune::SelfTest selftest = snbtune::run_selftest(topo, params, warnings);

    snbtune::BenchResults res;
    if (!opt.no_bench) {
        res = snbtune::run_benchmarks(topo, params, warnings);
        if (!res.bw_done) {
            warnings.push_back("no bandwidth measurements were produced");
        }
        if (!res.latency_done) {
            warnings.push_back("no latency measurements were produced");
        }
        if (!res.barrier_done) {
            warnings.push_back("no barrier measurements were produced");
        }
        if (!res.bw_complete || !res.latency_complete || !res.barrier_complete) {
            warnings.push_back("some measurements were cut short by --max-seconds; profile is partial");
        }
    }

    // --- TG kernel / thread sweep and the tuning decision ---------------------------------
    TuningInput tuning;
    tuning.tg_ok = true;
    bool tg_budget_ok = true;
    if (!opt.no_bench && !opt.no_tg) {
        // --max-seconds is a whole-run budget: the bandwidth / latency / barrier phases ran first and
        // may have used all of it, in which case the TG sweep must not start at all
        const double elapsed   = snbtune::platform::now_seconds() - t_start;
        const double remaining = params.max_seconds - elapsed;
        if (remaining < 3.0) {
            tg_budget_ok = false;
            warnings.push_back("TG sweep skipped: the --max-seconds budget is used up; the profile has "
                               "no tuning section (re-run with a larger --max-seconds)");
        } else {
            // keep a few seconds for writing the profile
            tg_params.budget_seconds = std::max(1.0, remaining - 5.0);
        }
    }
    if (!opt.no_bench && !opt.no_tg && tg_budget_ok) {
        tuning.tg = snbtune::run_tg_benchmarks(topo, tg_params, warnings);
        tuning.present   = tuning.tg.done;
        tuning.tg_ok     = tuning.tg.kernel_ok;
        tuning.measured_at = iso_timestamp();
        if (tuning.present) {
            tuning.decision = snbtune::decide_tuning(topo, res, tuning.tg);
        }
        if (!tuning.tg.kernel_ok) {
            warnings.push_back("TG kernel self-test failed: no thread/HT/prefetch measurement");
        }
        if (tuning.present && !tuning.tg.complete) {
            warnings.push_back("TG sweep was cut short by the time budget; the decision may be partial");
        }
    }

    if (snbtune::platform::pin_failures() > 0) {
        warnings.push_back("NUMA-CHECK FAIL tune pin: " + std::to_string(snbtune::platform::pin_failures()) +
                           " thread pin(s) were refused by the OS: those measurements ran on unpinned threads "
                           "(wrong CPU/node), the profile's per-node numbers are unreliable");
    }

    const double total_seconds = snbtune::platform::now_seconds() - t_start;
    const std::string json = build_profile(opt, host, topo, knobs, params, selftest, res, tuning,
                                           total_seconds, sysfs_root, warnings);

    if (opt.out == "-") {
        std::fwrite(json.data(), 1, json.size(), stdout);
    } else {
        const std::filesystem::path path(opt.out);
        std::error_code ec;
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        std::ofstream f(path.string().c_str(), std::ios::binary | std::ios::trunc);
        if (!f) {
            std::fprintf(stderr, "llama-snb-tune: cannot write %s\n", opt.out.c_str());
            return 1;
        }
        f.write(json.data(), static_cast<std::streamsize>(json.size()));
        f.close();
        if (!f) {
            std::fprintf(stderr, "llama-snb-tune: write failed for %s\n", opt.out.c_str());
            return 1;
        }

        std::printf("llama-snb-tune %s (%s)\n", snbtune::k_tool_version, opt.dev ? "dev" : "quick");
        std::printf("  host:     %s, %s, %s, flags_ok=%s\n", host.hostname.c_str(),
                    host.cpu_model.c_str(), host.kernel.c_str(), host.flags_ok() ? "yes" : "no");
        std::printf("  topology: %zu node(s), %d package(s), %d cores, %d threads/core (%s)\n",
                    topo.nodes.size(), topo.packages, topo.cores, topo.threads_per_core,
                    topo.source.c_str());
        std::printf("  selftest: read-reduce %s, barrier %s%s\n",
                    selftest.read_reduce ? "ok" : "FAILED",
                    selftest.barrier_rounds ? "ok" : "FAILED",
                    tuning.present ? (tuning.tg_ok ? ", TG kernel ok" : ", TG kernel FAILED") : "");
        if (tuning.present) {
            std::printf("  tuning:   %d thread(s)/node, HT tg=%s pp=%s, numa=%s, barrier=%s, prefetch=%d B\n",
                        tuning.decision.threads_per_node,
                        tuning.decision.ht_tg > 0 ? "on" : (tuning.decision.ht_tg == 0 ? "off" : "?"),
                        tuning.decision.ht_pp > 0 ? "on" : (tuning.decision.ht_pp == 0 ? "off" : "?"),
                        tuning.decision.numa_mode.empty() ? "-" : tuning.decision.numa_mode.c_str(),
                        tuning.decision.barrier.empty() ? "-" : tuning.decision.barrier.c_str(),
                        tuning.decision.prefetch_bytes);
            if (tuning.tg.all_nodes_done) {
                std::printf("  TG all nodes: %d threads, %.1f weights/s, %.1f GB/s\n",
                            tuning.tg.all_nodes.threads, tuning.tg.all_nodes.weights_per_s,
                            tuning.tg.all_nodes.gbs);
            }
        }
        std::printf("  profile:  %s (%zu warnings, %.2f s)\n", opt.out.c_str(), warnings.size(),
                    total_seconds);
    }

    for (const std::string & w : warnings) {
        std::fprintf(stderr, "warning: %s\n", w.c_str());
    }
    if (!selftest.read_reduce || !selftest.barrier_rounds || !tuning.tg_ok) {
        return 3;
    }
    return 0;
}
