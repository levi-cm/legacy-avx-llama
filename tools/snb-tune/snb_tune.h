// snb-tune: topology probe + bandwidth/latency/barrier microbenchmarks.
//
// Writes a profile JSON (schema v1, see PROFILE.md) that the engine loads
// later. Standalone tool: no libnuma, no ggml/llama dependencies. The only
// ISA used is Sandy Bridge (AVX1 float 256-bit, 128-bit integer).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace snbtune {

constexpr int k_schema_version = 1;
constexpr const char * k_tool_version = "0.1.0";

// ---------------------------------------------------------------------------
// host
// ---------------------------------------------------------------------------

struct HostInfo {
    std::string hostname;
    std::string os;            // "linux" | "windows"
    std::string kernel;        // e.g. "6.12.0" / "Windows 10.0.26200"
    std::string cpu_model;
    std::string arch = "x86_64";
    std::string flags_source;  // "proc-cpuinfo" | "cpuid"
    int logical_cpus = 0;

    // CPU features that matter for this repo (see AGENTS.md / target-hardware.md).
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx512f = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool lzcnt = false;
    bool ssse3 = false;
    bool sse42 = false;
    bool popcnt = false;

    // True when the CPU looks like Sandy Bridge: AVX1 yes, everything the repo
    // forbids (AVX2/FMA/F16C/AVX-512/BMI/LZCNT) absent. Dev hosts normally fail
    // this on purpose; the field kit warns and keeps going.
    bool flags_ok() const {
        return avx && !avx2 && !fma && !f16c && !avx512f && !bmi1 && !bmi2 && !lzcnt;
    }
};

struct KernelKnobs {
    std::optional<std::string> numa_balancing;
    std::optional<std::string> thp_enabled;
    std::optional<std::string> thp_defrag;
    std::optional<std::string> cpufreq_governor;
    std::optional<std::string> intel_idle_max_cstate;
    std::optional<std::string> zone_reclaim_mode;
};

// ---------------------------------------------------------------------------
// topology
// ---------------------------------------------------------------------------

struct CpuInfo {
    int id = -1;
    int package_id = -1;
    int core_id = -1;
    int node_id = -1;
    std::vector<int> siblings;  // hardware threads of the same core, self included
};

struct CacheInfo {
    int level = 0;
    std::string type;           // "data" | "instruction" | "unified"
    std::uint64_t size_bytes = 0;
    std::uint64_t line_bytes = 0;
    int ways = 0;
    std::vector<int> shared_cpus;
};

struct NumaNode {
    int id = 0;
    std::vector<int> cpus;
    std::uint64_t mem_bytes = 0;
    bool mem_known = false;
};

struct Topology {
    std::string source;  // "sysfs" | "windows-api" | "synthetic"
    std::vector<NumaNode> nodes;
    std::vector<std::vector<int>> distance;  // nodes x nodes, SLIT style (10/20/30..)
    std::vector<CpuInfo> cpus;
    std::vector<CacheInfo> caches;
    int packages = 0;
    int cores = 0;            // physical cores (threads_per_core excluded)
    int threads_per_core = 0;
    std::uint64_t l3_bytes_total = 0;
    bool distance_known = false;
};

// Probes.
bool probe_host(HostInfo & host, std::vector<std::string> & warnings);
bool probe_topology_sysfs(const std::string & root, Topology & topo, std::vector<std::string> & warnings);
#if defined(_WIN32)
bool probe_topology_windows(Topology & topo, std::vector<std::string> & warnings);
#endif
bool probe_kernel_knobs(KernelKnobs & knobs, const std::string & sysfs_root, std::vector<std::string> & warnings);

// Topology helpers.
int node_core_count(const Topology & topo, int node);
int node_thread_count(const Topology & topo, int node);
const CpuInfo * find_cpu(const Topology & topo, int cpu);

// Picks `threads` CPUs from the given nodes: first one CPU per physical core
// (node order), then the sibling hardware threads, then anything left.
std::vector<int> select_cpus(const Topology & topo, const std::vector<int> & nodes, int threads);

}  // namespace snbtune
