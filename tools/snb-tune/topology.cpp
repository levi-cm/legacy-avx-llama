// Topology + host probing.
//
// Linux: reads the real (or a fake, --sysfs-root) sysfs tree, no libnuma.
// Windows: single-node fallback through the NUMA/LPI APIs so the MSVC gate can
// build and run the tool on the dev host.
#include "snb_tune.h"

#include "platform.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace snbtune {
namespace {

namespace fs = std::filesystem;

std::string trim(const std::string & in) {
    std::size_t b = 0;
    std::size_t e = in.size();
    while (b < e && (in[b] == ' ' || in[b] == '\t' || in[b] == '\r' || in[b] == '\n')) {
        ++b;
    }
    while (e > b && (in[e - 1] == ' ' || in[e - 1] == '\t' || in[e - 1] == '\r' || in[e - 1] == '\n')) {
        --e;
    }
    return in.substr(b, e - b);
}

bool read_text(const fs::path & p, std::string & out) {
    std::ifstream f(p.string().c_str(), std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool read_text_trim(const fs::path & p, std::string & out) {
    std::string s;
    if (!read_text(p, s)) {
        return false;
    }
    out = trim(s);
    return true;
}

std::optional<long long> read_int(const fs::path & p) {
    std::string s;
    if (!read_text_trim(p, s) || s.empty()) {
        return std::nullopt;
    }
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end == s.c_str()) {
        return std::nullopt;
    }
    return v;
}

std::optional<unsigned long long> read_size(const fs::path & p) {
    std::string s;
    if (!read_text_trim(p, s) || s.empty()) {
        return std::nullopt;
    }
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str()) {
        return std::nullopt;
    }
    unsigned long long mul = 1;
    switch (*end) {
        case 'k': case 'K': mul = 1024ull; break;
        case 'm': case 'M': mul = 1024ull * 1024ull; break;
        case 'g': case 'G': mul = 1024ull * 1024ull * 1024ull; break;
        default: break;
    }
    return v * mul;
}

std::vector<int> parse_cpu_list(const std::string & s) {
    std::vector<int> out;
    const char * p = s.c_str();
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\t') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char * end = nullptr;
        const long a = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        p = end;
        long b = a;
        if (*p == '-') {
            ++p;
            b = std::strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            p = end;
        }
        if (b < a || b - a > 4096) {
            break;
        }
        for (long i = a; i <= b; ++i) {
            out.push_back(static_cast<int>(i));
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string sorted_cpu_key(const std::vector<int> & cpus) {
    std::ostringstream ss;
    for (std::size_t i = 0; i < cpus.size(); ++i) {
        if (i != 0) {
            ss << ',';
        }
        ss << cpus[i];
    }
    return ss.str();
}

// "[always] madvise never" -> "always"; "always [madvise] never" -> "madvise".
std::string bracket_choice(const std::string & s) {
    const std::size_t a = s.find('[');
    const std::size_t b = s.find(']');
    if (a == std::string::npos || b == std::string::npos || b <= a) {
        return trim(s);
    }
    return s.substr(a + 1, b - a - 1);
}

void cpuid_ex(int leaf, int sub, int out[4]) {
#if defined(_MSC_VER)
    __cpuidex(out, leaf, sub);
#else
    __asm__ __volatile__("cpuid"
                         : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
                         : "a"(leaf), "c"(sub));
#endif
}

std::string cpuid_brand(void) {
    int r[4];
    cpuid_ex(0x80000000, 0, r);
    if (static_cast<unsigned>(r[0]) < 0x80000004u) {
        return std::string();
    }
    char buf[49];
    std::memset(buf, 0, sizeof(buf));
    for (int i = 0; i < 3; ++i) {
        cpuid_ex(0x80000002 + i, 0, r);
        std::memcpy(buf + i * 16, r, 16);
    }
    return trim(std::string(buf));
}

void cpuid_flags(HostInfo & h) {
    int r[4];
    cpuid_ex(0, 0, r);
    const int max_leaf = r[0];
    if (max_leaf >= 1) {
        cpuid_ex(1, 0, r);
        h.avx    = ((r[2] >> 28) & 1) != 0;
        h.fma    = ((r[2] >> 12) & 1) != 0;
        h.f16c   = ((r[2] >> 29) & 1) != 0;
        h.ssse3  = ((r[2] >>  9) & 1) != 0;
        h.sse42  = ((r[2] >> 20) & 1) != 0;
        h.popcnt = ((r[2] >> 23) & 1) != 0;
    }
    if (max_leaf >= 7) {
        cpuid_ex(7, 0, r);
        h.avx2    = ((r[1] >>  5) & 1) != 0;
        h.avx512f = ((r[1] >> 16) & 1) != 0;
        h.bmi1    = ((r[1] >>  3) & 1) != 0;
        h.bmi2    = ((r[1] >>  8) & 1) != 0;
    }
    int rext[4];
    cpuid_ex(0x80000000, 0, rext);
    if (static_cast<unsigned>(rext[0]) >= 0x80000001u) {
        cpuid_ex(0x80000001, 0, rext);
        h.lzcnt = ((rext[2] >> 5) & 1) != 0;
    }
    h.flags_source = "cpuid";
}

#if defined(_WIN32)
const char * cache_type_name(unsigned type) {
    switch (type) {
        case 0: return "unified";
        case 1: return "instruction";
        case 2: return "data";
        default: return "unknown";
    }
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// host
// ---------------------------------------------------------------------------

bool probe_host(HostInfo & host, std::vector<std::string> & warnings) {
    host = HostInfo();
    host.hostname = platform::hostname();
    host.os = platform::os_name();
    host.kernel = platform::kernel_version();
    host.logical_cpus = platform::logical_cpus();

#if defined(_WIN32)
    host.cpu_model = cpuid_brand();
    if (host.cpu_model.empty()) {
        char buf[512];
        const DWORD n = GetEnvironmentVariableA("PROCESSOR_IDENTIFIER", buf, sizeof(buf));
        host.cpu_model = (n > 0 && n < sizeof(buf)) ? std::string(buf) : "unknown";
    }
    cpuid_flags(host);
#else
    std::string text;
    if (read_text("/proc/cpuinfo", text)) {
        std::istringstream lines(text);
        std::string line;
        std::set<std::string> flags;
        int processors = 0;
        bool have_model = false;
        while (std::getline(lines, line)) {
            if (line.compare(0, 9, "processor") == 0) {
                ++processors;
            } else if (!have_model && line.compare(0, 10, "model name") == 0) {
                const std::size_t colon = line.find(':');
                if (colon != std::string::npos) {
                    host.cpu_model = trim(line.substr(colon + 1));
                    have_model = true;
                }
            } else if (line.compare(0, 5, "flags") == 0) {
                const std::size_t colon = line.find(':');
                if (colon != std::string::npos) {
                    std::istringstream toks(line.substr(colon + 1));
                    std::string t;
                    while (toks >> t) {
                        flags.insert(t);
                    }
                }
            }
        }
        if (processors > 0) {
            host.logical_cpus = processors;
        }
        auto has = [&flags](const char * f) { return flags.count(f) != 0; };
        host.avx     = has("avx");
        host.avx2    = has("avx2");
        host.fma     = has("fma");
        host.f16c    = has("f16c");
        host.avx512f = has("avx512f");
        host.bmi1    = has("bmi1");
        host.bmi2    = has("bmi2");
        host.lzcnt   = has("lzcnt");
        host.ssse3   = has("ssse3");
        host.sse42   = has("sse4_2");
        host.popcnt  = has("popcnt");
        host.flags_source = "proc-cpuinfo";
    } else {
        cpuid_flags(host);
    }
#endif

    if (host.cpu_model.empty()) {
        host.cpu_model = cpuid_brand();
    }
    if (host.cpu_model.empty()) {
        // Nothing available from CPUID (very old/odd CPU): keep it explicit.
        host.cpu_model = "unknown";
    }
    if (host.flags_ok()) {
        // Nothing to say: this is a Sandy-Bridge-like box.
    } else {
        std::ostringstream msg;
        msg << "host CPU flags are not Sandy-Bridge-like (";
        bool first = true;
        auto note = [&](const char * name, bool present, bool wanted) {
            if (present == wanted) {
                return;
            }
            if (!first) {
                msg << ", ";
            }
            first = false;
            msg << (wanted ? "missing " : "present ") << name;
        };
        note("avx", host.avx, true);
        note("avx2", host.avx2, false);
        note("fma", host.fma, false);
        note("f16c", host.f16c, false);
        note("avx512f", host.avx512f, false);
        note("bmi1", host.bmi1, false);
        note("bmi2", host.bmi2, false);
        note("lzcnt", host.lzcnt, false);
        msg << "); numbers from this host are dev-host sanity checks only";
        warnings.push_back(msg.str());
    }
    return true;
}

// ---------------------------------------------------------------------------
// Linux sysfs topology
// ---------------------------------------------------------------------------

bool probe_topology_sysfs(const std::string & root, Topology & topo, std::vector<std::string> & warnings) {
    topo = Topology();
    topo.source = "sysfs";
    const fs::path base(root);
    const fs::path node_root = base / "devices/system/node";
    const fs::path cpu_root  = base / "devices/system/cpu";

    std::error_code ec;
    if (!fs::is_directory(node_root, ec)) {
        warnings.push_back("sysfs: no NUMA node directory at " + node_root.string());
        return false;
    }

    // --- nodes -------------------------------------------------------------
    std::map<int, fs::path> node_dirs;
    for (fs::directory_iterator it(node_root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() > 4 && name.compare(0, 4, "node") == 0) {
            char * endp = nullptr;
            const long id = std::strtol(name.c_str() + 4, &endp, 10);
            if (endp != name.c_str() + 4 && *endp == '\0' && id >= 0 && id < 4096) {
                node_dirs[static_cast<int>(id)] = it->path();
            }
        }
    }
    if (ec) {
        warnings.push_back("sysfs: cannot list " + node_root.string() + ": " + ec.message());
        return false;
    }
    if (node_dirs.empty()) {
        warnings.push_back("sysfs: no node* entries under " + node_root.string());
        return false;
    }

    for (const auto & kv : node_dirs) {
        NumaNode node;
        node.id = kv.first;
        std::string cpus;
        if (read_text_trim(kv.second / "cpulist", cpus)) {
            node.cpus = parse_cpu_list(cpus);
        } else {
            warnings.push_back("sysfs: node" + std::to_string(node.id) + " has no cpulist");
        }
        std::string meminfo;
        if (read_text(kv.second / "meminfo", meminfo)) {
            const std::size_t pos = meminfo.find("MemTotal:");
            if (pos != std::string::npos) {
                const char * p = meminfo.c_str() + pos + 9;
                char * endp = nullptr;
                const unsigned long long kb = std::strtoull(p, &endp, 10);
                if (endp != p) {
                    node.mem_bytes = kb * 1024ull;
                    node.mem_known = true;
                }
            }
        }
        topo.nodes.push_back(std::move(node));
    }

    // --- distances ---------------------------------------------------------
    std::vector<std::vector<int>> dist(topo.nodes.size(), std::vector<int>(topo.nodes.size(), 0));
    bool distance_known = true;
    for (std::size_t i = 0; i < topo.nodes.size(); ++i) {
        std::string row;
        if (!read_text_trim(node_dirs[topo.nodes[i].id] / "distance", row)) {
            distance_known = false;
            break;
        }
        std::istringstream iss(row);
        std::vector<int> vals;
        int v = 0;
        while (iss >> v) {
            vals.push_back(v);
        }
        if (vals.size() != topo.nodes.size()) {
            distance_known = false;
            break;
        }
        dist[i] = vals;
    }
    if (!distance_known) {
        warnings.push_back("sysfs: node distance (SLIT) not readable or malformed; using identity");
        dist.assign(topo.nodes.size(), std::vector<int>(topo.nodes.size(), 10));
    }
    topo.distance = dist;
    topo.distance_known = distance_known;

    // --- cpus --------------------------------------------------------------
    std::vector<int> present;
    {
        std::error_code ec2;
        if (fs::is_directory(cpu_root, ec2)) {
            for (fs::directory_iterator it(cpu_root, ec2), end; !ec2 && it != end; it.increment(ec2)) {
                const std::string name = it->path().filename().string();
                if (name.size() > 3 && name.compare(0, 3, "cpu") == 0) {
                    char * endp = nullptr;
                    const long id = std::strtol(name.c_str() + 3, &endp, 10);
                    if (endp != name.c_str() + 3 && *endp == '\0' && id >= 0) {
                        std::string online = "1";
                        read_text_trim(it->path() / "online", online);  // absent = always online
                        if (online != "0") {
                            present.push_back(static_cast<int>(id));
                        }
                    }
                }
            }
        }
    }
    std::sort(present.begin(), present.end());
    present.erase(std::unique(present.begin(), present.end()), present.end());

    if (present.empty()) {
        // Nodes with cpulists but no cpu dirs (very unusual): synthesize.
        warnings.push_back("sysfs: no cpu*/ directories; deriving CPUs from node cpulists");
        for (const NumaNode & n : topo.nodes) {
            for (const int cpu : n.cpus) {
                present.push_back(cpu);
            }
        }
        std::sort(present.begin(), present.end());
        present.erase(std::unique(present.begin(), present.end()), present.end());
    }

    std::map<int, CpuInfo> cpu_map;
    for (const int cpu : present) {
        const fs::path dir = cpu_root / ("cpu" + std::to_string(cpu)) / "topology";
        CpuInfo info;
        info.id = cpu;
        const std::optional<long long> pkg = read_int(dir / "physical_package_id");
        const std::optional<long long> core = read_int(dir / "core_id");
        if (pkg) {
            info.package_id = static_cast<int>(*pkg);
        }
        if (core) {
            info.core_id = static_cast<int>(*core);
        }
        std::string sib;
        if (read_text_trim(dir / "thread_siblings_list", sib)) {
            info.siblings = parse_cpu_list(sib);
        }
        if (info.siblings.empty()) {
            info.siblings.push_back(cpu);
        }
        cpu_map[cpu] = info;
    }

    // Node membership: node cpulist entries that exist, or package fallback.
    std::map<int, int> cpu_to_node;
    for (const NumaNode & n : topo.nodes) {
        for (const int cpu : n.cpus) {
            if (cpu_map.count(cpu) != 0) {
                cpu_to_node[cpu] = n.id;
            }
        }
    }
    if (cpu_to_node.size() != cpu_map.size()) {
        std::set<int> pkg_set;
        for (const auto & kv : cpu_map) {
            pkg_set.insert(kv.second.package_id);
        }
        const bool packages_match_nodes =
            static_cast<int>(pkg_set.size()) == static_cast<int>(topo.nodes.size());
        for (auto & kv : cpu_map) {
            if (cpu_to_node.count(kv.first) == 0) {
                if (packages_match_nodes && kv.second.package_id >= 0) {
                    cpu_to_node[kv.first] = kv.second.package_id;
                } else {
                    cpu_to_node[kv.first] = topo.nodes.front().id;
                }
                warnings.push_back("sysfs: cpu" + std::to_string(kv.first) +
                                   " not in any node cpulist; assigned node " +
                                   std::to_string(cpu_to_node[kv.first]));
            }
        }
    }

    bool missing_pkg = false;
    bool missing_core = false;
    topo.cpus.clear();
    for (auto & kv : cpu_map) {
        CpuInfo & info = kv.second;
        const auto nit = cpu_to_node.find(info.id);
        info.node_id = nit != cpu_to_node.end() ? nit->second : 0;
        if (info.package_id < 0) {
            info.package_id = info.node_id;
            missing_pkg = true;
        }
        if (info.core_id < 0) {
            missing_core = true;
            info.core_id = info.id;  // unique: worst case we count threads as cores
        }
        topo.cpus.push_back(info);
    }
    if (missing_pkg) {
        warnings.push_back("sysfs: physical_package_id missing; package = NUMA node");
    }
    if (missing_core) {
        warnings.push_back("sysfs: core_id missing; falling back to one core per CPU (threads/core wrong)");
    }

    // Rebuild node cpu lists from what actually exists.
    for (NumaNode & n : topo.nodes) {
        n.cpus.clear();
    }
    for (const CpuInfo & c : topo.cpus) {
        for (NumaNode & n : topo.nodes) {
            if (n.id == c.node_id) {
                n.cpus.push_back(c.id);
                break;
            }
        }
    }

    // --- packages / cores / threads ---------------------------------------
    std::set<int> pkgs;
    std::set<std::pair<int, int>> cores;
    int max_threads_per_core = 0;
    for (const CpuInfo & c : topo.cpus) {
        pkgs.insert(c.package_id);
        cores.insert({c.package_id, c.core_id});
        max_threads_per_core = std::max(max_threads_per_core, static_cast<int>(c.siblings.size()));
    }
    topo.packages = static_cast<int>(pkgs.size());
    topo.cores = static_cast<int>(cores.size());
    topo.threads_per_core = max_threads_per_core > 0 ? max_threads_per_core : 1;
    if (!topo.cpus.empty() && topo.cores > 0) {
        const int derived = static_cast<int>(topo.cpus.size()) / topo.cores;
        if (derived > 0 && derived != topo.threads_per_core) {
            topo.threads_per_core = derived;
        }
    }

    // --- caches ------------------------------------------------------------
    // sysfs repeats the cache directories on every CPU; scan them all and keep
    // one entry per cache instance (level, type, geometry, shared CPUs) so a
    // multi-socket box reports every L3 rather than only cpu0's.
    {
        std::map<std::string, CacheInfo> unique;
        for (const int cpu : present) {
            const fs::path cache_root = cpu_root / ("cpu" + std::to_string(cpu)) / "cache";
            std::error_code ec2;
            std::vector<fs::path> index_dirs;
            if (fs::is_directory(cache_root, ec2)) {
                for (fs::directory_iterator it(cache_root, ec2), end; !ec2 && it != end; it.increment(ec2)) {
                    const std::string name = it->path().filename().string();
                    if (name.compare(0, 5, "index") == 0) {
                        index_dirs.push_back(it->path());
                    }
                }
            }
            std::sort(index_dirs.begin(), index_dirs.end());
            for (const fs::path & dir : index_dirs) {
                CacheInfo c;
                const std::optional<long long> level = read_int(dir / "level");
                if (!level) {
                    continue;
                }
                c.level = static_cast<int>(*level);
                std::string type = "unified";
                read_text_trim(dir / "type", type);
                std::transform(type.begin(), type.end(), type.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                c.type = type;
                const std::optional<unsigned long long> size = read_size(dir / "size");
                if (size) {
                    c.size_bytes = *size;
                }
                const std::optional<long long> line = read_int(dir / "coherency_line_size");
                if (line && *line > 0) {
                    c.line_bytes = static_cast<std::uint64_t>(*line);
                }
                const std::optional<long long> ways = read_int(dir / "ways_of_associativity");
                if (ways && *ways > 0) {
                    c.ways = static_cast<int>(*ways);
                }
                std::string shared;
                if (read_text_trim(dir / "shared_cpu_list", shared)) {
                    c.shared_cpus = parse_cpu_list(shared);
                }
                if (c.shared_cpus.empty()) {
                    c.shared_cpus.push_back(cpu);
                }
                const std::string key = std::to_string(c.level) + "|" + c.type + "|" +
                                        std::to_string(c.size_bytes) + "|" + std::to_string(c.line_bytes) + "|" +
                                        std::to_string(c.ways) + "|" + sorted_cpu_key(c.shared_cpus);
                if (unique.emplace(key, c).second && c.level == 3) {
                    topo.l3_bytes_total += c.size_bytes;
                }
            }
        }
        for (auto & kv : unique) {
            topo.caches.push_back(std::move(kv.second));
        }
    }
    if (topo.l3_bytes_total == 0 && !topo.caches.empty()) {
        warnings.push_back("sysfs: no level-3 cache found; buffer sizing falls back to defaults");
    }

    return !topo.cpus.empty();
}

// ---------------------------------------------------------------------------
// Windows fallback (single NUMA node on the dev host)
// ---------------------------------------------------------------------------

#if defined(_WIN32)

namespace {

std::vector<unsigned char> lpi_ex(LOGICAL_PROCESSOR_RELATIONSHIP rel) {
    DWORD len = 0;
    (void) GetLogicalProcessorInformationEx(rel, nullptr, &len);
    if (len == 0) {
        return std::vector<unsigned char>();
    }
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        return std::vector<unsigned char>();
    }
    buf.resize(len);
    return buf;
}

std::vector<int> mask_to_cpus(KAFFINITY mask) {
    std::vector<int> out;
    for (int b = 0; b < 64; ++b) {
        if ((mask & (static_cast<KAFFINITY>(1) << b)) != 0) {
            out.push_back(b);
        }
    }
    return out;
}

}  // namespace

bool probe_topology_windows(Topology & topo, std::vector<std::string> & warnings) {
    topo = Topology();
    topo.source = "windows-api";

    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) {
        highest = 0;
    }
    for (ULONG n = 0; n <= highest; ++n) {
        GROUP_AFFINITY ga;
        std::memset(&ga, 0, sizeof(ga));
        NumaNode node;
        node.id = static_cast<int>(n);
        if (GetNumaNodeProcessorMaskEx(static_cast<USHORT>(n), &ga)) {
            node.cpus = mask_to_cpus(ga.Mask);
            if (ga.Group != 0) {
                // Processor groups: CPU ids above 63 need the group offset.
                for (int & c : node.cpus) {
                    c += static_cast<int>(ga.Group) * 64;
                }
            }
        }
        topo.nodes.push_back(std::move(node));
    }
    if (topo.nodes.size() <= 1) {
        warnings.push_back("windows API: single NUMA node (dev host); memory binding unavailable, "
                           "the bandwidth matrix has one cell");
    }

    // Packages and cores from the logical processor information.
    std::vector<std::vector<int>> core_cpus;
    int package_count = 0;
    const std::vector<unsigned char> all = lpi_ex(RelationAll);
    if (!all.empty()) {
        std::size_t off = 0;
        while (off + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= all.size()) {
            const auto * rec =
                reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(all.data() + off);
            if (rec->Relationship == RelationProcessorPackage) {
                ++package_count;
            } else if (rec->Relationship == RelationProcessorCore) {
                std::vector<int> cpus;
                for (WORD g = 0; g < rec->Processor.GroupCount; ++g) {
                    const std::vector<int> part = mask_to_cpus(rec->Processor.GroupMask[g].Mask);
                    for (const int c : part) {
                        cpus.push_back(c + static_cast<int>(rec->Processor.GroupMask[g].Group) * 64);
                    }
                }
                if (!cpus.empty()) {
                    core_cpus.push_back(std::move(cpus));
                }
            } else if (rec->Relationship == RelationCache) {
                CacheInfo c;
                c.level = rec->Cache.Level;
                c.type = cache_type_name(static_cast<unsigned>(rec->Cache.Type));
                c.size_bytes = rec->Cache.CacheSize;
                c.line_bytes = rec->Cache.LineSize;
                c.ways = rec->Cache.Associativity;
                // One processor group in practice (<= 64 logical CPUs here).
                const std::vector<int> part = mask_to_cpus(rec->Cache.GroupMask.Mask);
                for (const int cc : part) {
                    c.shared_cpus.push_back(cc + static_cast<int>(rec->Cache.GroupMask.Group) * 64);
                }
                if (c.level == 3) {
                    topo.l3_bytes_total += c.size_bytes;
                }
                topo.caches.push_back(std::move(c));
            }
            off += rec->Size;
        }
    }
    topo.packages = std::max(1, package_count);

    // Build per-CPU info: one node, package 0, core = index of the core record.
    const int logical = platform::logical_cpus();
    std::vector<int> core_of_cpu(static_cast<std::size_t>(logical), -1);
    for (std::size_t i = 0; i < core_cpus.size(); ++i) {
        for (const int cpu : core_cpus[i]) {
            if (cpu >= 0 && cpu < logical) {
                core_of_cpu[static_cast<std::size_t>(cpu)] = static_cast<int>(i);
            }
        }
    }
    for (int cpu = 0; cpu < logical; ++cpu) {
        CpuInfo info;
        info.id = cpu;
        info.node_id = 0;
        info.package_id = 0;
        info.core_id = core_of_cpu[static_cast<std::size_t>(cpu)];
        if (info.core_id < 0) {
            info.core_id = cpu;
        }
        info.siblings.push_back(cpu);
        topo.cpus.push_back(std::move(info));
    }
    std::set<std::pair<int, int>> cores;
    for (const CpuInfo & c : topo.cpus) {
        cores.insert({c.package_id, c.core_id});
    }
    topo.cores = static_cast<int>(cores.size());
    topo.threads_per_core = topo.cores > 0 ? static_cast<int>(topo.cpus.size()) / topo.cores : 1;
    if (topo.threads_per_core < 1) {
        topo.threads_per_core = 1;
    }
    // Fill hardware thread siblings from the core records.
    for (CpuInfo & c : topo.cpus) {
        for (const auto & group : core_cpus) {
            if (std::find(group.begin(), group.end(), c.id) != group.end()) {
                c.siblings = group;
                break;
            }
        }
    }
    topo.nodes[0].cpus.clear();
    for (const CpuInfo & c : topo.cpus) {
        topo.nodes[0].cpus.push_back(c.id);
    }
    topo.distance.assign(topo.nodes.size(), std::vector<int>(topo.nodes.size(), 10));
    topo.distance_known = false;
    if (topo.l3_bytes_total == 0) {
        warnings.push_back("windows API: L3 size unknown");
    }
    return !topo.cpus.empty();
}

#endif  // _WIN32

// ---------------------------------------------------------------------------
// kernel knobs (preflight, D25)
// ---------------------------------------------------------------------------

bool probe_kernel_knobs(KernelKnobs & knobs, const std::string & sysfs_root, std::vector<std::string> & warnings) {
    knobs = KernelKnobs();
#if defined(_WIN32)
    (void) sysfs_root;
    (void) warnings;
    return false;
#else
    const fs::path base(sysfs_root.empty() ? "/sys" : sysfs_root);
    const bool live = (base == fs::path("/sys"));
    std::string value;

    if (read_text_trim("/proc/sys/kernel/numa_balancing", value)) {
        knobs.numa_balancing = value;
    }
    if (read_text_trim("/proc/sys/vm/zone_reclaim_mode", value)) {
        knobs.zone_reclaim_mode = value;
    }
    if (read_text_trim(base / "kernel/mm/transparent_hugepage/enabled", value)) {
        knobs.thp_enabled = bracket_choice(value);
    }
    if (read_text_trim(base / "kernel/mm/transparent_hugepage/defrag", value)) {
        knobs.thp_defrag = bracket_choice(value);
    }
    if (read_text_trim(base / "devices/system/cpu/cpu0/cpufreq/scaling_governor", value)) {
        knobs.cpufreq_governor = value;
    }
    if (read_text_trim(base / "module/intel_idle/parameters/max_cstate", value)) {
        knobs.intel_idle_max_cstate = value;
    }

    if (live) {
        if (knobs.numa_balancing && *knobs.numa_balancing != "0") {
            warnings.push_back("kernel.numa_balancing=" + *knobs.numa_balancing +
                               " (expected 0: auto-numa fights explicit placement)");
        }
        if (!knobs.thp_enabled) {
            warnings.push_back("transparent_hugepage/enabled not readable");
        } else if (*knobs.thp_enabled == "never") {
            warnings.push_back("transparent_hugepage is 'never': MADV_HUGEPAGE will be ignored");
        }
        if (!knobs.cpufreq_governor) {
            warnings.push_back("cpufreq governor not readable (intel_pstate may hide it; check BIOS/perf mode)");
        } else if (*knobs.cpufreq_governor != "performance") {
            warnings.push_back("cpufreq governor is '" + *knobs.cpufreq_governor +
                               "' (target expects performance)");
        }
    }
    return knobs.numa_balancing.has_value() || knobs.thp_enabled.has_value();
#endif
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

const CpuInfo * find_cpu(const Topology & topo, int cpu) {
    const auto it = std::lower_bound(topo.cpus.begin(), topo.cpus.end(), cpu,
                                     [](const CpuInfo & c, int id) { return c.id < id; });
    if (it == topo.cpus.end() || it->id != cpu) {
        return nullptr;
    }
    return &(*it);
}

int node_thread_count(const Topology & topo, int node) {
    for (const NumaNode & n : topo.nodes) {
        if (n.id == node) {
            return static_cast<int>(n.cpus.size());
        }
    }
    return 0;
}

int node_core_count(const Topology & topo, int node) {
    std::set<std::pair<int, int>> cores;
    for (const NumaNode & n : topo.nodes) {
        if (n.id != node) {
            continue;
        }
        for (const int cpu : n.cpus) {
            if (const CpuInfo * c = find_cpu(topo, cpu)) {
                cores.insert({c->package_id, c->core_id});
            }
        }
    }
    return static_cast<int>(cores.size());
}

std::vector<int> select_cpus(const Topology & topo, const std::vector<int> & nodes, int threads) {
    std::vector<int> wanted = nodes;
    if (wanted.empty()) {
        for (const NumaNode & n : topo.nodes) {
            wanted.push_back(n.id);
        }
    }
    if (threads <= 0) {
        return std::vector<int>();
    }

    std::vector<std::vector<int>> primary;
    std::vector<std::vector<int>> secondary;
    for (const int node_id : wanted) {
        const NumaNode * node = nullptr;
        for (const NumaNode & n : topo.nodes) {
            if (n.id == node_id) {
                node = &n;
                break;
            }
        }
        if (node == nullptr) {
            continue;
        }
        std::vector<int> prim;
        std::vector<int> sec;
        std::set<std::pair<int, int>> seen_cores;
        std::vector<int> cpus = node->cpus;
        std::sort(cpus.begin(), cpus.end());
        for (const int cpu : cpus) {
            const CpuInfo * c = find_cpu(topo, cpu);
            if (c != nullptr && seen_cores.insert({c->package_id, c->core_id}).second) {
                prim.push_back(cpu);
            } else {
                sec.push_back(cpu);
            }
        }
        primary.push_back(std::move(prim));
        secondary.push_back(std::move(sec));
    }

    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(threads));
    for (const auto & group : primary) {
        for (const int cpu : group) {
            if (static_cast<int>(out.size()) >= threads) {
                return out;
            }
            out.push_back(cpu);
        }
    }
    for (const auto & group : secondary) {
        for (const int cpu : group) {
            if (static_cast<int>(out.size()) >= threads) {
                return out;
            }
            out.push_back(cpu);
        }
    }
    return out;
}

}  // namespace snbtune
