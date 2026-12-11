// Platform helpers. Linux is the target; Windows is the dev fallback (single
// NUMA node, no memory binding) so the MSVC gate can build and run the tool.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "platform.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <cerrno>
#include <csignal>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

// mbind() constants: taken from <linux/mempolicy.h>. Defining them here keeps
// libnuma out of the build (hard rule: no libnuma dependency).
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT 1
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE 2
#endif

namespace snbtune {
namespace platform {

double now_seconds(void) {
    const std::chrono::steady_clock::time_point tp = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(tp.time_since_epoch()).count();
}

const char * os_name(void) {
#if defined(_WIN32)
    return "windows";
#else
    return "linux";
#endif
}

int logical_cpus(void) {
#if defined(_WIN32)
    return static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
#else
    const long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<int>(n) : 1;
#endif
}

std::string hostname(void) {
    char buf[256] = {0};
#if defined(_WIN32)
    DWORD len = static_cast<DWORD>(sizeof(buf));
    if (!GetComputerNameA(buf, &len)) {
        return "unknown";
    }
#else
    if (gethostname(buf, sizeof(buf) - 1) != 0) {
        return "unknown";
    }
#endif
    return std::string(buf);
}

std::string kernel_version(void) {
#if defined(_WIN32)
    // RtlGetVersion reports the real build (GetVersionEx lies since Win 8.1).
    typedef LONG(WINAPI * RtlGetVersionFn)(PRTL_OSVERSIONINFOW);
    std::ostringstream ss;
    const HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    RtlGetVersionFn fn = nullptr;
    if (ntdll != nullptr) {
        fn = reinterpret_cast<RtlGetVersionFn>(reinterpret_cast<void *>(
            GetProcAddress(ntdll, "RtlGetVersion")));
    }
    if (fn != nullptr) {
        RTL_OSVERSIONINFOW vi;
        std::memset(&vi, 0, sizeof(vi));
        vi.dwOSVersionInfoSize = sizeof(vi);
        if (fn(&vi) == 0) {
            ss << "Windows " << vi.dwMajorVersion << "." << vi.dwMinorVersion << "." << vi.dwBuildNumber;
            return ss.str();
        }
    }
    return "Windows (unknown build)";
#else
    std::ifstream f("/proc/sys/kernel/osrelease");
    std::string s;
    if (f && std::getline(f, s) && !s.empty()) {
        return s;
    }
    return "unknown";
#endif
}

// The affinity the process started with, captured before the first pin so unpin can restore it
// (a taskset/numactl restriction of the caller must survive a first-touch pin).
#if defined(_WIN32)
static GROUP_AFFINITY g_saved_group_affinity;
#else
static cpu_set_t g_saved_affinity;
#endif
static bool g_saved_affinity_valid = false;

static void save_affinity_once(void) {
    if (g_saved_affinity_valid) {
        return;
    }
#if defined(_WIN32)
    GROUP_AFFINITY ga;
    std::memset(&ga, 0, sizeof(ga));
    if (GetThreadGroupAffinity(GetCurrentThread(), &ga)) {
        g_saved_group_affinity = ga;
        g_saved_affinity_valid  = true;
    }
#else
    if (pthread_getaffinity_np(pthread_self(), sizeof(g_saved_affinity), &g_saved_affinity) == 0) {
        g_saved_affinity_valid = true;
    }
#endif
}

bool unpin_current_thread(void) {
    if (!g_saved_affinity_valid) {
        return false;
    }
#if defined(_WIN32)
    return SetThreadGroupAffinity(GetCurrentThread(), &g_saved_group_affinity, nullptr) != 0;
#else
    return pthread_setaffinity_np(pthread_self(), sizeof(g_saved_affinity), &g_saved_affinity) == 0;
#endif
}

static std::atomic<int> g_pin_failures{0};

int pin_failures(void) {
    return g_pin_failures.load();
}

std::vector<int> cpus_outside_affinity(const std::vector<int> & cpus) {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0 || CPU_COUNT(&set) == 0) {
        return out;
    }
    for (const int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE && !CPU_ISSET(c, &set)) {
            out.push_back(c);
        }
    }
#else
    (void) cpus;
#endif
    return out;
}

static bool pin_current_thread_impl(int cpu);

bool pin_current_thread(int cpu) {
    const bool ok = pin_current_thread_impl(cpu);
    if (!ok) {
        g_pin_failures.fetch_add(1);
    }
    return ok;
}

static bool pin_current_thread_impl(int cpu) {
    if (cpu < 0) {
        return false;
    }
    save_affinity_once();
#if defined(_WIN32)
    // One processor group = 64 logical CPUs; target has 64, dev host 12.
    GROUP_AFFINITY ga;
    std::memset(&ga, 0, sizeof(ga));
    ga.Group = static_cast<WORD>(cpu / 64);
    ga.Mask = static_cast<KAFFINITY>(1ull << (cpu % 64));
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#endif
}

int bind_memory_to_node(void * addr, std::size_t len, int node) {
#if defined(__linux__)
    if (addr == nullptr || len == 0 || node < 0 || node >= 64) {
        return -1;
    }
    unsigned long nodemask = 1ul << node;
    // maxnode is in bits: one word is enough for 64 nodes.
    const long rc = syscall(SYS_mbind, addr, len, MPOL_BIND, &nodemask,
                            static_cast<unsigned long>(8 * sizeof(nodemask)),
                            static_cast<unsigned long>(MPOL_MF_MOVE | MPOL_MF_STRICT));
    if (rc == 0) {
        return 0;
    }
    return errno != 0 ? errno : 1;
#else
    (void) addr;
    (void) len;
    (void) node;
    return -1;
#endif
}

bool madvise_hugepage(void * addr, std::size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (addr == nullptr || len == 0) {
        return false;
    }
    return madvise(addr, len, MADV_HUGEPAGE) == 0;
#else
    (void) addr;
    (void) len;
    return false;
#endif
}

long anon_hugepages_kb(const void * addr, std::size_t len) {
#if defined(__linux__)
    if (addr == nullptr || len == 0) {
        return -1;
    }
    std::ifstream f("/proc/self/smaps");
    if (!f) {
        return -1;
    }
    const unsigned long long lo = reinterpret_cast<unsigned long long>(addr);
    const unsigned long long hi = lo + len;
    long total = 0;
    bool in_range = false;
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx", &a, &b) == 2) {
            in_range = (a < hi && b > lo);
            continue;
        }
        if (in_range && line.rfind("AnonHugePages:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str(), "AnonHugePages: %ld kB", &kb) == 1) {
                total += kb;
            }
        }
    }
    return total;
#else
    (void) addr;
    (void) len;
    return -1;
#endif
}

}  // namespace platform
}  // namespace snbtune
