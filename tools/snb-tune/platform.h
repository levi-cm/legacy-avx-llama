// Small platform helpers: clock, affinity, NUMA memory binding, THP probing.
// Sandy Bridge only: the spin hint is PAUSE, no other CPU-specific code here.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace snbtune {
namespace platform {

// Monotonic wall clock in seconds (steady_clock: no TSC assumptions).
double now_seconds(void);

// Pins the calling thread to one logical CPU. Returns false if the OS refused.
bool pin_current_thread(int cpu);

// task 056: how many pin_current_thread() calls the OS refused (a refused pin leaves the thread
// floating, so that measurement is not the CPU/node it claims to be).
int pin_failures(void);

// task 056: CPUs of `cpus` outside the affinity this process started with (taskset, numactl -C/-N,
// cgroup cpuset): pins to them fail. Empty on Windows / when the affinity cannot be read.
std::vector<int> cpus_outside_affinity(const std::vector<int> & cpus);

// Restores the affinity the process started with (after a pin_current_thread() for a first-touch
// fill). Returns false when nothing was pinned or the OS refused.
bool unpin_current_thread(void);

// Binds an anonymous memory range to a NUMA node.
// Returns 0 on success, >0 on OS error (errno / GetLastError), -1 if the
// platform or the build has no memory binding (Windows dev fallback).
int bind_memory_to_node(void * addr, std::size_t len, int node);

// Asks the kernel for transparent huge pages on [addr, addr+len).
bool madvise_hugepage(void * addr, std::size_t len);

// Huge-page backed bytes in [addr, addr+len) according to /proc/self/smaps.
// -1 = unknown / not Linux.
long anon_hugepages_kb(const void * addr, std::size_t len);

const char * os_name(void);              // "linux" | "windows"
std::string kernel_version(void);        // "6.12.0" | "Windows 10.0.26200"
std::string hostname(void);
int logical_cpus(void);

// Spin-wait hint (PAUSE on SNB; no-op elsewhere).
inline void relax_cpu(void) {
#if defined(_MSC_VER)
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
}

}  // namespace platform
}  // namespace snbtune
