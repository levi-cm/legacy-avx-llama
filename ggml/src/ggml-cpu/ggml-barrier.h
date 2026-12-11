#pragma once

// Hierarchical, NUMA-aware threadpool barrier (task 009).
//
// The barrier state lives inside `struct ggml_threadpool` (ggml-cpu.c) and is driven by
// ggml_barrier(). The declarations below are the small (opaque) surface that is also used by
// tests/test-barrier-hier.cpp, which allocates standalone barrier objects and drives them from
// its own threads with a per-thread slot protocol -- that is the only way to test the barrier
// itself rather than "some graph computed with it".
//
// The implementation (and the struct definition) is in ggml-cpu.c next to ggml_barrier(),
// because the file carries the project's portable C11 atomics shim.

#include <stdbool.h>

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Number of groups the barrier is allowed to have; equals GGML_NUMA_MAX_NODES.
#define GGML_BARRIER_MAX_GROUPS 8

// Barrier implementations. The flat one is mainline llama.cpp: one contended counter plus one
// released flag for the whole pool. The hierarchical one is per-NUMA-node counters plus a small
// root barrier (see ggml-cpu.c).
#define GGML_BARRIER_MODE_FLAT 0
#define GGML_BARRIER_MODE_HIER 1

struct ggml_barrier_hier; // opaque, defined in ggml-cpu.c
struct ggml_threadpool;   // opaque, defined in ggml-cpu.c

// Number of NUMA nodes detected by ggml_numa_init(), 1 when NUMA is off/unavailable.
// Test override: GGML_BARRIER_FAKE_NODES=<n> pretends the machine has n nodes (1..MAX_GROUPS).
GGML_BACKEND_API int ggml_barrier_default_n_groups(void);

// Standalone barrier with `n_threads` participants, partitioned into `n_groups` groups
// (thread i belongs to group i % n_groups). Returns NULL on allocation failure.
GGML_BACKEND_API struct ggml_barrier_hier * ggml_barrier_hier_new(int n_threads, int n_groups);
GGML_BACKEND_API void                       ggml_barrier_hier_free(struct ggml_barrier_hier * barrier);

// One barrier generation: must be called by every active thread (index 0 .. n_active-1).
// A no-op when n_active <= 1.
GGML_BACKEND_API void ggml_barrier_hier_wait(struct ggml_barrier_hier * barrier, int ith, int n_active);

GGML_BACKEND_API int ggml_barrier_hier_n_groups(const struct ggml_barrier_hier * barrier);
GGML_BACKEND_API int ggml_barrier_hier_group_of(const struct ggml_barrier_hier * barrier, int ith);

// Barrier configuration a threadpool actually uses (GGML_BARRIER_MODE_* / group count).
GGML_BACKEND_API int ggml_barrier_pool_mode(const struct ggml_threadpool * threadpool);
GGML_BACKEND_API int ggml_barrier_pool_n_groups(const struct ggml_threadpool * threadpool);

#ifdef __cplusplus
}
#endif
