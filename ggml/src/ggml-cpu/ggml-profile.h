#pragma once

// Opt-in per-op profiler for the CPU backend (task 038).
//
//   GGML_CPU_PROFILE=1                enable collection (default: off, one predictable branch per node)
//   LLAMA_PROFILE_OUT=path/prefix     write <prefix>.json + <prefix>.md at exit (implies enable)
//   GGML_PROFILE_BATCH=1              which graph batch size to record (default 1 = decode graphs)
//
// The field kit runs a short decode benchmark with it for every NUMA mode x barrier mode, so the
// report shows where a token's time really goes: per (op, src0 type), per layer role, with the
// bytes a matmul actually read, the achieved GB/s, the barrier/idle share and the straggler share.
//
// It times graph nodes only; it never changes node order, types, work split or any value, so the
// logits are bit-identical with it on and off (proved in the PR of task 038). Collection is
// skipped entirely when the env var is unset: ggml_cpu_prof_enabled stays 0 and the compute loop
// takes one branch per node.

#include <stdint.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// 0 = off (default). Read once per graph by the compute loop into a local.
extern int ggml_cpu_prof_enabled;

// Reads the env vars above once; idempotent, called from ggml_cpu_init().
void ggml_cpu_prof_init(void);

struct ggml_threadpool; // opaque, defined in ggml-cpu.c (only queried for its barrier config)

// Called from ggml_graph_compute() (single-threaded, before the workers start): decides whether
// this graph is recorded and sizes the per-thread time arrays.
void ggml_cpu_prof_graph_prepare(struct ggml_cgraph * cgraph, int n_threads,
                                 const struct ggml_threadpool * tp);

// Current monotonic time in ns (0 when the profiler is off; the caller does not call it then).
int64_t ggml_cpu_prof_stamp(void);

// Per-node hook, called by every compute thread right after the node (or fused group) it just ran.
// `slot` is the loop index of the first node of the group (the time is attributed there),
// `node` is the node whose op actually executed (the fused one when ops were fused).
void ggml_cpu_prof_node(int ith, int slot, const struct ggml_tensor * node, int64_t t0);

// Called by thread 0 after the graph's last barrier: folds the recorded times into the aggregates.
void ggml_cpu_prof_graph_finish(int ith);

// Writes <path>.json and <path>.md (path without the extension; ".json" is stripped).
// Returns 0 on success, 1 if nothing was written.
int ggml_cpu_prof_write(const char * path);

// The path from LLAMA_PROFILE_OUT (empty when unset); registered with atexit at init.
const char * ggml_cpu_prof_out_path(void);

#ifdef __cplusplus
}
#endif
