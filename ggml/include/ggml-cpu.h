#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

    // the compute plan that needs to be prepared for ggml_graph_compute()
    // since https://github.com/ggml-org/ggml/issues/287
    struct ggml_cplan {
        size_t    work_size; // size of work buffer, calculated by `ggml_graph_plan()`
        uint8_t * work_data; // work buffer, to be allocated by caller before calling to `ggml_graph_compute()`

        int n_threads;
        struct ggml_threadpool * threadpool;

        // abort ggml_graph_compute when true
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // use only reference implementations
        bool use_ref;

        // task 018: bytes of the dedicated packed-src1 region, which sits in front of the work buffer
        // (work_data + [0, src1_pack_size), with wdata = work_data + pad64(src1_pack_size)). 0 = reuse off.
        size_t src1_pack_size;
    };

    // numa strategies
    enum ggml_numa_strategy {
        GGML_NUMA_STRATEGY_DISABLED   = 0,
        GGML_NUMA_STRATEGY_DISTRIBUTE = 1,
        GGML_NUMA_STRATEGY_ISOLATE    = 2,
        GGML_NUMA_STRATEGY_NUMACTL    = 3,
        GGML_NUMA_STRATEGY_MIRROR     = 4,
        GGML_NUMA_STRATEGY_REPLICATE  = 5, // distribute threads + per-node weight replicas (CPU_NUMA_REPL buffer type)
        GGML_NUMA_STRATEGY_COUNT
    };

    GGML_BACKEND_API void    ggml_numa_init(enum ggml_numa_strategy numa); // call once for better performance on NUMA systems
    GGML_BACKEND_API bool    ggml_is_numa(void); // true if init detected that system has >1 NUMA node

    // NUMA weight replication (GGML_NUMA_STRATEGY_REPLICATE; GGML_NUMA_FAKE_NODES=N fakes N nodes)
    // buffer type holding one copy of each tensor per node, NULL unless replication is on
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_repl_buffer_type(void);
    GGML_BACKEND_API int                        ggml_backend_cpu_numa_repl_n_replicas(void);
    // Exact allocation size of a node part, including page padding (also valid on metadata-only tensors).
    GGML_BACKEND_API size_t ggml_backend_cpu_numa_shard_alloc_size(const struct ggml_tensor * tensor, int node);
    GGML_BACKEND_API bool ggml_backend_cpu_numa_is_fake(void);
    // task 056: sysfs id of executor node k (replica/part k). Nodes outside the process affinity (numactl,
    // taskset, cgroup) and CPU-less nodes are not executor nodes, so k == id only on an unrestricted box.
    GGML_BACKEND_API int  ggml_backend_cpu_numa_node_id(int k);
    // address of a tensor's copy on node `node`, NULL if the tensor is not in a replica buffer (tests/diagnostics)
    GGML_BACKEND_API void *                     ggml_backend_cpu_numa_repl_replica_data(const struct ggml_tensor * tensor, int node);
    // routed experts row-sharded by node (task 032; on by default with REPLICATE, GGML_NUMA_SHARD_EXPERTS=0 turns it off):
    // buffer type for MUL_MAT_ID weights, node k holds rows R_k of every expert; NULL unless sharding is on
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_shard_buffer_type(void);
    GGML_BACKEND_API int                        ggml_backend_cpu_numa_shard_n_nodes(void);
    // node `node`'s part of a sharded tensor (rows [*row0, *row1) of every expert, node-major) and its size in bytes;
    // NULL if the tensor is not sharded (tests/diagnostics)
    GGML_BACKEND_API void *                     ggml_backend_cpu_numa_shard_part(const struct ggml_tensor * tensor, int node,
                                                                                 size_t * size, int64_t * row0, int64_t * row1);
    // the MUL_MAT_ID row split thread ith of nth uses for weight `tensor` (rows in units of `unit`): *n_seg segments,
    // segment s = rows [row0[s], row1[s]) read from node node[s]'s part (-1: not sharded); arrays of >= 8 entries (tests)
    GGML_BACKEND_API void                       ggml_backend_cpu_numa_shard_work(const struct ggml_tensor * tensor, int ith, int nth,
                                                                                 int unit, int * n_seg, int * node,
                                                                                 int64_t * row0, int64_t * row1);
    // task 040: replicas in a repacked layout (CPU_NUMA_REPL_PACKED, offered before the repack buffer types so a weight
    // gets both its SNB kernel and a copy per node; GGML_NUMA_REPACK=0 = placement in the standard layout only)
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_repl_packed_buffer_type(void);
    // layout of a tensor in a NUMA buffer (replicas or shards): the repack traits' layout name (e.g. "q8_0_r4_snb"),
    // "standard" for the GGUF layout, NULL if the tensor is not in a NUMA buffer (tests/diagnostics)
    GGML_BACKEND_API const char *               ggml_backend_cpu_numa_tensor_layout(const struct ggml_tensor * tensor);
    // task 055: KV caches replicated per node (on by default with REPLICATE, GGML_NUMA_REPL_KV=0 turns it off):
    // buffer type for llama's KV caches / recurrent-free memory; NULL unless on. Graph writes (SET_ROWS) go to
    // every replica, other writing ops are mirrored; reads use the thread's node replica.
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_kv_buffer_type(void);
    // task 055/076: single-copy GET_ROWS tables (the DSV4.1 Engram table, chosen by llama's load planner; with an
    // explicit GGML_NUMA_REPL_MAX_MIB the tables above it) row-sharded by node (GGML_NUMA_ROWS=0 turns it off):
    // standard layout, node k's row range mbind-ed to node k; NULL unless on
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_rows_buffer_type(void);
    // Single-copy Q8_0 and Q6_K heads in the same R4 layout as the ordinary repack buffers.
    GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cpu_numa_rows_packed_buffer_type(void);
    // bytes of node `node`'s part of a row-sharded tensor incl. the last node's tail page (metadata-only tensors too)
    GGML_BACKEND_API size_t                     ggml_backend_cpu_numa_rows_alloc_size(const struct ggml_tensor * tensor, int node);
    // Explicit buffer type for a placement plan that has not allocated its tensors yet.
    GGML_BACKEND_API size_t                     ggml_backend_cpu_numa_rows_alloc_size_for(ggml_backend_buffer_type_t buft,
                                                                                const struct ggml_tensor * tensor, int node);
    // node `node`'s rows [*row0, *row1) of a row-sharded tensor and their address; NULL if not row-sharded (tests)
    GGML_BACKEND_API void *                     ggml_backend_cpu_numa_rows_part(const struct ggml_tensor * tensor, int node,
                                                                                int64_t * row0, int64_t * row1);
    // test hook: row-sharded GET_ROWS and MUL_MAT report each row they read (NULL: off)
    GGML_BACKEND_API void                       ggml_backend_cpu_numa_rows_set_trace(void (*fn)(int ith, int64_t row));

    GGML_BACKEND_API struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value);
    GGML_BACKEND_API struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value);

    GGML_BACKEND_API struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value);
    GGML_BACKEND_API struct ggml_tensor * ggml_set_f32 (struct ggml_tensor * tensor, float value);

    GGML_BACKEND_API int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i);
    GGML_BACKEND_API void    ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value);

    GGML_BACKEND_API int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3);
    GGML_BACKEND_API void    ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value);

    GGML_BACKEND_API float   ggml_get_f32_1d(const struct ggml_tensor * tensor, int i);
    GGML_BACKEND_API void    ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value);

    GGML_BACKEND_API float   ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3);
    GGML_BACKEND_API void    ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value);

    GGML_BACKEND_API struct ggml_threadpool *      ggml_threadpool_new           (struct ggml_threadpool_params  * params);
    GGML_BACKEND_API void                          ggml_threadpool_free          (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API int                           ggml_threadpool_get_n_threads (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API void                          ggml_threadpool_pause         (struct ggml_threadpool * threadpool);
    GGML_BACKEND_API void                          ggml_threadpool_resume        (struct ggml_threadpool * threadpool);

    // ggml_graph_plan() has to be called before ggml_graph_compute()
    // when plan.work_size > 0, caller must allocate memory for plan.work_data
    GGML_BACKEND_API struct ggml_cplan ggml_graph_plan(
                  const struct ggml_cgraph * cgraph,
                                       int   n_threads, /* = GGML_DEFAULT_N_THREADS */
                    struct ggml_threadpool * threadpool /* = NULL */ );
    GGML_BACKEND_API enum ggml_status  ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan);

    // same as ggml_graph_compute() but the work data is allocated as a part of the context
    // note: the drawback of this API is that you must have ensured that the context has enough memory for the work data
    GGML_BACKEND_API enum ggml_status  ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads);

    //
    // system info
    //

    // x86
    GGML_BACKEND_API int ggml_cpu_has_sse3       (void);
    GGML_BACKEND_API int ggml_cpu_has_ssse3      (void);
    GGML_BACKEND_API int ggml_cpu_has_avx        (void);
    GGML_BACKEND_API int ggml_cpu_has_avx_vnni   (void);
    GGML_BACKEND_API int ggml_cpu_has_avx2       (void);
    GGML_BACKEND_API int ggml_cpu_has_bmi2       (void);
    GGML_BACKEND_API int ggml_cpu_has_f16c       (void);
    GGML_BACKEND_API int ggml_cpu_has_fma        (void);
    GGML_BACKEND_API int ggml_cpu_has_avx512     (void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_vbmi(void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_vnni(void);
    GGML_BACKEND_API int ggml_cpu_has_avx512_bf16(void);
    GGML_BACKEND_API int ggml_cpu_has_amx_int8   (void);
    // ARM
    GGML_BACKEND_API int ggml_cpu_has_neon       (void);
    GGML_BACKEND_API int ggml_cpu_has_arm_fma    (void);
    GGML_BACKEND_API int ggml_cpu_has_fp16_va    (void);
    GGML_BACKEND_API int ggml_cpu_has_dotprod    (void);
    GGML_BACKEND_API int ggml_cpu_has_matmul_int8(void);
    GGML_BACKEND_API int ggml_cpu_has_sve        (void);
    GGML_BACKEND_API int ggml_cpu_get_sve_cnt    (void);  // sve vector length in bytes
    GGML_BACKEND_API int ggml_cpu_has_sme        (void);
    GGML_BACKEND_API int ggml_cpu_has_sme2       (void);
    // other
    GGML_BACKEND_API int ggml_cpu_has_riscv_v    (void);
    GGML_BACKEND_API int ggml_cpu_get_rvv_vlen   (void);  // risc-v vector length in bytes
    GGML_BACKEND_API int ggml_cpu_has_vsx        (void);
    GGML_BACKEND_API int ggml_cpu_has_vxe        (void);
    GGML_BACKEND_API int ggml_cpu_has_wasm_simd  (void);
    GGML_BACKEND_API int ggml_cpu_has_llamafile  (void);

    // Internal types and functions exposed for tests and benchmarks

    typedef void (*ggml_vec_dot_t)  (int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT x, size_t bx,
                                       const void * GGML_RESTRICT y, size_t by, int nrc);

    struct ggml_type_traits_cpu {
        ggml_from_float_t        from_float;
        ggml_vec_dot_t           vec_dot;
        enum ggml_type           vec_dot_type;
        int64_t                  nrows; // number of rows to process simultaneously
    };

    GGML_BACKEND_API const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type);

    GGML_BACKEND_API void ggml_cpu_init(void);

    //
    // CPU backend
    //

    GGML_BACKEND_API ggml_backend_t ggml_backend_cpu_init(void);

    GGML_BACKEND_API bool ggml_backend_is_cpu                (ggml_backend_t backend);
    GGML_BACKEND_API void ggml_backend_cpu_set_n_threads     (ggml_backend_t backend_cpu, int n_threads);
    GGML_BACKEND_API void ggml_backend_cpu_set_threadpool    (ggml_backend_t backend_cpu, ggml_threadpool_t threadpool);
    GGML_BACKEND_API void ggml_backend_cpu_set_abort_callback(ggml_backend_t backend_cpu, ggml_abort_callback abort_callback, void * abort_callback_data);

    GGML_BACKEND_API void ggml_backend_cpu_set_use_ref(ggml_backend_t backend_cpu, bool use_ref);

    GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cpu_reg(void);

    GGML_BACKEND_API void ggml_cpu_fp32_to_fp32(const float *,       float *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_i32 (const float *,     int32_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_fp16(const float *, ggml_fp16_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp16_to_fp32(const ggml_fp16_t *, float *, int64_t);
    GGML_BACKEND_API void ggml_cpu_fp32_to_bf16(const float *, ggml_bf16_t *, int64_t);
    GGML_BACKEND_API void ggml_cpu_bf16_to_fp32(const ggml_bf16_t *, float *, int64_t);

#ifdef __cplusplus
}
#endif
