// Task 072: exact DeepSeek-V4.1 Engram gather and full logits for external PLE
// shards (typed MXFP8, mislabeled F8_E4M3, independently decoded F32).
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "llama-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr const char * table = "per_layer_token_embd.weight";

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct trace {
    ggml_type expected;
    std::vector<float> rows;
    int gathers = 0;
    bool numa = false;
};

bool eval_cb(ggml_tensor * t, bool ask, void * opaque) {
    auto & tr = *static_cast<trace *>(opaque);
    const bool gather = t->op == GGML_OP_GET_ROWS && t->src[0] && std::strcmp(t->src[0]->name, table) == 0;
    if (ask) {
        return gather;
    }
    if (gather) {
        auto * src = t->src[0];
        require(src->type == tr.expected, "Engram gather source type mismatch");
        require(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "unexpected gather output");
        auto buft = ggml_backend_buffer_get_type(src->buffer);
        require(buft != ggml_backend_cpu_numa_repl_buffer_type() &&
                buft != ggml_backend_cpu_numa_repl_packed_buffer_type(), "Engram table was replicated");
        std::string parts;
        if (tr.numa) {
            // task 076: under --numa replicate the table is row-split by node (CPU_NUMA_ROWS), not interleaved x1;
            // the node ranges are contiguous and cover every row exactly once
            require(buft == ggml_backend_cpu_numa_rows_buffer_type() && buft != nullptr,
                    "Engram table is not row-split by node (CPU_NUMA_ROWS)");
            const int n = ggml_backend_cpu_numa_repl_n_replicas();
            int64_t next = 0;
            for (int k = 0; k < n; ++k) {
                int64_t r0 = -1, r1 = -1;
                const void * p = ggml_backend_cpu_numa_rows_part(src, k, &r0, &r1);
                require(p != nullptr && r0 == next && r1 >= r0, "Engram node row ranges not contiguous");
                require(p == (const char *) src->data + r0 * src->nb[1], "Engram node range address mismatch");
                parts += " node" + std::to_string(k) + "=[" + std::to_string(r0) + "," + std::to_string(r1) + ")";
                next = r1;
            }
            require(next == src->ne[1], "Engram node row ranges do not cover the table");
        }
        printf("Engram GET_ROWS: %s, buffer %s, %lld values%s\n",
               ggml_type_name(src->type), ggml_backend_buffer_name(src->buffer), (long long) ggml_nelements(t),
               parts.c_str());
        const size_t old = tr.rows.size();
        tr.rows.resize(old + ggml_nelements(t));
        ggml_backend_tensor_get(t, tr.rows.data() + old, 0, ggml_nbytes(t));
        ++tr.gathers;
    }
    return true;
}

struct result {
    std::vector<float> rows;
    std::vector<float> logits;
};

std::string logs;
void log_cb(ggml_log_level level, const char * text, void *) {
    logs += text;
    if (level >= GGML_LOG_LEVEL_WARN || std::strstr(text, table) ||
        std::strstr(text, "NUMA weight replication on")) {
        fputs(text, stderr);
    }
}

llama_model_ptr load(const std::string & base, const std::string & shard) {
    logs.clear();
    const char * paths[] = {base.c_str(), shard.c_str()};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE; // ordinary weights can replicate, marked table still mmap/lazy
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    return llama_model_ptr(llama_model_load_from_splits(paths, 2, mp));
}

result run(const std::string & base, const std::string & shard, ggml_type type, bool mislabeled, bool numa = false) {
    auto model = load(base, shard);
    require(bool(model), "valid model failed to load");
    if (numa) {
        // task 067 (#53): the NUMA load plan keeps every weight resident, so lazy loading is turned off; task 076:
        // the table is single-copy and row-split by node (CPU_NUMA_ROWS, checked in eval_cb)
        require(logs.find("NUMA plan requires resident weights") != std::string::npos,
                "NUMA load plan did not take over the Engram table");
    } else {
        require(logs.find("enabling prefetch for 'per_layer_token_embd.weight'") != std::string::npos,
                "lazy Engram prefetch was not enabled");
    }
    require((logs.find("reading it as mxfp8") != std::string::npos) == mislabeled,
            "unexpected type repair log");
    trace tr{type, {}, 0, numa};
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &tr;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    require(bool(ctx), "context creation failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    result ret;
    // Prompt followed by token-at-a-time generation with fixed token IDs. Compare
    // every logit (not rounded log-probs or only sampled tokens).
    const llama_token tokens[] = {17, 42, 719, 123, 91, 812};
    int pos = 0;
    for (int n : {4, 1, 1}) {
        common_batch batch(ctx.get());
        for (int j = 0; j < n; ++j) {
            batch.add(tokens[pos], pos, 0, true);
            ++pos;
        }
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
        for (int j = 0; j < n; ++j) {
            const float * l = llama_get_logits_ith(ctx.get(), j);
            require(l != nullptr, "missing logits");
            ret.logits.insert(ret.logits.end(), l, l + vocab);
        }
    }
    require(tr.gathers == 3 && tr.rows.size() == 6 * 2 * 32, "Engram gather coverage missing");
    bool nonzero = false;
    for (float v : tr.rows) {
        require(std::isfinite(v), "non-finite Engram output");
        nonzero |= v != 0;
    }
    require(nonzero, "all-zero Engram output");
    for (float l : ret.logits) {
        require(std::isfinite(l), "non-finite logits");
    }
    ret.rows = std::move(tr.rows);
    return ret;
}

void compare(const result & ref, const result & got, const char * name) {
    require(ref.rows.size() == got.rows.size() &&
            std::memcmp(ref.rows.data(), got.rows.data(), ref.rows.size() * sizeof(float)) == 0,
            "Engram rows differ");
    require(ref.logits.size() == got.logits.size() &&
            std::memcmp(ref.logits.data(), got.logits.data(), ref.logits.size() * sizeof(float)) == 0,
            "logits differ");
    printf("%s: %zu gathered values and %zu logits bit-identical\n", name, got.rows.size(), got.logits.size());
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s BACKBONE SHARD_DIR (GGML_NUMA_FAKE_NODES=2)\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    llama_log_set(log_cb, nullptr);
    try {
        const std::string base = argv[1];
        auto shard = [&](const char * variant) { return std::string(argv[2]) + "/engram-" + variant + ".gguf"; };
        const auto ref = run(base, shard("f32"), GGML_TYPE_F32, false);
        compare(ref, run(base, shard("mxfp8"), GGML_TYPE_MXFP8, false), "NUMA off typed");
        compare(ref, run(base, shard("mislabeled"), GGML_TYPE_MXFP8, true), "NUMA off mislabeled");
        for (const char * bad : {"truncated", "odd-size", "odd-width"}) {
            require(!load(base, shard(bad)), "malformed Engram accepted");
            require(logs.find("error loading model") != std::string::npos, "missing clean loader error");
            printf("%s: rejected\n", bad);
        }

        llama_numa_init(GGML_NUMA_STRATEGY_REPLICATE);
        require(ggml_backend_cpu_numa_repl_n_replicas() == 2, "expected two fake NUMA nodes");
        compare(ref, run(base, shard("f32"), GGML_TYPE_F32, false, true), "NUMA replicate F32");
        compare(ref, run(base, shard("mxfp8"), GGML_TYPE_MXFP8, false, true), "NUMA replicate typed");
        compare(ref, run(base, shard("mislabeled"), GGML_TYPE_MXFP8, true, true), "NUMA replicate mislabeled");
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    puts("PASS");
    return 0;
}
