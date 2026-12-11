// Model-backed cache regression. Default: prefill every position up to 16K.
// For a shorter ISA-oracle run, FIRST may start an empty cache at a high position.
// On DSV4.1 retain > n_swa + 256 real prefix tokens to force physical SWA reuse.
//   GGML_NUMA_FAKE_NODES=2 test-kv-long-context TINY.gguf [PREFIX_END [FIRST]]
// PREFIX_END is exclusive. End at 2^k - 1 to checkpoint in a ratio-2 group.
#include "common.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int tail = 4;
constexpr int batch_size = 128;
using logits = std::vector<std::vector<float>>;
using snapshot = std::vector<uint8_t>;

void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

auto load(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    // Keep weight layout fixed when enabling NUMA for the KV comparison.
    params.use_extra_bufts = false;
    return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_load_from_file(path, params), llama_model_free);
}

auto context(llama_model * model, ggml_type type, int end, int ubatch) {
    auto params = llama_context_default_params();
    params.n_ctx           = 2 * ((end + tail + 255) / 256 * 256);
    params.n_seq_max       = 2;
    params.kv_unified      = false;
    params.n_batch         = batch_size;
    params.n_ubatch        = ubatch;
    params.n_threads       = 2;
    params.n_threads_batch = 2;
    params.type_k          = type;
    params.type_v          = type;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx = std::unique_ptr<llama_context, decltype(&llama_free)>(
            llama_init_from_model(model, params), llama_free);
    require(ctx && llama_n_ctx_seq(ctx.get()) >= unsigned(end + tail), "context allocation");
    return ctx;
}

logits decode(llama_context * ctx, int seq, int first, int n, int salt, bool all_outputs) {
    common_batch b(ctx);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int i = 0; i < n; ++i) {
        const uint32_t hash = (uint32_t(first + i) + salt) * 2654435761u;
        b.add((hash >> 8) % vocab, first + i, seq, all_outputs || i + 1 == n);
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0,
            "decode sequence " + std::to_string(seq) + " at " + std::to_string(first));
    logits rows;
    if (all_outputs) {
        for (int i = 0; i < n; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            require(row && std::all_of(row, row + vocab, [](float x) { return std::isfinite(x); }),
                    "missing or non-finite logits at " + std::to_string(first + i));
            rows.emplace_back(row, row + vocab);
        }
    }
    return rows;
}

void prefill(llama_context * ctx, int first, int end) {
    for (int pos = first; pos < end; pos += batch_size) {
        decode(ctx, 0, pos, std::min(batch_size, end - pos), 0, false);
    }
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == end - 1, "prefix end");
}

snapshot save(llama_context * ctx) {
    snapshot data(llama_state_seq_get_size(ctx, 0));
    require(!data.empty() && llama_state_seq_get_data(ctx, data.data(), data.size(), 0) == data.size(),
            "save sequence");
    return data;
}

void restore(llama_context * ctx, const snapshot & data, int end) {
    require(llama_state_seq_set_data(ctx, data.data(), data.size(), 0) == data.size(), "restore sequence");
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == end - 1, "restored prefix end");
}

void exact(const logits & want, const logits & got, const char * label, int end) {
    for (int i = 0; i < tail; ++i) {
        require(std::memcmp(want.at(i).data(), got.at(i).data(), want.at(i).size() * sizeof(float)) == 0,
                std::string(label) + " differs at position " + std::to_string(end + i));
    }
    printf("PASS %s (%d full logit rows)\n", label, tail);
}

// KL(P_f32 || P_q8), averaged over the same teacher-forced continuation.
double mean_kld(const logits & truth, const logits & rows) {
    double sum = 0;
    for (size_t i = 0; i < truth.size(); ++i) {
        const auto & p = truth[i];
        const auto & q = rows.at(i);
        const double mp = *std::max_element(p.begin(), p.end());
        const double mq = *std::max_element(q.begin(), q.end());
        double zp = 0, zq = 0, diff = 0;
        for (size_t j = 0; j < p.size(); ++j) {
            const double w = std::exp(p[j] - mp);
            zp   += w;
            zq   += std::exp(q[j] - mq);
            diff += w * ((p[j] - mp) - (q[j] - mq));
        }
        sum += diff / zp + std::log(zq / zp);
    }
    return sum / truth.size();
}

void run(const char * path, int first, int end) {
    auto model = load(path);
    require(bool(model), "load tiny model");
    printf("prefix [%d,%d), tail [%d,%d), n_swa=%d\n", first, end, end, end + tail,
            llama_model_n_swa(model.get()));
    auto ctx = context(model.get(), GGML_TYPE_F32, end, batch_size);
    prefill(ctx.get(), first, end);
    const auto truth = decode(ctx.get(), 0, end, tail, 0, true);
    ctx.reset();

    ctx = context(model.get(), GGML_TYPE_Q8_0, end, batch_size);
    prefill(ctx.get(), first, end);
    const auto state = save(ctx.get());
    const auto reference = decode(ctx.get(), 0, end, tail, 0, true);
    ctx.reset();

    ctx = context(model.get(), GGML_TYPE_Q8_0, end, batch_size);
    restore(ctx.get(), state, end);
    const auto replay = decode(ctx.get(), 0, end, tail, 0, true);
    exact(reference, replay, "checkpoint vs uninterrupted", end);

    restore(ctx.get(), state, end);
    auto mem = llama_get_memory(ctx.get());
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    // Writing a different continuation in the source forces the queued copy
    // and exercises independence even for the half-written compressor group.
    const auto changed = decode(ctx.get(), 0, end, tail, 17, true);
    require(changed != reference, "divergent tokens produced identical logits");
    require(llama_memory_seq_rm(mem, 0, -1, -1) && llama_memory_seq_pos_max(mem, 0) == -1,
            "remove source sequence");
    require(llama_memory_seq_pos_max(mem, 1) == end - 1, "copy lost its prefix after source removal");
    exact(reference, decode(ctx.get(), 1, end, tail, 0, true), "isolated seq_cp / seq_rm", end);
    ctx.reset();

    // One llama_process call, split inside the memory module. Both sides
    // restore the very same prefix, so only the four suffix rows change shape.
    ctx = context(model.get(), GGML_TYPE_Q8_0, end, 2);
    restore(ctx.get(), state, end);
    const auto split = decode(ctx.get(), 0, end, tail, 0, true);
    const double base_kl = mean_kld(truth, reference);
    const double split_kl = mean_kld(truth, split);
    const double limit = 1.25 * base_kl + 1e-4; // scripts/kld-truth.sh
    printf("split 2+2 vs 4: exact=%s, KLD to f32: base %.8g, split %.8g, limit %.8g\n",
            reference == split ? "yes" : "no", base_kl, split_kl, limit);
    require(split_kl <= limit, "split ubatch exceeds f32-KV reference tolerance");
    ctx.reset();
    model.reset();

    llama_numa_init(GGML_NUMA_STRATEGY_REPLICATE);
    require(ggml_backend_cpu_numa_repl_n_replicas() == 2 && ggml_backend_cpu_numa_kv_buffer_type(),
            "set GGML_NUMA_FAKE_NODES=2 and enable replicated KV");
    model = load(path);
    require(bool(model), "reload model with NUMA");
    ctx = context(model.get(), GGML_TYPE_Q8_0, end, batch_size);
    restore(ctx.get(), state, end);
    exact(replay, decode(ctx.get(), 0, end, tail, 0, true), "two KV replicas vs plain cache", end);
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "usage: GGML_NUMA_FAKE_NODES=2 %s TINY.gguf [PREFIX_END [FIRST]]\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    int rc = 0;
    try {
        const int end = argc > 2 ? std::stoi(argv[2]) : 16383;
        const int first = argc > 3 ? std::stoi(argv[3]) : 0;
        require(first >= 0 && first < end && end <= 65536, "expected 0 <= FIRST < PREFIX_END <= 65536");
        run(argv[1], first, end);
    } catch (const std::exception & e) {
        fprintf(stderr, "FAIL %s\n", e.what());
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
