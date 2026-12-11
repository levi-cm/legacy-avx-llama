#include "arg.h"
#include "common.h"
#include "debug.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdlib>
#include <string>
#include <vector>

static bool run_mtp(llama_context * ctx, const common_params & params, const llama_tokens & tokens) {
    const auto * model = llama_get_model(ctx);
    if (llama_model_n_layer_nextn(model) != 1 || tokens.size() < 6) {
        LOG_ERR("LLAMA_DEBUG_MTP requires one MTP layer and at least six prompt tokens\n");
        return false;
    }

    auto cparams = common_context_params_to_llama(params);
    cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams.ctx_other = ctx;
    llama_context_ptr draft(llama_init_from_model(const_cast<llama_model *>(model), cparams));
    if (!draft) {
        return false;
    }
    // The usual MTP caller reads the last requested output row with index -1.
    llama_set_embeddings_nextn(draft.get(), true, true);

    const float * target_h = llama_get_embeddings_nextn(ctx);
    const size_t width = llama_model_n_embd_out(model);
    const std::vector<float> zero(width, 0.0f);
    if (!target_h) {
        return false;
    }

    common_batch batch(draft.get());
    const auto decode = [&](size_t begin, size_t end, int step) {
        const float * previous = step > 0 ? llama_get_embeddings_nextn_ith(draft.get(), -1) : nullptr;
        if (step > 0 && !previous) {
            return false;
        }
        batch.clear();
        for (size_t pos = begin; pos < end; ++pos) {
            const auto idx = batch.add(tokens[pos], static_cast<llama_pos>(pos), 0, true);
            const float * h = previous ? previous : pos == 0 ? zero.data() : target_h + (pos - 1) * width;
            batch.set_embd_state(idx, { h, 1, width });
        }
        llama_set_mtp_draft_step(draft.get(), step);
        return llama_process(draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };

    // Short and saturated selections, plus a fresh selection over the cached continuation keys.
    const size_t n = tokens.size();
    return decode(0, 1, 0) && decode(1, 2, 1) && decode(2, n - 3, -1) &&
           decode(n - 3, n - 2, 0) && decode(n - 2, n - 1, 1) && decode(n - 1, n, 0);
}

static bool run(llama_context * ctx, const common_params & params) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, add_bos, true);

    if (tokens.empty()) {
        LOG_ERR("%s : there are not input tokens to process - (try to provide a prompt with '-p')\n", __func__);
        return false;
    }

    LOG_INF("number of input tokens = %zu\n", tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        LOG_INF("  %d\n", tokens[i]);
    }

    if (params.load_mtp) {
        llama_set_embeddings_nextn(ctx, true, false);
    }
    common_batch batch = common_batch_get_one(ctx, tokens);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s : failed to eval\n", __func__);
        return false;
    }

    return !params.load_mtp || run_mtp(ctx, params, tokens);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_debug_cb_user_data cb_data;

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    params.cb_eval = common_debug_cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;
    params.load_mtp = std::getenv("LLAMA_DEBUG_MTP") != nullptr;

    // init
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s : failed to init\n", __func__);
        return 1;
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
        LOG_INF("\n");
    }

    bool OK = run(ctx, params);
    if (!OK) {
        return 1;
    }

    LOG("\n");
    llama_perf_context_print(ctx);

    llama_backend_free();

    return 0;
}
