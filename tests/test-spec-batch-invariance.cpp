// Batch invariance of the speculative verification batch (task 031).
//
// Speculative decoding is lossless only if the target computes the logits of a token bit for bit the same whether
// it decodes that token alone (n = 1, plain generation) or inside a verification batch of n = 1 + n_draft tokens.
// This test decodes a fixed token stream once token by token (the reference) and then again in verification
// batches of n = 2..n_max, with the KV cache rolled back after every batch the way partial acceptance does it
// (accept 0..n-1 drafts, seq_rm the rest, continue after the accepted prefix). Every logit row must be
// bitwise identical to the reference.
//
//   test-spec-batch-invariance -m MODEL [-t N] [--n-max 5] [--steps 24] [--prompt 32] [--ctk q8_0] [--ctv q8_0]
//                              [--fa auto|on|off] [--nextn] [--layer-inp L1,L2,..] [--trace]
//                              [--numa replicate] [--one-batch]
//   test-spec-batch-invariance --pin-expert-zero SOURCE DEST  (prepare a copy of the tiny mixed DSV4.1 fixture)
//
// --numa replicate reloads the model after the NUMA-off reference, then checks n=1 as well as n=2..n_max.
// Run in separate processes for each GGML_NUMA_FAKE_NODES value: NUMA registration is process-global.
// --one-batch is the short gate path: one full verification batch at each n, followed by a singleton
// after rejecting all drafts. It reuses a context with cleared memory and reserves only the
// batch size required by the test. The default still exercises repeated partial acceptance.
//
// --nextn / --layer-inp switch on, for the batch side only, the target-feature extraction the MTP (h_nextn rows,
// unmasked, as draft-mtp sets it) and DSpark/DFlash (attention input of the listed layers) drafters need, so the
// target graph of a speculative run is compared against a plain decode.
//
// --trace records every F32 node of the graph whose row count equals the batch size and reports the first
// node (in evaluation order) whose rows differ from the reference: that op is the one that is not batch
// invariant. It assumes the ubatch keeps the batch's token order (it named the Q8_0 MUL_MAT before the fix; beyond
// GGML_CPU_BATCH_INVARIANT_N it can point at a row-permuted node such as the token GET_ROWS instead).
// Exit 0 = all identical, 1 = mismatch, 2 = usage/setup error.

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

// Prepare an independent, synthetic-only fixture with every token routed to
// expert 0. This guarantees that n=5..16 exercises >4 columns of one expert
// in a verification batch, including the fused gate/up path. Keep all other
// quantized bytes and metadata unchanged; never modify the source GGUF.
int pin_expert_zero(const char * source, const char * dest) {
    if (strcmp(source, dest) == 0) {
        fprintf(stderr, "fixture source and destination must differ\n");
        return 2;
    }
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
        gguf_init_from_file(source, {true, nullptr}), gguf_free);
    if (!meta) {
        return 2;
    }
    const int64_t arch = gguf_find_key(meta.get(), "general.architecture");
    const int64_t layers = gguf_find_key(meta.get(), "deepseek41.block_count");
    const int64_t experts = gguf_find_key(meta.get(), "deepseek41.expert_count");
    const int64_t used = gguf_find_key(meta.get(), "deepseek41.expert_used_count");
    if (arch < 0 || strcmp(gguf_get_val_str(meta.get(), arch), "deepseek41") != 0 ||
        layers < 0 || experts < 0 || used < 0 ||
        gguf_get_val_u32(meta.get(), layers) != 4 || gguf_get_val_u32(meta.get(), experts) != 8 ||
        gguf_get_val_u32(meta.get(), used) != 1) {
        fprintf(stderr, "expected the four-layer top-1 tiny DSV4.1 fixture\n");
        return 2;
    }
    struct patch {
        size_t offset;
        std::vector<float> values;
    };
    std::vector<patch> patches;
    for (int i = 0; i < 4; ++i) {
        const std::string prefix = "blk." + std::to_string(i);
        const int64_t gate = gguf_find_tensor(meta.get(), (prefix + ".ffn_gate_inp.weight").c_str());
        const int64_t bias = gguf_find_tensor(meta.get(), (prefix + ".exp_probs_b.bias").c_str());
        if (gate < 0 || bias < 0 ||
            gguf_get_tensor_type(meta.get(), gate) != GGML_TYPE_F32 ||
            gguf_get_tensor_type(meta.get(), bias) != GGML_TYPE_F32 ||
            gguf_get_tensor_ne(meta.get(), gate)[0] != 256 ||
            gguf_get_tensor_ne(meta.get(), gate)[1] != 8 ||
            gguf_get_tensor_size(meta.get(), gate) != 256 * 8 * sizeof(float) ||
            gguf_get_tensor_size(meta.get(), bias) != 8 * sizeof(float)) {
            fprintf(stderr, "unexpected synthetic router shape/type at layer %d\n", i);
            return 2;
        }
        // Equal unbiased router scores, strict unique top-1 after adding the bias.
        const size_t base = gguf_get_data_offset(meta.get());
        patches.push_back({base + gguf_get_tensor_offset(meta.get(), gate), std::vector<float>(256 * 8, 0.0f)});
        patches.push_back({base + gguf_get_tensor_offset(meta.get(), bias), std::vector<float>(8, 0.0f)});
        patches.back().values[0] = 1.0f;
    }
    std::error_code ec;
    if (!std::filesystem::copy_file(source, dest, std::filesystem::copy_options::overwrite_existing, ec)) {
        fprintf(stderr, "failed to copy fixture: %s\n", ec.message().c_str());
        return 2;
    }
    std::fstream out(dest, std::ios::binary | std::ios::in | std::ios::out);
    for (const auto & p : patches) {
        out.seekp((std::streamoff) p.offset);
        out.write(reinterpret_cast<const char *>(p.values.data()), (std::streamsize) (p.values.size() * sizeof(float)));
    }
    out.close();
    if (!out) {
        fprintf(stderr, "failed to write pinned-router fixture\n");
        return 2;
    }
    printf("Pinned all four top-1 routers to expert 0: %s\n", dest);
    return 0;
}

struct trace_rec {
    std::string name; // match key: names, with graph-position names (node_N / leaf_N) replaced by '?'
    std::string desc; // op(src0 type, src1 type) for the report
    int64_t     ne0;
    std::vector<float> data; // ne0 x n_tokens
};

struct tracer {
    bool enabled = false;
    int64_t n_tokens = 0;              // tokens of the current ubatch
    std::vector<trace_rec> recs;       // nodes of the current decode call, in evaluation order
};

// unnamed tensors are called node_<graph index> / leaf_<graph index>, which differs between graphs of different n
std::string stable_name(const ggml_tensor * t) {
    if (t == nullptr) {
        return "-";
    }
    const std::string n = t->name;
    return (n.rfind("node_", 0) == 0 || n.rfind("leaf_", 0) == 0) ? "?" : n;
}

bool trace_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * tr = (tracer *) ud;
    if (!tr->enabled) {
        return false;
    }
    const bool want = t->type == GGML_TYPE_F32 && t->ne[1] == tr->n_tokens && t->ne[2] == 1 && t->ne[3] == 1 &&
                      ggml_is_contiguous(t) && t->ne[0] > 1;
    if (ask) {
        return want;
    }
    if (want) {
        trace_rec r;
        r.name = stable_name(t) + "|" + ggml_op_desc(t) + "|" + stable_name(t->src[0]) + "|" + stable_name(t->src[1]);
        r.ne0  = t->ne[0];
        r.desc = std::string(t->name) + " = " + ggml_op_desc(t);
        for (int k = 0; k < 2 && t->src[k]; ++k) {
            r.desc += std::string(k == 0 ? "(" : ", ") + t->src[k]->name + ":" + ggml_type_name(t->src[k]->type) +
                      "[" + std::to_string(t->src[k]->ne[0]) + "x" + std::to_string(t->src[k]->ne[1]) + "]";
        }
        if (t->src[0]) {
            r.desc += ")";
        }
        r.data.resize((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, r.data.data(), 0, ggml_nbytes(t));
        tr->recs.push_back(std::move(r));
    }
    return true;
}

struct opts {
    std::string model;
    int threads = 2;
    int n_max   = 5;
    int steps   = 24;
    int n_prompt = 32;
    ggml_type ctk = GGML_TYPE_Q8_0;
    ggml_type ctv = GGML_TYPE_Q8_0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool trace = false;
    bool nextn = false;
    bool numa = false;
    bool one_batch = false;
    std::vector<uint32_t> layer_inp;
};

ggml_type parse_type(const char * s) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const char * n = ggml_type_name((ggml_type) i);
        if (n && strcmp(n, s) == 0) {
            return (ggml_type) i;
        }
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(2);
}

struct run_state {
    llama_context * ctx = nullptr;
    tracer tr;
};

llama_context * make_ctx(llama_model * model, const opts & o, tracer * tr) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 512;
    // Recurrent/DSV4 split_equal() requires n_ubatch > n_rs_seq + 1.
    cp.n_batch         = o.one_batch ? std::max({32, o.n_max + 2, o.n_prompt - 1}) : 512;
    cp.n_ubatch        = cp.n_batch;
    cp.n_seq_max       = 1;
    cp.n_threads       = o.threads;
    cp.n_threads_batch = o.threads;
    cp.type_k          = o.ctk;
    cp.type_v          = o.ctv;
    cp.flash_attn_type = o.fa;
    cp.n_rs_seq        = o.n_max;
    if (o.trace) {
        cp.cb_eval           = trace_cb;
        cp.cb_eval_user_data = tr;
    }
    return llama_init_from_model(model, cp);
}

// decode toks[i0, i0 + n) at positions pos0.., all outputs; returns the n logit rows
bool decode(llama_context * ctx, tracer * tr, const std::vector<llama_token> & toks, int i0, int n, llama_pos pos0,
            bool outputs, std::vector<std::vector<float>> * logits, int n_vocab) {
    common_batch b(ctx);
    for (int j = 0; j < n; ++j) {
        b.add(toks[i0 + j], pos0 + j, 0, outputs);
    }
    if (tr) {
        tr->n_tokens = n;
        tr->recs.clear();
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
        return false;
    }
    if (logits) {
        logits->clear();
        for (int j = 0; j < n; ++j) {
            const float * l = llama_get_logits_ith(ctx, j);
            if (!l) {
                return false;
            }
            logits->emplace_back(l, l + n_vocab);
        }
    }
    return true;
}

int argmax(const std::vector<float> & v) {
    return (int) (std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "--pin-expert-zero") == 0) {
        return pin_expert_zero(argv[2], argv[3]);
    }
    opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "-m") {
            o.model = next();
        } else if (a == "-t") {
            o.threads = atoi(next());
        } else if (a == "--n-max") {
            o.n_max = atoi(next());
        } else if (a == "--steps") {
            o.steps = atoi(next());
        } else if (a == "--prompt") {
            o.n_prompt = atoi(next());
        } else if (a == "--ctk") {
            o.ctk = parse_type(next());
        } else if (a == "--ctv") {
            o.ctv = parse_type(next());
        } else if (a == "--fa") {
            const std::string v = next();
            o.fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                            : LLAMA_FLASH_ATTN_TYPE_AUTO;
        } else if (a == "--nextn") {
            o.nextn = true;
        } else if (a == "--layer-inp") {
            std::string v = next();
            for (size_t p0 = 0; p0 < v.size();) {
                size_t p1 = v.find(',', p0);
                if (p1 == std::string::npos) {
                    p1 = v.size();
                }
                o.layer_inp.push_back((uint32_t) atoi(v.substr(p0, p1 - p0).c_str()));
                p0 = p1 + 1;
            }
        } else if (a == "--trace") {
            o.trace = true;
        } else if (a == "--numa") {
            if (std::string(next()) != "replicate") {
                fprintf(stderr, "only --numa replicate is supported\n");
                return 2;
            }
            o.numa = true;
        } else if (a == "--one-batch") {
            o.one_batch = true;
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty() || o.n_max < 2 || o.steps < 1 || (o.one_batch && o.steps < o.n_max) || o.n_prompt < 2 ||
        o.n_prompt + o.steps > 512 || o.threads < 1) {
        fprintf(stderr, "usage: %s -m MODEL [-t N] [--n-max 5] [--steps 24] [--prompt 32] [--ctk T] [--ctv T] "
                        "[--fa auto|on|off] [--nextn] [--layer-inp L1,L2,..] [--trace] "
                        "[--numa replicate] [--one-batch]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN || strstr(text, "numa-trace:") != nullptr ||
            strstr(text, "NUMA weight replication on:") != nullptr) {
            fputs(text, stderr);
        }
    }, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.use_extra_bufts = true;
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", o.model.c_str());
        return 2;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // token stream: a fixed pseudo-random prompt, then the greedy continuation of the reference run
    std::vector<llama_token> toks;
    uint32_t lcg = 12345;
    for (int i = 0; i < o.n_prompt; ++i) {
        lcg = lcg * 1664525u + 1013904223u;
        toks.push_back((llama_token) (256 + (lcg >> 8) % (uint32_t) (n_vocab - 512)));
    }

    // reference: prompt in one batch, then one token per decode
    tracer tr_ref;
    tr_ref.enabled = false;
    llama_context * ctx = make_ctx(model, o, &tr_ref);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 2;
    }
    std::vector<std::vector<float>> ref;                  // logits of toks[n_prompt + s] predicted at step s
    std::vector<std::vector<trace_rec>> ref_trace;        // per step: the traced nodes (1 row each)
    if (!decode(ctx, nullptr, toks, 0, o.n_prompt - 1, 0, false, nullptr, n_vocab)) {
        fprintf(stderr, "prompt decode failed\n");
        return 2;
    }
    for (int s = 0; s < o.steps; ++s) {
        const int i = o.n_prompt - 1 + s;
        std::vector<std::vector<float>> l;
        tr_ref.enabled = o.trace;
        if (!decode(ctx, &tr_ref, toks, i, 1, i, true, &l, n_vocab)) {
            fprintf(stderr, "reference decode failed at step %d\n", s);
            return 2;
        }
        tr_ref.enabled = false;
        ref.push_back(l[0]);
        if (!std::all_of(l[0].begin(), l[0].end(), [](float x) { return std::isfinite(x); })) {
            fprintf(stderr, "non-finite reference logits at step %d\n", s);
            return 2;
        }
        if (o.trace) {
            ref_trace.push_back(tr_ref.recs);
        }
        toks.push_back((llama_token) argmax(l[0]));
    }
    llama_free(ctx);
    ctx = nullptr;

    if (o.numa) {
        // Nothing holds a weight or a threadpool from the first load when we enable placement.
        llama_model_free(model);
        llama_numa_init(GGML_NUMA_STRATEGY_REPLICATE);
        const int replicas = ggml_backend_cpu_numa_repl_n_replicas();
        const char * fake = getenv("GGML_NUMA_FAKE_NODES");
        if (replicas < 2 || (fake && replicas != atoi(fake))) {
            fprintf(stderr, "unexpected NUMA replica count: %d\n", replicas);
            return 2;
        }
        printf("NUMA replicate: %d nodes, comparing against NUMA-off singleton logits\n", replicas);
        model = llama_model_load_from_file(o.model.c_str(), mp);
        if (!model) {
            fprintf(stderr, "failed to reload NUMA model\n");
            return 2;
        }
    }

    printf("model %s, n_vocab %d, threads %d, ctk %s, ctv %s, fa %s, steps %d, batch side: nextn %d, layer_inp %zu\n",
           o.model.c_str(), n_vocab, o.threads, ggml_type_name(o.ctk), ggml_type_name(o.ctv),
           llama_flash_attn_type_name(o.fa), o.steps, (int) o.nextn, o.layer_inp.size());

    int n_fail = 0;
    tracer tr; // stable address for the optional callback on the reused context
    for (int n = o.numa ? 1 : 2; n <= o.n_max; ++n) {
        tr = {};
        // When NUMA is enabled we first check placement in isolation (n=1
        // vs NUMA-off). Save those rows as the reference for the remaining
        // comparisons so a placement mismatch cannot mask the batch result.
        std::vector<std::vector<float>> numa_ref;
        std::vector<std::vector<trace_rec>> numa_ref_trace;
        if (ctx) {
            llama_memory_clear(llama_get_memory(ctx), true);
        } else {
            ctx = make_ctx(model, o, &tr);
        }
        if (!ctx) {
            fprintf(stderr, "failed to create context\n");
            return 2;
        }
        if (n > 1 && o.nextn) {
            llama_set_embeddings_nextn(ctx, true, /*masked*/ false);
        }
        if (n > 1) {
            for (const uint32_t lid : o.layer_inp) {
                llama_set_embeddings_layer_inp(ctx, lid, true);
            }
        }
        if (!decode(ctx, nullptr, toks, 0, o.n_prompt - 1, 0, false, nullptr, n_vocab)) {
            fprintf(stderr, "prompt decode failed\n");
            return 2;
        }
        int rows = 0, rows_bad = 0, argmax_bad = 0, batches = 0;
        double max_abs = 0.0;
        std::string first_node;
        int s = 0;
        int accept_cycle = 0;
        const bool short_run = o.one_batch && n > 1;
        while (s < (short_run ? 2 : o.steps)) {
            const int nb = short_run && s > 0 ? 1 : std::min(n, o.steps - s);
            const int i  = o.n_prompt - 1 + s;
            std::vector<std::vector<float>> l;
            tr.enabled = o.trace && (n == 1 || first_node.empty());
            if (!decode(ctx, &tr, toks, i, nb, i, true, &l, n_vocab)) {
                fprintf(stderr, "batch decode failed (n=%d, step %d)\n", n, s);
                return 2;
            }
            tr.enabled = false;
            if (n == 1) {
                numa_ref.push_back(l[0]);
                if (o.trace) {
                    numa_ref_trace.push_back(tr.recs);
                }
            }
            ++batches;
            for (int j = 0; j < nb; ++j) {
                ++rows;
                const auto & a = ref[s + j];
                const auto & b = l[j];
                if (memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                    ++rows_bad;
                    for (size_t k = 0; k < a.size(); ++k) {
                        max_abs = std::max(max_abs, (double) std::fabs(a[k] - b[k]));
                    }
                }
                if (argmax(a) != argmax(b)) {
                    ++argmax_bad;
                }
            }
            if (o.trace && first_node.empty() && rows_bad > 0) {
                // first traced node (evaluation order) whose row j differs from the reference step s + j
                std::map<std::string, int> seen_b;
                for (const auto & rb : tr.recs) {
                    const int occ = seen_b[rb.name]++;
                    for (int j = 0; j < nb && first_node.empty(); ++j) {
                        int occ_r = 0;
                        for (const auto & rr : ref_trace[s + j]) {
                            if (rr.name != rb.name) {
                                continue;
                            }
                            if (occ_r++ != occ) {
                                continue;
                            }
                            if (rr.ne0 == rb.ne0 &&
                                memcmp(rr.data.data(), rb.data.data() + (size_t) j * rb.ne0, rb.ne0 * sizeof(float)) != 0) {
                                double d = 0.0;
                                for (int64_t k = 0; k < rb.ne0; ++k) {
                                    d = std::max(d, (double) std::fabs(rr.data[k] - rb.data[(size_t) j * rb.ne0 + k]));
                                }
                                char buf[512];
                                snprintf(buf, sizeof(buf), "%s (occurrence %d, row %d of %d, max |diff| %.3g)",
                                         rb.desc.c_str(), occ, j, nb, d);
                                first_node = buf;
                            }
                            break;
                        }
                    }
                    if (!first_node.empty()) {
                        break;
                    }
                }
                if (first_node.empty()) {
                    first_node = "(no traced node differs; the difference is in an untraced node)";
                }
            }
            // partial acceptance: keep 1..nb tokens of this batch (cycling), roll back the rest
            const int keep = 1 + (accept_cycle++ % nb);
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, i + keep, -1)) {
                fprintf(stderr, "seq_rm failed\n");
                return 2;
            }
            s += keep;
        }
        if (!o.one_batch || n == o.n_max) {
            llama_free(ctx);
            ctx = nullptr;
        }
        const bool ok = rows_bad == 0;
        n_fail += ok ? 0 : 1;
        printf("n=%d: %s  %d batches, %d/%d logit rows differ, %d argmax flips, max |diff| %.3g%s%s\n", n,
               ok ? "IDENTICAL" : "DIFFERENT", batches, rows_bad, rows, argmax_bad, max_abs,
               first_node.empty() ? "" : "\n     first differing node: ", first_node.c_str());
        if (n == 1) {
            ref = std::move(numa_ref);
            ref_trace = std::move(numa_ref_trace);
        }
    }

    llama_model_free(model);
    llama_backend_free();
    printf("%s\n", n_fail == 0 ? "PASS" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
