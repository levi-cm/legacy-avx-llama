// Regression for the production K-shift graph (task 062). Keep the underlying
// hidden row fixed here: the independent scalar oracle encodes it directly at
// the new position. Deleting tokens in a model is a different operation.
#include "../src/llama-kv-cache-shift.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static void compute(ggml_context * ctx, ggml_tensor * result) {
    auto * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS);
}

// Independent direct encoding of one row, including forward YaRN magnitude.
static void encode(float * row, int pos, const llama_rope_params & rp) {
    auto correction_dim = [&](float rotations) {
        constexpr float two_pi = 6.2831853071795864769f;
        return rp.n_rot * std::log(rp.n_ctx_orig / (rotations * two_pi)) / (2.0f * std::log(rp.freq_base));
    };
    const float low = std::max(0.0f, std::floor(correction_dim(rp.beta_fast)));
    const float high = std::min(float(rp.n_rot - 1), std::ceil(correction_dim(rp.beta_slow)));
    const auto * factors = rp.factors ? static_cast<const float *>(rp.factors->data) : nullptr;
    const float magnitude = rp.attn_factor * (rp.ext_factor != 0.0f
        ? 1.0f + 0.1f * std::log(1.0f / rp.freq_scale) : 1.0f);
    for (int j = 0; j < rp.n_rot/2; ++j) {
        const float angle = static_cast<float>(pos) * std::pow(rp.freq_base, -2.0f*j/rp.n_rot) / (factors ? factors[j] : 1.0f);
        const float ramp = 1.0f - std::clamp((j - low) / std::max(0.001f, high - low), 0.0f, 1.0f);
        const float mix = ramp * rp.ext_factor;
        const float theta = angle * rp.freq_scale * (1.0f - mix) + angle * mix;
        const int a = rp.n_offs + (rp.type == LLAMA_ROPE_TYPE_NORM ? 2*j : j);
        const int b = a + (rp.type == LLAMA_ROPE_TYPE_NORM ? 1 : rp.n_rot/2);
        const float x = row[a], y = row[b];
        row[a] = magnitude * (x*std::cos(theta) - y*std::sin(theta));
        row[b] = magnitude * (x*std::sin(theta) + y*std::cos(theta));
    }
}

static bool check(ggml_type type, int mode, int offs, bool hadamard, float ext_factor, int heads = 1) {
    constexpr int width = 64, cells = 4, streams = 2;
    const int row_width = width * heads;
    auto * ctx = ggml_init({ 4*1024*1024, nullptr, false });
    GGML_ASSERT(ctx);
    llama_rope_params rp;
    rp.type = mode;
    rp.n_rot = 32;
    rp.n_offs = offs;
    rp.n_ctx_orig = 128;
    rp.freq_base = 10000.0f;
    rp.freq_scale = 0.25f;
    rp.ext_factor = ext_factor;
    rp.attn_factor = 1.3f; // deliberately not unit magnitude
    rp.beta_fast = 32.0f;
    rp.beta_slow = 1.0f;
    // The MLA path may have model frequency factors; the GLM indexer has none.
    if (offs != 0) {
        rp.factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rp.n_rot/2);
        for (int j = 0; j < rp.n_rot/2; ++j) {
            static_cast<float *>(rp.factors->data)[j] = 0.9f + 0.02f*j;
        }
    }
    auto * shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cells*streams);
    auto * shifts = static_cast<int32_t *>(shift->data);
    const int deltas[] = { -17, 0, 11, -3, 0, -19, 5, 0 };
    std::memcpy(shifts, deltas, sizeof(deltas));

    auto * old_rows = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, row_width, cells, streams);
    auto * new_rows = ggml_dup_tensor(ctx, old_rows);
    float * old_data = static_cast<float *>(old_rows->data);
    float * new_data = static_cast<float *>(new_rows->data);
    for (int i = 0; i < cells*streams; ++i) {
        for (int h = 0; h < heads; ++h) {
            const int offset = (i*heads + h)*width;
            for (int j = 0; j < width; ++j) {
                old_data[offset+j] = new_data[offset+j] = std::sin(0.17f*(offset+j)) * 0.7f;
            }
            encode(old_data + offset, 37+i, rp);
            encode(new_data + offset, 37+i+shifts[i], rp);
        }
    }
    ggml_tensor * rot = nullptr;
    if (hadamard) {
        rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, width);
        auto * matrix = static_cast<float *>(rot->data);
        matrix[0] = 1.0f / std::sqrt(static_cast<float>(width));
        for (int n = 1; n < width; n *= 2) {
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const float v = matrix[i*width+j];
                    matrix[(i+n)*width+j] = v;
                    matrix[i*width+j+n] = v;
                    matrix[(i+n)*width+j+n] = -v;
                }
            }
        }
        // Manufacture both cache inputs with scalar matrix multiplication,
        // independent of the production helper's Hadamard implementation.
        for (auto * data : { old_data, new_data }) {
            for (int row = 0; row < cells*streams*heads; ++row) {
                float transformed[width];
                for (int i = 0; i < width; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < width; ++j) {
                        sum += double(matrix[i*width+j]) * data[row*width+j];
                    }
                    transformed[i] = static_cast<float>(sum);
                }
                std::memcpy(data + row*width, transformed, sizeof(transformed));
            }
        }
    }
    auto * k = ggml_new_tensor_3d(ctx, type, row_width, cells, streams);
    auto * expected = ggml_dup_tensor(ctx, k);
    compute(ctx, ggml_cpy(ctx, old_rows, k));
    compute(ctx, ggml_cpy(ctx, new_rows, expected));
    compute(ctx, llama_build_rope_shift(ctx, k, shift, rot, heads, width, rp));

    auto * actual_f32 = ggml_cast(ctx, k, GGML_TYPE_F32);
    auto * expected_f32 = ggml_cast(ctx, expected, GGML_TYPE_F32);
    compute(ctx, actual_f32);
    compute(ctx, expected_f32);
    const auto * actual = static_cast<const float *>(actual_f32->data);
    const auto * reference = static_cast<const float *>(expected_f32->data);
    float err = 0.0f;
    for (int64_t i = 0; i < ggml_nelements(k); ++i) {
        GGML_ASSERT(std::isfinite(actual[i]));
        err = std::max(err, std::abs(actual[i] - reference[i]));
    }
    const float tol = type == GGML_TYPE_F32 ? 3e-5f : type == GGML_TYPE_F16 ? 0.003f : 0.04f;
    // On an unrotated float row the non-RoPE slice is not touched at all.
    bool unchanged = true;
    if (!hadamard && !ggml_is_quantized(type)) {
        for (int64_t i = 0; i < ggml_nelements(k); ++i) {
            const int dim = int(i % width);
            if (dim < rp.n_offs || dim >= rp.n_offs + rp.n_rot) {
                unchanged &= actual[i] == reference[i];
            }
        }
    }
    const bool ok = err <= tol && unchanged;
    std::printf("%s mode=%d offs=%d heads=%d hadamard=%d yarn=%.0f max_abs=%g (tol=%g) %s\n",
                ggml_type_name(type), mode, offs, heads, int(hadamard), double(ext_factor), double(err), double(tol), ok ? "PASS" : "FAIL");
    ggml_free(ctx);
    return ok;
}

int main() {
    bool ok = true;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        for (float ext : { 0.0f, 1.0f }) {
            // MLA stores k_pe at the end; indexer stores it at the beginning
            // and applies a Hadamard transform before writing the cache.
            ok &= check(type, LLAMA_ROPE_TYPE_NORM, 32, false, ext);
            ok &= check(type, LLAMA_ROPE_TYPE_NEOX, 32, false, ext, 2);
            ok &= check(type, LLAMA_ROPE_TYPE_NORM, 32, true, ext);
            ok &= check(type, LLAMA_ROPE_TYPE_NORM, 0, true, ext);
        }
    }
    return ok ? 0 : 1;
}
