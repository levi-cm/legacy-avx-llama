// Tests for GGML_TYPE_MXFP8: one E8M0 scale + 32 OCP E4M3 values per 33-byte block.
//
// The type exists for the DeepSeek-V4.1-Flash Engram table, which is only ever read by GET_ROWS
// (task 005). The scalar decoder is compared bit-for-bit against the numpy reference decoder
// scripts/mxfp8_ref.py: run `test-mxfp8 --dump FILE` and then
// `python scripts/mxfp8_ref.py --check FILE`.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const char * RESULT_STR[] = { "OK", "FAIL" };

// OCP MX v1.1 block scales worth covering: the 2^-127 subnormal minimum, 2^-126, 1, 2, a large
// exponent and the two ends of the encoding (0xFE is the largest finite scale, 0xFF is NaN).
static const uint8_t test_scales[] = { 0, 1, 126, 127, 128, 129, 200, 254, 255 };
static const int       n_scales    = sizeof(test_scales)/sizeof(test_scales[0]);

static inline uint32_t f32_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static const ggml_type_traits * traits() {
    return ggml_get_type_traits(GGML_TYPE_MXFP8);
}

static int test_type_traits(bool verbose) {
    const ggml_type_traits * t = traits();
    const bool failed = t->blck_size != 32 || t->type_size != 33 || !t->is_quantized ||
        t->to_float == nullptr || t->from_float_ref == nullptr ||
        ggml_row_size(GGML_TYPE_MXFP8, 32) != 33 ||
        ggml_row_size(GGML_TYPE_MXFP8, 256) != 256/32*33 ||
        ggml_blck_size(GGML_TYPE_MXFP8) != 32 ||
        ggml_type_size(GGML_TYPE_MXFP8) != 33 ||
        !ggml_is_quantized(GGML_TYPE_MXFP8) ||
        std::string(ggml_type_name(GGML_TYPE_MXFP8)) != "mxfp8";
    if (verbose || failed) {
        printf("mxfp8 type traits:                   %s\n", RESULT_STR[failed]);
    }
    return failed;
}

static int test_known_codes(bool verbose) {
    int num_failed = 0;

    std::vector<uint8_t> blk(33, 0);
    std::vector<float>   out(32, 0.0f);

    const auto expect = [&](const char * what, bool ok) {
        if (!ok) {
            printf("  mxfp8 %s: FAIL\n", what);
            num_failed++;
        }
    };

    blk[0] = 127;  // scale 1
    blk[1] = 0x38; // +1
    blk[2] = 0xB8; // -1
    blk[3] = 0x7E; // +448, the largest finite E4M3
    blk[4] = 0xFE; // -448
    blk[5] = 0x80; // -0
    blk[6] = 0x00; // +0
    traits()->to_float(blk.data(), out.data(), 32);
    expect("+1", out[0] == 1.0f);
    expect("-1", out[1] == -1.0f);
    expect("+448", out[2] == 448.0f);
    expect("-448", out[3] == -448.0f);
    expect("-0", out[4] == 0.0f && std::signbit(out[4]));
    expect("+0", out[5] == 0.0f && !std::signbit(out[5]));

    blk[0] = 0;    // 2^-127, the smallest E8M0 scale (a subnormal fp32)
    blk[1] = 0x38;
    traits()->to_float(blk.data(), out.data(), 32);
    expect("scale 2^-127", f32_bits(out[0]) == f32_bits(0x1p-127f));

    blk[0] = 1;    // 2^-126, the smallest normal fp32
    traits()->to_float(blk.data(), out.data(), 32);
    expect("scale 2^-126", f32_bits(out[0]) == f32_bits(0x1p-126f));

    blk[0] = 254;  // the largest finite E8M0 scale: 2^127
    traits()->to_float(blk.data(), out.data(), 32);
    expect("scale 2^127", f32_bits(out[0]) == f32_bits(0x1p127f));

    blk[0] = 0xFF; // NaN block scale
    blk[1] = 0x38;
    traits()->to_float(blk.data(), out.data(), 32);
    expect("NaN scale", std::isnan(out[0]));

    blk[0] = 127;
    blk[1] = 0x7F; // E4M3 NaN code (S.1111.111)
    blk[2] = 0xFF;
    traits()->to_float(blk.data(), out.data(), 32);
    expect("E4M3 NaN code", std::isnan(out[0]) && std::isnan(out[1]));

    if (verbose || num_failed > 0) {
        printf("mxfp8 known codes:                   %s\n", RESULT_STR[num_failed > 0]);
    }
    return num_failed;
}

static int test_row_validation(bool verbose) {
    bool failed = false;

    std::vector<uint8_t> data(2*33, 0);
    data[0]  = 127;
    data[33] = 128;
    failed |= !ggml_validate_row_data(GGML_TYPE_MXFP8, data.data(), data.size());

    data[0] = 0xFF; // NaN block scale
    failed |= ggml_validate_row_data(GGML_TYPE_MXFP8, data.data(), data.size());

    data[0] = 127;
    data[1] = 0x7F; // NaN E4M3 code
    failed |= ggml_validate_row_data(GGML_TYPE_MXFP8, data.data(), data.size());

    data[1] = 0xFF;
    failed |= ggml_validate_row_data(GGML_TYPE_MXFP8, data.data(), data.size());

    if (verbose || failed) {
        printf("mxfp8 row validation:                %s\n", RESULT_STR[failed]);
    }
    return failed;
}

// every E4M3 code under every test scale, dumped with its exact fp32 bits for the reference decoder
static int test_decode_table(bool verbose, const char * dump_path) {
    std::vector<uint8_t> blocks;
    blocks.reserve((size_t) n_scales*256*33);
    for (int s = 0; s < n_scales; ++s) {
        for (int c = 0; c < 256; ++c) {
            std::vector<uint8_t> blk(33, (uint8_t) c);
            blk[0] = test_scales[s];
            blocks.insert(blocks.end(), blk.begin(), blk.end());
        }
    }

    std::vector<float> decoded((size_t) n_scales*256*32, 0.0f);
    traits()->to_float(blocks.data(), decoded.data(), (int64_t) decoded.size());

    int num_failed = 0;

    // the 32 values of a block share one scale, so they must be identical
    for (size_t b = 0; b < (size_t) n_scales*256; ++b) {
        for (int j = 1; j < 32; ++j) {
            if (f32_bits(decoded[b*32 + j]) != f32_bits(decoded[b*32])) {
                printf("mxfp8 block %zu: values inside the block differ\n", b);
                num_failed++;
                break;
            }
        }
    }

    if (dump_path == nullptr) {
        if (verbose) {
            printf("mxfp8 decode dump:                   skipped (no --dump)\n");
        }
        return num_failed;
    }

    FILE * f = fopen(dump_path, "w");
    if (f == nullptr) {
        fprintf(stderr, "cannot open %s\n", dump_path);
        return num_failed + 1;
    }

    fprintf(f, "# ggml %s type %d: 1 x E8M0 + %d x E4M3 per block\n",
            ggml_type_name(GGML_TYPE_MXFP8), (int) GGML_TYPE_MXFP8, 32);
    fprintf(f, "# scale code fp32_bits\n");
    for (int s = 0; s < n_scales; ++s) {
        for (int c = 0; c < 256; ++c) {
            fprintf(f, "%3d %3d %08x\n", test_scales[s], c, f32_bits(decoded[((size_t) s*256 + c)*32]));
        }
    }
    fclose(f);

    if (verbose) {
        printf("mxfp8 decode dump:                   %s\n", dump_path);
    }
    return num_failed;
}

// values that are exactly representable in E4M3 with a power-of-two scale must survive the encoder
static int test_encoder(bool verbose) {
    bool failed = false;

    std::vector<float> in = { 448.0f, -448.0f, 1.0f, 2.0f, -3.0f, 0.5f, 0.0625f, -0.0625f };
    in.resize(32, 0.0f);

    std::vector<uint8_t> q(33, 0);
    traits()->from_float_ref(in.data(), q.data(), 32);

    std::vector<float> back(32, 0.0f);
    traits()->to_float(q.data(), back.data(), 32);

    failed |= q[0] != 127 || !std::equal(in.begin(), in.end(), back.begin());

    // a block that needs a scale of 2
    std::vector<float> in2(32, 0.0f);
    in2[0] = 896.0f;
    in2[1] = -896.0f;
    std::vector<uint8_t> q2(33, 0);
    std::vector<float> back2(32, 0.0f);
    traits()->from_float_ref(in2.data(), q2.data(), 32);
    traits()->to_float(q2.data(), back2.data(), 32);
    failed |= q2[0] != 128 || back2[0] != 896.0f || back2[1] != -896.0f;

    // an all-zero block keeps the smallest scale and zero values
    std::vector<float> in3(32, 0.0f);
    std::vector<uint8_t> q3(33, 0xFF);
    traits()->from_float_ref(in3.data(), q3.data(), 32);
    failed |= q3[0] != 0;

    // the chunk API used by llama-quantize goes through the same encoder
    std::vector<uint8_t> chunk(33, 0);
    const size_t nbytes = ggml_quantize_chunk(GGML_TYPE_MXFP8, in.data(), chunk.data(), 0, 1, 32, nullptr);
    failed |= nbytes != 33 || chunk != q;

    if (verbose || failed) {
        printf("mxfp8 encoder:                       %s\n", RESULT_STR[failed]);
    }
    return failed;
}

// GET_ROWS must dequantize whole rows exactly like the scalar decoder, including 3D index batches
// and repeated / out-of-order indices.
static void make_random_mxfp8(std::vector<uint8_t> & data, int64_t nrows, int64_t ncols, uint32_t seed) {
    std::mt19937 rng(seed);
    const int64_t nblocks = nrows*ncols/32;
    data.resize(nblocks*33);
    for (int64_t i = 0; i < nblocks; ++i) {
        data[i*33] = (uint8_t) (120 + rng() % 16); // finite E8M0 scales only
        for (int j = 1; j <= 32; ++j) {
            uint8_t c = (uint8_t) (rng() & 0xFF);
            if ((c & 0x7F) == 0x7F) {
                c ^= 0x01; // finite E4M3 codes only
            }
            data[i*33 + j] = c;
        }
    }
}

static int get_rows_case(bool verbose, int64_t n_rows, int64_t n_plane, int64_t n_ids) {
    const int64_t n_embd = 256;

    std::vector<uint8_t> table;
    make_random_mxfp8(table, n_rows*n_plane, n_embd, 1234 + (uint32_t) n_plane);

    std::vector<int32_t> ids(n_ids*n_plane);
    for (int64_t i = 0; i < n_ids*n_plane; ++i) {
        ids[i] = (int32_t) ((i*7 + 3) % n_rows);
    }

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, 1);

    ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // GET_ROWS pairs src0->ne[2] with src1->ne[1], so a table with planes takes a 2D index tensor
    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP8, n_embd, n_rows, n_plane);
    ggml_tensor * ins = n_plane == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids)
                                    : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_plane);
    ggml_tensor * out = ggml_get_rows(ctx, w, ins);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(w,   table.data(), 0, table.size());
    ggml_backend_tensor_set(ins, ids.data(),   0, ids.size()*sizeof(int32_t));

    int num_failed = 0;

    const bool op_failed = ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS;
    num_failed += op_failed;
    if (verbose || op_failed) {
        printf("mxfp8 get_rows (%" PRId64 " planes):            %s\n", n_plane, RESULT_STR[op_failed]);
    }

    std::vector<float> got(n_ids*n_plane*n_embd, 0.0f);
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));

    // scalar reference: decode the whole table, then copy the requested rows
    std::vector<float> table_f32(table.size()/33*32, 0.0f);
    traits()->to_float(table.data(), table_f32.data(), (int64_t) table_f32.size());

    bool cmp_failed = false;
    for (int64_t b = 0; b < n_plane; ++b) {
        for (int64_t i = 0; i < n_ids; ++i) {
            const int64_t row = b*n_rows + ids[b*n_ids + i];
            for (int64_t j = 0; j < n_embd; ++j) {
                const float expect = table_f32[row*n_embd + j];
                const float actual = got[(b*n_ids + i)*n_embd + j];
                if (f32_bits(expect) != f32_bits(actual)) {
                    if (!cmp_failed) {
                        printf("mxfp8 get_rows: plane %" PRId64 " id %" PRId64 " row %" PRId64 " col %" PRId64
                               ": got %08x want %08x\n", b, i, row, j, f32_bits(actual), f32_bits(expect));
                    }
                    cmp_failed = true;
                }
            }
        }
    }
    num_failed += cmp_failed;
    if (verbose || cmp_failed) {
        printf("mxfp8 get_rows equals scalar decode: %s\n", RESULT_STR[cmp_failed]);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    return num_failed;
}

static int test_get_rows(bool verbose) {
    int num_failed = 0;

    // the shape the DSV4.1 Engram lookup uses: one 2D table, one index per gathered row
    num_failed += get_rows_case(verbose, 37, 1, 11);
    // batched index sets over a 3D table, with repeated and out-of-order rows
    num_failed += get_rows_case(verbose, 5, 3, 9);

    return num_failed;
}

int main(int argc, char ** argv) {
    const char * dump_path = nullptr;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else {
            fprintf(stderr, "usage: %s [-v] [--dump FILE]\n", argv[0]);
            return 2;
        }
    }

    int num_failed = 0;
    num_failed += test_type_traits(verbose);
    num_failed += test_known_codes(verbose);
    num_failed += test_row_validation(verbose);
    num_failed += test_decode_table(verbose, dump_path);
    num_failed += test_encoder(verbose);
    num_failed += test_get_rows(verbose);

    if (num_failed == 0) {
        printf("test-mxfp8: all tests passed\n");
    } else {
        printf("test-mxfp8: %d test(s) failed\n", num_failed);
    }

    return num_failed == 0 ? 0 : 1;
}
