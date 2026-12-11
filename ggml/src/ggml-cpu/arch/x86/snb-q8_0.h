#pragma once

// SNB Q8_0 repack buffer type (Q8_0_R4 layout, fp32 block scales) -- backend glue.
// Kernels and layout: snb-q8_0-gemv.h. Design note: docs/research/kernel-q8_0-tg.md.

#include "ggml-backend.h"

#if defined(__AVX__) && !defined(__AVX2__)
ggml_backend_buffer_type_t ggml_backend_cpu_snb_q8_0_buffer_type(void);
#endif
