#pragma once

#include "common.cuh"

// Returns false unless GGML_CUDA_P60_FA_PREFILL=1 and the sm_60 h256 prefill layout is supported.
bool ggml_cuda_p60_fa_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
