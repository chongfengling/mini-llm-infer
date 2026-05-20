#pragma once

#include <cuda_runtime.h>

namespace mini_llm::ops {

void LaunchRMSNorm(const void* input, const void* weight, void* output,
                   int rows, int hidden_size, float eps, cudaStream_t stream);

void LaunchRoPE(void* q, void* k, int num_heads, int num_kv_heads, int seq_len,
                int head_dim, int position_offset, float rope_theta,
                cudaStream_t stream);

void LaunchQuantLinearInt8(const void* activation, const void* qweight,
                           const void* scales, void* output, int m, int n,
                           int k, int group_size, cudaStream_t stream);

void LaunchQuantLinearInt4(const void* activation, const void* qweight,
                           const void* scales, const void* zeros, void* output,
                           int m, int n, int k, int group_size,
                           cudaStream_t stream);

void LaunchCausalAttention(const void* q, const void* k_cache,
                           const void* v_cache, void* output, int seq_len,
                           int num_heads, int num_kv_heads, int head_dim,
                           cudaStream_t stream);

}  // namespace mini_llm::ops

