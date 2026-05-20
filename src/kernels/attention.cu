#include "mini_llm/ops/kernels.h"

#include <cuda_runtime.h>

namespace mini_llm::ops {

namespace {

__global__ void AttentionPlaceholderKernel() {}

}  // namespace

void LaunchCausalAttention(const void* q, const void* k_cache,
                           const void* v_cache, void* output, int seq_len,
                           int num_heads, int num_kv_heads, int head_dim,
                           cudaStream_t stream) {
  (void)q;
  (void)k_cache;
  (void)v_cache;
  (void)output;
  (void)seq_len;
  (void)num_heads;
  (void)num_kv_heads;
  (void)head_dim;
  AttentionPlaceholderKernel<<<1, 1, 0, stream>>>();
}

}  // namespace mini_llm::ops

