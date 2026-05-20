#include "mini_llm/ops/kernels.h"

#include <cuda_runtime.h>

namespace mini_llm::ops {

namespace {

__global__ void RopePlaceholderKernel() {}

}  // namespace

void LaunchRoPE(void* q, void* k, int num_heads, int num_kv_heads, int seq_len,
                int head_dim, int position_offset, float rope_theta,
                cudaStream_t stream) {
  (void)q;
  (void)k;
  (void)num_heads;
  (void)num_kv_heads;
  (void)seq_len;
  (void)head_dim;
  (void)position_offset;
  (void)rope_theta;
  RopePlaceholderKernel<<<1, 1, 0, stream>>>();
}

}  // namespace mini_llm::ops

