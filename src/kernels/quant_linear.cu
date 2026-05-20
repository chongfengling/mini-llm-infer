#include "mini_llm/ops/kernels.h"

#include <cuda_runtime.h>

namespace mini_llm::ops {

namespace {

__global__ void QuantLinearPlaceholderKernel() {}

}  // namespace

void LaunchQuantLinearInt8(const void* activation, const void* qweight,
                           const void* scales, void* output, int m, int n,
                           int k, int group_size, cudaStream_t stream) {
  (void)activation;
  (void)qweight;
  (void)scales;
  (void)output;
  (void)m;
  (void)n;
  (void)k;
  (void)group_size;
  QuantLinearPlaceholderKernel<<<1, 1, 0, stream>>>();
}

void LaunchQuantLinearInt4(const void* activation, const void* qweight,
                           const void* scales, const void* zeros, void* output,
                           int m, int n, int k, int group_size,
                           cudaStream_t stream) {
  (void)activation;
  (void)qweight;
  (void)scales;
  (void)zeros;
  (void)output;
  (void)m;
  (void)n;
  (void)k;
  (void)group_size;
  QuantLinearPlaceholderKernel<<<1, 1, 0, stream>>>();
}

}  // namespace mini_llm::ops

