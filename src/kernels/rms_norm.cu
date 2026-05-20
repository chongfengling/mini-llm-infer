#include "mini_llm/ops/kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mini_llm::ops {

namespace {

__global__ void RmsNormPlaceholderKernel() {}

}  // namespace

void LaunchRMSNorm(const void* input, const void* weight, void* output,
                   int rows, int hidden_size, float eps, cudaStream_t stream) {
  (void)input;
  (void)weight;
  (void)output;
  (void)rows;
  (void)hidden_size;
  (void)eps;
  RmsNormPlaceholderKernel<<<1, 1, 0, stream>>>();
}

}  // namespace mini_llm::ops

