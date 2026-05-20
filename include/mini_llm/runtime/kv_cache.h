#pragma once

#include <cstdint>

#include "mini_llm/runtime/dtype.h"

namespace mini_llm::runtime {

enum class KVCacheLayout {
  kLayerBatchHeadSeqDim,
  kLayerBatchSeqHeadDim,
};

struct KVCacheSpec {
  int num_layers{0};
  int batch_size{1};
  int num_kv_heads{0};
  int max_seq_len{0};
  int head_dim{0};
  DType dtype{DType::kFloat16};
  KVCacheLayout layout{KVCacheLayout::kLayerBatchHeadSeqDim};
};

struct KVCacheView {
  void* key{nullptr};
  void* value{nullptr};
  KVCacheSpec spec{};
  int current_seq_len{0};
};

}  // namespace mini_llm::runtime

