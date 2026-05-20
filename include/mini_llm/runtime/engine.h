#pragma once

#include <string>
#include <vector>

#include "mini_llm/runtime/kv_cache.h"
#include "mini_llm/runtime/model_config.h"
#include "mini_llm/runtime/tensor.h"

namespace mini_llm::runtime {

struct EngineOptions {
  std::string model_dir;
  std::string quantization{"fp16"};
  int device_id{0};
  int max_seq_len{2048};
  bool enable_cuda_graph{false};
};

struct DecodeResult {
  int token_id{-1};
  Tensor logits;
};

class Engine {
 public:
  explicit Engine(EngineOptions options);

  bool Load();
  bool Prefill(const std::vector<int>& input_ids);
  DecodeResult Decode(int token_id);

  const ModelConfig& config() const { return config_; }

 private:
  EngineOptions options_;
  ModelConfig config_{};
  KVCacheView kv_cache_{};
};

}  // namespace mini_llm::runtime

