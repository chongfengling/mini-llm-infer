#include "mini_llm/runtime/engine.h"

#include <stdexcept>

namespace mini_llm::runtime {

Engine::Engine(EngineOptions options) : options_(std::move(options)) {}

bool Engine::Load() {
  // TODO: Load config, model metadata, weight buffers, and initialize KV cache.
  // Keep this method side-effectful but deterministic: the runtime should not
  // quantize weights at inference time.
  return false;
}

bool Engine::Prefill(const std::vector<int>& input_ids) {
  if (input_ids.empty()) {
    return false;
  }
  // TODO: Execute graph in prefill mode and populate KV cache.
  return false;
}

DecodeResult Engine::Decode(int token_id) {
  if (token_id < 0) {
    throw std::invalid_argument("token_id must be non-negative");
  }
  // TODO: Execute graph in decode mode and return logits / sampled token.
  return DecodeResult{};
}

}  // namespace mini_llm::runtime

