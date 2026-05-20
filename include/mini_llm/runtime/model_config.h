#pragma once

#include <cstdint>
#include <string>

namespace mini_llm::runtime {

struct ModelConfig {
  std::string model_type{"qwen2"};
  int hidden_size{0};
  int intermediate_size{0};
  int num_hidden_layers{0};
  int num_attention_heads{0};
  int num_key_value_heads{0};
  int vocab_size{0};
  int max_position_embeddings{0};
  float rope_theta{1000000.0f};
  float rms_norm_eps{1e-6f};
  bool tie_word_embeddings{true};
};

struct GenerationConfig {
  int max_new_tokens{128};
  int eos_token_id{-1};
  float temperature{0.0f};
};

}  // namespace mini_llm::runtime

