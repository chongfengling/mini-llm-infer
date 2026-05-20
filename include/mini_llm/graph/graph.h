#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mini_llm::graph {

enum class OpType : std::uint8_t {
  kInput,
  kEmbedding,
  kRMSNorm,
  kLinear,
  kQuantLinear,
  kFusedQKVLinear,
  kRoPE,
  kAttention,
  kKVCacheAppend,
  kMLP,
  kFusedMLP,
  kLMHead,
  kUnknown,
};

struct Node {
  int id{-1};
  std::string name;
  OpType op_type{OpType::kUnknown};
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::unordered_map<std::string, std::string> attrs;
};

class Graph {
 public:
  int AddNode(Node node);
  const std::vector<Node>& nodes() const { return nodes_; }
  std::string DumpText() const;

 private:
  std::vector<Node> nodes_;
};

const char* ToString(OpType op_type);

}  // namespace mini_llm::graph

