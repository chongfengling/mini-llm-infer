#include "mini_llm/graph/graph.h"

#include <sstream>

namespace mini_llm::graph {

const char* ToString(OpType op_type) {
  switch (op_type) {
    case OpType::kInput:
      return "Input";
    case OpType::kEmbedding:
      return "Embedding";
    case OpType::kRMSNorm:
      return "RMSNorm";
    case OpType::kLinear:
      return "Linear";
    case OpType::kQuantLinear:
      return "QuantLinear";
    case OpType::kFusedQKVLinear:
      return "FusedQKVLinear";
    case OpType::kRoPE:
      return "RoPE";
    case OpType::kAttention:
      return "Attention";
    case OpType::kKVCacheAppend:
      return "KVCacheAppend";
    case OpType::kMLP:
      return "MLP";
    case OpType::kFusedMLP:
      return "FusedMLP";
    case OpType::kLMHead:
      return "LMHead";
    case OpType::kUnknown:
    default:
      return "Unknown";
  }
}

int Graph::AddNode(Node node) {
  node.id = static_cast<int>(nodes_.size());
  nodes_.push_back(std::move(node));
  return nodes_.back().id;
}

std::string Graph::DumpText() const {
  std::ostringstream os;
  for (const auto& node : nodes_) {
    os << node.id << " " << node.name << " " << ToString(node.op_type) << "\n";
  }
  return os.str();
}

}  // namespace mini_llm::graph

