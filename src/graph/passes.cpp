#include "mini_llm/graph/passes.h"

namespace mini_llm::graph {

namespace {

class ReplaceLinearWithQuantLinearPass final : public GraphPass {
 public:
  const char* name() const override { return "ReplaceLinearWithQuantLinear"; }

  bool Run(Graph* graph) override {
    bool changed = false;
    for (auto& node : const_cast<std::vector<Node>&>(graph->nodes())) {
      if (node.op_type == OpType::kLinear && node.attrs.count("quantized_weight") > 0) {
        node.op_type = OpType::kQuantLinear;
        changed = true;
      }
    }
    return changed;
  }
};

}  // namespace

std::vector<std::unique_ptr<GraphPass>> CreateDefaultInferencePasses() {
  std::vector<std::unique_ptr<GraphPass>> passes;
  passes.emplace_back(std::make_unique<ReplaceLinearWithQuantLinearPass>());
  return passes;
}

}  // namespace mini_llm::graph

