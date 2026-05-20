#pragma once

#include <memory>
#include <string>
#include <vector>

#include "mini_llm/graph/graph.h"

namespace mini_llm::graph {

class GraphPass {
 public:
  virtual ~GraphPass() = default;
  virtual const char* name() const = 0;
  virtual bool Run(Graph* graph) = 0;
};

std::vector<std::unique_ptr<GraphPass>> CreateDefaultInferencePasses();

}  // namespace mini_llm::graph

