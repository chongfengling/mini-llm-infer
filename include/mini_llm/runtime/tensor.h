#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mini_llm/runtime/dtype.h"

namespace mini_llm::runtime {

struct Tensor {
  std::string name;
  void* data{nullptr};
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> stride;
  DType dtype{DType::kUnknown};
  Device device{};
  bool owns_data{false};

  std::int64_t Numel() const;
  std::size_t ByteSize() const;
};

std::size_t ElementSize(DType dtype);

}  // namespace mini_llm::runtime

