#include "mini_llm/runtime/tensor.h"

#include <numeric>
#include <stdexcept>

namespace mini_llm::runtime {

const char* ToString(DType dtype) {
  switch (dtype) {
    case DType::kFloat32:
      return "float32";
    case DType::kFloat16:
      return "float16";
    case DType::kBFloat16:
      return "bfloat16";
    case DType::kInt8:
      return "int8";
    case DType::kInt4Packed:
      return "int4_packed";
    case DType::kUInt8:
      return "uint8";
    case DType::kUnknown:
    default:
      return "unknown";
  }
}

std::size_t ElementSize(DType dtype) {
  switch (dtype) {
    case DType::kFloat32:
      return 4;
    case DType::kFloat16:
    case DType::kBFloat16:
      return 2;
    case DType::kInt8:
    case DType::kUInt8:
      return 1;
    case DType::kInt4Packed:
      return 1;
    case DType::kUnknown:
    default:
      throw std::invalid_argument("unknown dtype");
  }
}

std::int64_t Tensor::Numel() const {
  if (shape.empty()) {
    return 0;
  }
  return std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                         [](std::int64_t a, std::int64_t b) { return a * b; });
}

std::size_t Tensor::ByteSize() const {
  if (dtype == DType::kInt4Packed) {
    return static_cast<std::size_t>((Numel() + 1) / 2);
  }
  return static_cast<std::size_t>(Numel()) * ElementSize(dtype);
}

}  // namespace mini_llm::runtime

