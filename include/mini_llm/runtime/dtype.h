#pragma once

#include <cstdint>

namespace mini_llm::runtime {

enum class DType : std::uint8_t {
  kFloat32,
  kFloat16,
  kBFloat16,
  kInt8,
  kInt4Packed,
  kUInt8,
  kUnknown,
};

enum class DeviceType : std::uint8_t {
  kCPU,
  kCUDA,
};

struct Device {
  DeviceType type{DeviceType::kCUDA};
  int index{0};
};

const char* ToString(DType dtype);

}  // namespace mini_llm::runtime

