#pragma once

#include <cstdint>
#include <string>

namespace mini_llm::quant {

enum class QuantDType : std::uint8_t {
  kNone,
  kInt8,
  kInt4,
};

enum class ScaleGranularity : std::uint8_t {
  kPerTensor,
  kPerChannel,
  kPerGroup,
};

struct QuantConfig {
  QuantDType weight_dtype{QuantDType::kNone};
  ScaleGranularity scale_granularity{ScaleGranularity::kPerGroup};
  int group_size{128};
  bool symmetric{true};
  bool weight_only{true};
  std::string packing_layout{"row_major_interleaved"};
};

}  // namespace mini_llm::quant

