cmake_minimum_required(VERSION 3.24)

project(mini_llm_infer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

option(MLI_BUILD_TESTS "Build mini-llm-infer tests" OFF)
option(MLI_BUILD_BENCHMARKS "Build mini-llm-infer C++ benchmarks" OFF)

add_library(mini_llm_infer STATIC
  src/runtime/tensor.cpp
  src/runtime/engine.cpp
  src/graph/graph.cpp
  src/graph/passes.cpp
  src/kernels/rms_norm.cu
  src/kernels/rope.cu
  src/kernels/quant_linear.cu
  src/kernels/attention.cu
)

target_include_directories(mini_llm_infer
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(mini_llm_infer
  PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
)

set_target_properties(mini_llm_infer PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON
)

