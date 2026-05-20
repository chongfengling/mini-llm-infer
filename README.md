# mini-llm-infer

`mini-llm-infer` 是一个面向 **CUDA 算子开发** 和 **LLM 推理框架开发** 的小型推理运行时项目。它的目标不是在功能规模上复刻 vLLM、SGLang 或 TensorRT-LLM，而是在工程结构、运行时抽象、图优化、量化接入、KV cache、benchmark 和精度分析方法上对标这些成熟框架。

项目主线：

```text
Hugging Face checkpoint
-> weight export / quantization
-> graph IR
-> graph transform
-> memory planning
-> CUDA op dispatch
-> prefill / decode
-> performance and accuracy report
```

第一目标模型建议使用 `Qwen2.5-0.5B-Instruct`。它是现代 decoder-only Transformer，包含 RMSNorm、RoPE、SwiGLU、GQA、KV cache 等推理框架关键路径，规模也适合在单张 RTX 5080 上开发和验证。

## Project Goals

本项目希望完成一个小而完整的 LLM inference runtime：

1. 加载 Hugging Face 风格模型权重和配置。
2. 实现 LLaMA/Qwen-style decoder-only Transformer 推理。
3. 支持 FP16 baseline。
4. 支持 INT8 / INT4 weight-only `QuantLinear`。
5. 支持 graph transform，将普通 `Linear` 替换为量化算子或 fused op。
6. 支持 prefill / decode 两阶段执行和 KV cache。
7. 提供算子级、层级、端到端的性能分析。
8. 提供算子级、层级、端到端的精度分析。

## Non-Goals

第一阶段不追求以下能力：

```text
continuous batching
distributed tensor parallel
pipeline parallel
speculative decoding
LoRA serving
multi-tenant scheduler
paged attention production implementation
full OpenAI-compatible API server
```

这些是 vLLM/SGLang 级别框架的重要能力，但第一版应先把核心推理链路打通。后续可以逐步演进。

## Target Hardware

推荐环境：

```text
GPU: NVIDIA RTX 5080 or newer Blackwell GPU
CUDA: 12.8+
CUDA arch: sm_120
Driver: compatible with CUDA 12.8+
CMake: 3.24+
Python: 3.10+
```

默认 CMake 配置会使用：

```cmake
CMAKE_CUDA_ARCHITECTURES=120
```

如果在 Ampere/Ada 上开发，可手动改成 `80`、`86`、`89` 等。

## Scope of Version 0

第一版固定如下约束，以保证项目能稳定落地：

```text
batch_size = 1
single GPU
greedy decode
FP16 activation
FP16 baseline Linear
INT8 / INT4 weight-only Linear
fixed max_seq_len
causal attention
static KV cache allocation
```

## Model Architecture

目标实现 Qwen/LLaMA 风格 decoder-only Transformer：

```text
Token Embedding
-> N x DecoderLayer
   -> RMSNorm
   -> QKV Linear
   -> RoPE
   -> Attention + KV Cache
   -> Output Linear
   -> RMSNorm
   -> Gate / Up / Down MLP
   -> SiLU / SwiGLU
-> Final RMSNorm
-> LM Head
-> Greedy Sampling
```

对应核心算子：

```text
Embedding
RMSNorm
Linear / QuantLinear
RoPE
Causal Attention
KV Cache Append/Read
SwiGLU MLP
LM Head
Top-1 sampling
```

## Repository Layout

```text
mini-llm-infer/
  CMakeLists.txt
  README.md
  pyproject.toml
  configs/
    qwen2_0_5b.json
  include/
    mini_llm/
      graph/
      ops/
      quant/
      runtime/
  src/
    graph/
    kernels/
    runtime/
  python/
    mini_llm_infer/
      export_weights.py
      quantize_weights.py
  examples/
    run_generation.py
  benchmarks/
    bench_ops.py
    bench_model.py
  docs/
    design.md
    performance_accuracy.md
    roadmap.md
  tests/
    README.md
```

## Core Components

### 1. Runtime

Runtime 负责模型执行生命周期：

```text
load model artifacts
allocate weights
allocate KV cache
allocate activation/workspace buffers
run prefill
run decode
return logits / token
```

核心文件：

```text
include/mini_llm/runtime/engine.h
include/mini_llm/runtime/tensor.h
include/mini_llm/runtime/kv_cache.h
src/runtime/engine.cpp
src/runtime/tensor.cpp
```

### 2. Graph IR

Graph IR 用于描述模型结构和 transform 前后的差异：

```text
Node
TensorRef
OpType
attributes
inputs
outputs
```

第一阶段的 IR 不需要做到编译器级别复杂，但必须能表达：

```text
Linear
QuantLinear
RMSNorm
RoPE
Attention
KVCacheAppend
MLP
```

核心文件：

```text
include/mini_llm/graph/graph.h
include/mini_llm/graph/passes.h
src/graph/graph.cpp
src/graph/passes.cpp
```

### 3. Graph Transforms

第一批 pass：

```text
LinearPrepack
ReplaceLinearWithQuantLinear
FuseQKV
FuseMLP
FuseRMSNormLinear
KVCacheRewrite
```

示例：

```text
Before:
  RMSNorm -> Linear(q)
          -> Linear(k)
          -> Linear(v)

After:
  RMSNorm -> FusedQKVLinear
```

示例：

```text
Before:
  Linear -> Dequant -> MatMul -> Add

After:
  QuantLinear
```

### 4. Quantization

第一版支持 weight-only quantization：

```text
A_fp16 x W_int8 -> C_fp16
A_fp16 x W_int4 -> C_fp16
```

推荐实验变量：

```text
dtype: int8, int4
group_size: 32, 64, 128
scale mode: per-channel, per-group
zero point: symmetric first, asymmetric later
accumulation: fp16/fp32 depending on kernel
```

工具：

```text
python/mini_llm_infer/quantize_weights.py
```

### 5. CUDA Kernels

第一阶段 CUDA kernel 重点：

```text
RMSNorm
RoPE
QuantLinear INT8
QuantLinear INT4
Causal Attention for batch=1
KV cache append
SwiGLU helper kernels
```

核心文件：

```text
src/kernels/rms_norm.cu
src/kernels/rope.cu
src/kernels/quant_linear.cu
src/kernels/attention.cu
include/mini_llm/ops/kernels.h
```

`QuantLinear` 可以复用你已有的 CUDA GEMM / 量化 GEMM 经验，并逐步替换为更复杂的 kernel。

## Data Flow

### Model Export

原始数据来自 Hugging Face checkpoint：

```text
config.json
tokenizer.json
model.safetensors
generation_config.json
```

导出流程：

```bash
python -m mini_llm_infer.export_weights \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --out artifacts/qwen2_0_5b/fp16
```

输出建议：

```text
artifacts/qwen2_0_5b/fp16/
  config.json
  tokenizer.json
  metadata.json
  weights/
    model.embed_tokens.weight.bin
    model.layers.0.self_attn.q_proj.weight.bin
    ...
```

### Weight Quantization

```bash
python -m mini_llm_infer.quantize_weights \
  --input artifacts/qwen2_0_5b/fp16 \
  --out artifacts/qwen2_0_5b/int4_g128 \
  --dtype int4 \
  --group-size 128
```

输出建议：

```text
artifacts/qwen2_0_5b/int4_g128/
  metadata.json
  weights/
    *.qweight.bin
    *.scale.bin
    *.zero.bin
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
```

如果不是 RTX 5080 / Blackwell：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
```

## Python Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

可选依赖：

```bash
pip install torch transformers safetensors numpy
```

## Example Usage

当前示例是占位脚手架，后续会接入真实 runtime：

```bash
python examples/run_generation.py \
  --model-dir artifacts/qwen2_0_5b/int4_g128 \
  --prompt "Explain CUDA tensor cores in one paragraph."
```

目标输出：

```text
prompt tokens
prefill latency
decode latency per token
generated text
```

## Benchmark Plan

性能分析分三层。

### Operator-Level

```bash
python benchmarks/bench_ops.py --op quant_linear --dtype int4 --m 1 --n 2048 --k 2048
python benchmarks/bench_ops.py --op rms_norm --hidden-size 2048
python benchmarks/bench_ops.py --op attention --seq-len 2048 --num-heads 14
```

指标：

```text
latency_us
effective bandwidth
effective TFLOPS / TOPS
kernel launch count
workspace bytes
```

### Layer-Level

```text
single DecoderLayer prefill latency
single DecoderLayer decode latency
attention / MLP / norm ratio
```

### End-to-End

```bash
python benchmarks/bench_model.py \
  --model-dir artifacts/qwen2_0_5b/int4_g128 \
  --prompt-len 512 \
  --generate-len 128
```

指标：

```text
TTFT
prefill tokens/s
decode tokens/s
total latency
peak GPU memory
kernel launches per generated token
```

## Accuracy Plan

精度分析同样分三层。

### Operator-Level

和 PyTorch reference 对齐：

```text
max_abs_error
mean_abs_error
relative_error
cosine_similarity
```

### Layer-Level

逐层比较 hidden states：

```text
layer_i hidden cosine similarity
layer_i max_abs_error
layer_i logits drift
```

### End-to-End

对比 FP16 baseline、INT8、INT4：

```text
logits cosine similarity
top-1 match rate
top-k overlap
perplexity
generated text difference
```

推荐第一阶段接受标准：

```text
FP16 runtime vs PyTorch FP16:
  hidden/logits close enough for deterministic greedy decode

INT8:
  low perplexity regression
  high top-k overlap

INT4:
  visible but explainable degradation
  group_size and scale mode documented
```

## Development Milestones

### Milestone 0: Skeleton

```text
project layout
CMake
Python package
README
design docs
empty runtime and graph APIs
```

### Milestone 1: Synthetic Tiny Model

```text
2-layer decoder-only model
random weights
PyTorch reference
FP16 runtime operator correctness
```

### Milestone 2: FP16 Runtime

```text
Embedding
RMSNorm
Linear
RoPE
Attention
MLP
KV cache
greedy decode
```

### Milestone 3: Model Import

```text
Qwen2.5-0.5B config parser
HF safetensors export
runtime weight format
tokenizer integration
```

### Milestone 4: QuantLinear

```text
INT8 weight-only
INT4 group-wise
weight prepack
scale metadata
CUDA kernel dispatch
```

### Milestone 5: Graph Transform

```text
Linear -> QuantLinear
QKV fusion
MLP fusion
RMSNorm + Linear fusion
KV cache rewrite
graph dump before/after
```

### Milestone 6: Reports

```text
operator benchmark
layer benchmark
end-to-end benchmark
accuracy comparison
Nsight Compute notes
```

## Engineering Principles

本项目借鉴 vLLM/SGLang 的工程思想，但保持实现范围可控：

```text
clear runtime abstraction
explicit model graph
separate graph transform and execution
separate weight export and runtime
stable operator ABI
observable benchmark and accuracy reports
reproducible profiling
```

每个 CUDA kernel 都应尽量满足：

```text
documented input layout
documented output layout
documented alignment requirement
documented fallback path
unit-level correctness test
operator benchmark
```

## Current Status

当前仓库是项目骨架。它定义了：

```text
runtime API
graph API
quantization config
kernel entry points
Python tooling entry points
benchmark entry points
design documentation
```

下一步建议优先实现：

```text
1. Synthetic tiny Transformer PyTorch reference
2. Tensor / Graph / Runtime 基础功能
3. RMSNorm 和 RoPE CUDA kernel
4. FP16 Linear baseline
5. KV cache layout
```

