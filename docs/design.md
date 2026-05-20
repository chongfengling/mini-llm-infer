# Design Notes

`mini-llm-infer` follows a layered design:

```text
Python tools
  -> exported model artifacts
  -> C++ runtime
  -> graph passes
  -> op dispatch
  -> CUDA kernels
```

The runtime should not depend on Hugging Face or PyTorch at inference time. All
checkpoint conversion and quantization should happen offline.

## Runtime Invariants

```text
1. Weight layout is fixed before runtime starts.
2. KV cache is allocated before prefill.
3. Prefill and decode are explicit execution modes.
4. Graph transform happens before memory planning.
5. Each operator has a documented ABI.
```

