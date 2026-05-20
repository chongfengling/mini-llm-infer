# Performance and Accuracy Plan

## Performance

Measure at three levels:

```text
operator
decoder layer
end-to-end generation
```

Minimum reported metrics:

```text
latency
tokens/s
TTFT
GPU memory
kernel launch count
```

## Accuracy

Compare against PyTorch FP16 reference:

```text
operator output error
layer hidden-state drift
logits cosine similarity
top-k overlap
perplexity
```

Quantization experiments should record:

```text
weight dtype
group size
scale granularity
zero-point mode
calibration data
```

