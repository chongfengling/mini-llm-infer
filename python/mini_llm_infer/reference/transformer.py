"""Decoder-only Transformer reference components.

This file implements a small, explicit PyTorch reference for the model pieces
used by LLaMA/Qwen-style decoder-only inference and training. Each module also
declares its role, expected inputs, outputs, and tensor shapes.

Shape symbols:
    B    = batch size
    S    = current sequence length
    V    = vocabulary size
    D    = hidden size / model dimension
    H    = number of query attention heads
    Hkv  = number of key/value heads, used by MQA/GQA
    Dh   = head dimension, Dh = D / H
    Dff  = FFN intermediate size
    L    = number of decoder layers
    Skv  = cached KV sequence length during decode
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


LayerKV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class TransformerConfig:
    """Model hyper-parameters.

    Attributes:
        vocab_size: V, number of tokens in vocabulary.
        hidden_size: D, model hidden dimension.
        intermediate_size: Dff, FFN inner dimension.
        num_hidden_layers: L, number of decoder blocks.
        num_attention_heads: H, number of query heads.
        num_key_value_heads: Hkv, number of key/value heads.
        max_position_embeddings: maximum supported sequence length.
        rope_theta: base frequency for RoPE, if RoPE is used.
        rms_norm_eps: epsilon used by RMSNorm.
    """

    vocab_size: int = 32
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    max_position_embeddings: int = 64
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

    @property
    def head_dim(self) -> int:
        """Dh = D / H."""

        return self.hidden_size // self.num_attention_heads


class TokenEmbedding(nn.Module):
    """Token embedding layer.

    Role:
        Convert discrete token ids into continuous hidden vectors.

    Parameters:
        embedding.weight: Tensor [V, D]
            Learnable lookup table where row t is the vector for token id t.

    Forward input:
        input_ids: LongTensor [B, S]
            Token ids produced by a tokenizer. Valid values are in [0, V).

    Forward output:
        token_embeds: Tensor [B, S, D]
            Dense vector representation for every token.

    Math:
        token_embeds[b, s, :] = embedding.weight[input_ids[b, s]]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


def _build_sinusoidal_table(
    max_position_embeddings: int,
    hidden_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the original Transformer sinusoidal position table.

    Args:
        max_position_embeddings: Number of positions to precompute.
        hidden_size: D, positional vector width.
        device: Optional device for the returned tensor.
        dtype: Optional dtype for the returned tensor.

    Returns:
        Tensor [max_position_embeddings, hidden_size].
    """

    if max_position_embeddings <= 0:
        raise ValueError("max_position_embeddings must be positive")
    if hidden_size <= 0:
        raise ValueError("hidden_size must be positive")

    compute_dtype = torch.float32
    positions = torch.arange(
        max_position_embeddings,
        device=device,
        dtype=compute_dtype,
    ).unsqueeze(1)
    even_dims = torch.arange(0, hidden_size, 2, device=device, dtype=compute_dtype)
    div_term = torch.pow(10000.0, even_dims / hidden_size)

    table = torch.zeros(max_position_embeddings, hidden_size, device=device, dtype=compute_dtype)
    table[:, 0::2] = torch.sin(positions / div_term)
    table[:, 1::2] = torch.cos(positions / div_term[: table[:, 1::2].shape[1]])
    return table.to(dtype=dtype)


class SinusoidalPositionEncoding(nn.Module):
    """Sinusoidal positional encoding used by the original Transformer.

    Role:
        Add deterministic absolute position information to token embeddings.
        This is the position encoding from "Attention Is All You Need", not a
        learned embedding table.

    Buffers:
        position_encoding: Tensor [max_position_embeddings, D]
            Fixed sinusoidal table. It is not learned by gradient descent.

    Formula:
        PE[pos, 2i]     = sin(pos / 10000^(2i / D))
        PE[pos, 2i + 1] = cos(pos / 10000^(2i / D))

        pos = token position
        i   = hidden dimension pair index
        D   = hidden size

    Forward input:
        token_embeds: Tensor [B, S, D]
            Output from TokenEmbedding.
        position_ids: LongTensor [S] or [B, S]
            Position index for each token. Valid values are in
            [0, max_position_embeddings).

    Forward output:
        hidden_states: Tensor [B, S, D]
            token_embeds + position_encoding[position_ids].

    Note:
        A 1-D position_ids tensor [S] is broadcast across the batch. A 2-D
        position_ids tensor [B, S] can give each batch item its own positions.
        Modern LLaMA/Qwen-style decoder-only models commonly use RoPE instead,
        where position information is injected inside attention through Q/K.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "position_encoding",
            _build_sinusoidal_table(config.max_position_embeddings, config.hidden_size),
            persistent=False,
        )

    def forward(self, token_embeds: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        position_ids = position_ids.to(device=self.position_encoding.device, dtype=torch.long)
        position_embeds = self.position_encoding[position_ids]
        position_embeds = position_embeds.to(device=token_embeds.device, dtype=token_embeds.dtype)
        return token_embeds + position_embeds


class RMSNorm(nn.Module):
    """Root-mean-square normalization.

    Role:
        Normalize each token vector by its root mean square before applying a
        learned per-channel scale. RMSNorm does not subtract the mean, so it is
        cheaper than LayerNorm and matches the normalization commonly used by
        decoder-only LLMs.

    Parameters:
        weight: Tensor [D]
            Learnable scale applied after normalization.

    Formula:
        rms = sqrt(mean(hidden_states ** 2, dim=-1, keepdim=True) + eps)
        normalized_states = hidden_states / rms * weight

    Forward input:
        hidden_states: Tensor [B, S, D]
            Hidden states for B batch items, S tokens, and hidden size D.

    Forward output:
        normalized_states: Tensor [B, S, D]
            RMS-normalized hidden states with the same shape as the input.

    Numerical behavior:
        The RMS statistic is accumulated in float32 and then cast back to the
        input dtype before applying ``weight``. This avoids fp16/bfloat16
        overflow and keeps this reference aligned with typical LLM RMSNorm
        kernels.

    Pre-Norm usage:
        Decoder-only LLMs usually use Pre-Norm:
            x = x + Attention(RMSNorm(x))
            x = x + MLP(RMSNorm(x))
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states_fp32 = hidden_states.to(dtype=torch.float32)
        variance = hidden_states_fp32.pow(2).mean(dim=-1, keepdim=True)  # [B, S, 1]
        normalized_states = hidden_states_fp32 * torch.rsqrt(variance + self.config.rms_norm_eps)
        return normalized_states.to(dtype=input_dtype) * self.weight.to(dtype=input_dtype)


class QKVProjection(nn.Module):
    """Projection from hidden states to Q, K, and V.

    Role:
        Produce query, key, and value tensors used by self-attention.

    Parameters:
        q_proj.weight: Tensor [H * Dh, D] == [D, D]
        k_proj.weight: Tensor [Hkv * Dh, D]
        v_proj.weight: Tensor [Hkv * Dh, D]

        PyTorch Linear stores weights as [out_features, in_features] and
        computes ``output = hidden_states @ weight.T``.

    Forward input:
        hidden_states: Tensor [B, S, D]

    Forward output:
        query: Tensor [B, H, S, Dh]
        key:   Tensor [B, Hkv, S, Dh]
        value: Tensor [B, Hkv, S, Dh]

    Math:
        query_linear = q_proj(hidden_states)  # [B, S, H * Dh]
        key_linear   = k_proj(hidden_states)  # [B, S, Hkv * Dh]
        value_linear = v_proj(hidden_states)  # [B, S, Hkv * Dh]

        query = query_linear.view(B, S, H, Dh).transpose(1, 2)
        key   = key_linear.view(B, S, Hkv, Dh).transpose(1, 2)
        value = value_linear.view(B, S, Hkv, Dh).transpose(1, 2)

    Note:
        If Hkv == H, this is normal multi-head attention.
        If Hkv < H, this is grouped-query attention or multi-query attention.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        kv_size = config.num_key_value_heads * config.head_dim
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        batch_size, seq_length, _ = hidden_states.shape
        q = q.view(
            batch_size,
            seq_length,
            self.config.num_attention_heads,
            self.config.head_dim,
        )
        k = k.view(
            batch_size,
            seq_length,
            self.config.num_key_value_heads,
            self.config.head_dim,
        )
        v = v.view(
            batch_size,
            seq_length,
            self.config.num_key_value_heads,
            self.config.head_dim,
        )

        q = q.transpose(1, 2)  # [B, H, S, Dh]
        k = k.transpose(1, 2)  # [B, Hkv, S, Dh]
        v = v.transpose(1, 2)  # [B, Hkv, S, Dh]
        return q, k, v


class RotaryPositionEmbedding(nn.Module):
    """RoPE applied to Q and K.

    Role:
        Inject relative position information into attention without adding a
        separate position embedding tensor to hidden states. RoPE rotates each
        even/odd feature pair in Q and K by a position-dependent angle.

    Forward input:
        query: Tensor [B, H, S, Dh]
        key: Tensor [B, Hkv, S, Dh]
        position_ids: LongTensor [B, S] or [S]

    Forward output:
        query: Tensor [B, H, S, Dh]
        key: Tensor [B, Hkv, S, Dh]

    Formula:
        inv_freq[i] = 1 / rope_theta ** (2i / Dh)
        angle[pos, i] = position_ids[pos] * inv_freq[i]

        out[..., 2i]     = x[..., 2i] * cos(angle) - x[..., 2i + 1] * sin(angle)
        out[..., 2i + 1] = x[..., 2i] * sin(angle) + x[..., 2i + 1] * cos(angle)

    Note:
        RoPE is applied to Q/K, not V. Dh must be even.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

    def _build_cos_sin(
        self,
        position_ids: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = position_ids.to(device=device, dtype=torch.float32)
        inv_freq = 1.0 / (
            self.config.rope_theta
            ** (
                torch.arange(0, self.config.head_dim, 2, device=device, dtype=torch.float32)
                / self.config.head_dim
            )
        )
        angles = positions.unsqueeze(-1) * inv_freq
        return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)

    @staticmethod
    def _apply_rotary(
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if cos.ndim == 2:
            cos = cos[None, None, :, :]
            sin = sin[None, None, :, :]
        else:
            cos = cos[:, None, :, :]
            sin = sin[:, None, :, :]

        states_even = states[..., 0::2]
        states_odd = states[..., 1::2]
        rotated = torch.empty_like(states)
        rotated[..., 0::2] = states_even * cos - states_odd * sin
        rotated[..., 1::2] = states_even * sin + states_odd * cos
        return rotated

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query.ndim != 4:
            raise ValueError("query must have shape [B, H, S, Dh]")
        if key.ndim != 4:
            raise ValueError("key must have shape [B, Hkv, S, Dh]")
        if key.device != query.device:
            raise ValueError("query and key must be on the same device")

        batch_size, num_heads, seq_length, head_dim = query.shape
        if num_heads != self.config.num_attention_heads:
            raise ValueError("query head count must match config.num_attention_heads")
        if key.shape[1] != self.config.num_key_value_heads:
            raise ValueError("key head count must match config.num_key_value_heads")
        if key.shape[0] != batch_size or key.shape[2] != seq_length or key.shape[3] != head_dim:
            raise ValueError("query and key must share B, S, and Dh dimensions")
        if head_dim != self.config.head_dim:
            raise ValueError("query/key head_dim must match config.head_dim")
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")

        if position_ids.ndim == 1:
            if position_ids.shape[0] != seq_length:
                raise ValueError("1-D position_ids must have shape [S]")
        elif position_ids.ndim == 2:
            if position_ids.shape != (batch_size, seq_length):
                raise ValueError("2-D position_ids must have shape [B, S]")
        else:
            raise ValueError("position_ids must have shape [S] or [B, S]")

        cos_query, sin_query = self._build_cos_sin(
            position_ids,
            device=query.device,
            dtype=query.dtype,
        )
        rotated_query = self._apply_rotary(query, cos_query, sin_query)

        if key.dtype == query.dtype:
            cos_key, sin_key = cos_query, sin_query
        else:
            cos_key, sin_key = self._build_cos_sin(
                position_ids,
                device=key.device,
                dtype=key.dtype,
            )
        rotated_key = self._apply_rotary(key, cos_key, sin_key)
        return rotated_query, rotated_key


class KVCache(nn.Module):
    """Key/value cache manager for autoregressive inference.

    Role:
        Store historical K/V so decode steps do not recompute attention keys
        and values for previous tokens.

    Forward input:
        key: Tensor [B, Hkv, S, Dh]
            New key states for current prefill chunk or decode token.
        value: Tensor [B, Hkv, S, Dh]
            New value states for current prefill chunk or decode token.
        past_key_value: optional tuple
            past_key: Tensor [B, Hkv, Skv, Dh]
            past_value: Tensor [B, Hkv, Skv, Dh]

    Forward output:
        present_key_value: tuple
            present_key: Tensor [B, Hkv, Skv + S, Dh]
            present_value: Tensor [B, Hkv, Skv + S, Dh]

    Note:
        Training usually does not use KV cache. The sequence dimension is
        dimension 2 because Q/K/V tensors in this reference use attention layout
        [B, heads, S, Dh].
    """

    def forward(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        past_key_value: LayerKV | None = None,
    ) -> LayerKV:
        if key.ndim != 4:
            raise ValueError("key must have shape [B, Hkv, S, Dh]")
        if value.ndim != 4:
            raise ValueError("value must have shape [B, Hkv, S, Dh]")
        if value.shape != key.shape:
            raise ValueError("key and value must have the same shape")
        if value.device != key.device:
            raise ValueError("key and value must be on the same device")
        if value.dtype != key.dtype:
            raise ValueError("key and value must have the same dtype")

        if past_key_value is None:
            return key, value
        past_key, past_value = past_key_value
        if past_key.ndim != 4:
            raise ValueError("past_key must have shape [B, Hkv, Skv, Dh]")
        if past_value.ndim != 4:
            raise ValueError("past_value must have shape [B, Hkv, Skv, Dh]")
        if past_value.shape != past_key.shape:
            raise ValueError("past_key and past_value must have the same shape")
        if past_key.shape[:2] != key.shape[:2] or past_key.shape[3] != key.shape[3]:
            raise ValueError("past and current K/V must share B, Hkv, and Dh dimensions")
        if past_key.device != key.device or past_value.device != key.device:
            raise ValueError("past and current K/V must be on the same device")
        if past_key.dtype != key.dtype or past_value.dtype != key.dtype:
            raise ValueError("past and current K/V must have the same dtype")

        present_key = torch.cat([past_key, key], dim=2)
        present_value = torch.cat([past_value, value], dim=2)
        return present_key, present_value


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention.

    Role:
        Let each token aggregate information from itself and previous tokens.
        The causal mask prevents position i from attending to future positions.

    Submodules:
        qkv_proj: QKVProjection
        rope: RotaryPositionEmbedding applied to Q/K
        kv_cache: KVCache during decode/prefill caching
        o_proj: output projection [D, D]

    Forward input:
        hidden_states: Tensor [B, S, D]
        attention_mask: optional additive Tensor broadcastable to
            [B, H, S, Skv + S]. Values are added to attention scores.
        position_ids: optional LongTensor [B, S] or [S]. If omitted, positions
            are inferred from the past cache length.
        past_key_value: optional tuple
            past_key: Tensor [B, Hkv, Skv, Dh]
            past_value: Tensor [B, Hkv, Skv, Dh]
        use_cache: bool

    Internal shapes:
        query: Tensor [B, H, S, Dh]
        key: Tensor [B, Hkv, Skv + S, Dh]
        value: Tensor [B, Hkv, Skv + S, Dh]
        attention_scores: Tensor [B, H, S, Skv + S]
        attention_probs: Tensor [B, H, S, Skv + S]
        context: Tensor [B, H, S, Dh]

    Forward output:
        attn_output: Tensor [B, S, D]
        present_key_value: optional tuple
            present_key: Tensor [B, Hkv, Skv + S, Dh]
            present_value: Tensor [B, Hkv, Skv + S, Dh]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.num_attention_heads % config.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.config = config
        self.qkv_proj = QKVProjection(config)
        self.rope = RotaryPositionEmbedding(config)
        self.kv_cache = KVCache()
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.num_q_per_kv = config.num_attention_heads // config.num_key_value_heads

    @staticmethod
    def _repeat_kv(x: torch.Tensor, num_repeats: int) -> torch.Tensor:
        """Repeat KV heads to match the number of query heads."""

        if num_repeats == 1:
            return x
        return x.repeat_interleave(num_repeats, dim=1)

    @staticmethod
    def _default_position_ids(
        *,
        seq_length: int,
        past_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.arange(past_length, past_length + seq_length, device=device, dtype=torch.long)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: LayerKV | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerKV | None]:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [B, S, D]")
        batch_size, seq_length, hidden_size = hidden_states.shape
        if hidden_size != self.config.hidden_size:
            raise ValueError("hidden_states last dimension must match config.hidden_size")

        past_length = 0 if past_key_value is None else past_key_value[0].shape[2]
        if position_ids is None:
            position_ids = self._default_position_ids(
                seq_length=seq_length,
                past_length=past_length,
                device=hidden_states.device,
            )

        query, key, value = self.qkv_proj(hidden_states)
        query, key = self.rope(query, key, position_ids)

        if past_key_value is not None or use_cache:
            key, value = self.kv_cache(key, value, past_key_value)
        present_key_value = (key, value) if use_cache else None

        key_for_attn = self._repeat_kv(key, self.num_q_per_kv)
        value_for_attn = self._repeat_kv(value, self.num_q_per_kv)

        attention_scores = torch.matmul(query, key_for_attn.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.config.head_dim)

        total_key_length = key_for_attn.shape[-2]
        query_positions = torch.arange(
            past_length,
            past_length + seq_length,
            device=hidden_states.device,
        )
        key_positions = torch.arange(total_key_length, device=hidden_states.device)
        causal_mask = key_positions[None, :] > query_positions[:, None]
        attention_scores = attention_scores.masked_fill(
            causal_mask[None, None, :, :],
            torch.finfo(attention_scores.dtype).min,
        )

        if attention_mask is not None:
            if attention_mask.ndim != 4:
                raise ValueError("attention_mask must have shape [B or 1, H or 1, S, Skv + S]")
            if attention_mask.shape[0] not in (1, batch_size):
                raise ValueError("attention_mask batch dimension must be 1 or B")
            if attention_mask.shape[1] not in (1, self.config.num_attention_heads):
                raise ValueError("attention_mask head dimension must be 1 or H")
            if attention_mask.shape[-2:] != (seq_length, total_key_length):
                raise ValueError("attention_mask must match current query and key lengths")
            attention_mask = attention_mask.to(
                device=attention_scores.device,
                dtype=attention_scores.dtype,
            )
            attention_scores = attention_scores + attention_mask

        attention_probs = F.softmax(attention_scores.float(), dim=-1).to(dtype=hidden_states.dtype)
        context = torch.matmul(attention_probs, value_for_attn)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_length, hidden_size)
        attn_output = self.o_proj(context)
        return attn_output, present_key_value


class FeedForward(nn.Module):
    """Transformer MLP / FFN.

    Role:
        Apply a per-token non-linear transformation. It changes features inside
        each token representation but does not mix information across tokens.

    SwiGLU parameters:
        gate_proj.weight: Tensor [Dff, D]
        up_proj.weight: Tensor [Dff, D]
        down_proj.weight: Tensor [D, Dff]

        PyTorch Linear stores weights as [out_features, in_features] and
        computes ``output = hidden_states @ weight.T``.

    Forward input:
        hidden_states: Tensor [B, S, D]

    Internal shapes:
        gate: Tensor [B, S, Dff]
        up: Tensor [B, S, Dff]
        activated: Tensor [B, S, Dff]

    Forward output:
        mlp_output: Tensor [B, S, D]

    Math:
        gate = silu(gate_proj(hidden_states))
        up = up_proj(hidden_states)
        activated = gate * up
        mlp_output = down_proj(activated)
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(hidden_states))  # [B, S, Dff]
        up = self.up_proj(hidden_states)  # [B, S, Dff]
        activated = gate * up  # [B, S, Dff]
        mlp_output = self.down_proj(activated)  # [B, S, D]
        return mlp_output


class DecoderBlock(nn.Module):
    """One decoder layer.

    Role:
        One Transformer block that performs:
            1. Pre-Norm
            2. causal self-attention
            3. residual add
            4. Pre-Norm
            5. FFN / MLP
            6. residual add

    Forward input:
        hidden_states: Tensor [B, S, D]
        attention_mask: optional additive Tensor broadcastable to [B, H, S, Skv + S]
        position_ids: optional LongTensor [B, S] or [S]
        past_key_value: optional tuple
            past_key: Tensor [B, Hkv, Skv, Dh]
            past_value: Tensor [B, Hkv, Skv, Dh]
        use_cache: bool

    Forward output:
        hidden_states: Tensor [B, S, D]
        present_key_value: optional tuple
            present_key: Tensor [B, Hkv, Skv + S, Dh]
            present_value: Tensor [B, Hkv, Skv + S, Dh]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.input_norm = RMSNorm(config)
        self.self_attn = CausalSelfAttention(config)
        self.post_attention_norm = RMSNorm(config)
        self.mlp = FeedForward(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: LayerKV | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerKV | None]:
        residual = hidden_states
        hidden_states = self.input_norm(hidden_states)
        attn_output, present_key_value = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = self.post_attention_norm(hidden_states)
        mlp_output = self.mlp(hidden_states)
        hidden_states = residual + mlp_output
        return hidden_states, present_key_value


class LMHead(nn.Module):
    """Language modeling head.

    Role:
        Map hidden states to vocabulary logits for next-token prediction.

    Parameters:
        linear.weight: Tensor [V, D]

        PyTorch Linear stores weights as [out_features, in_features] and
        computes ``logits = hidden_states @ weight.T``.

    Forward input:
        hidden_states: Tensor [B, S, D]

    Forward output:
        logits: Tensor [B, S, V]

    Training use:
        Compare logits [B, S, V] with target_ids [B, S].

    Inference use:
        next_token_logits = logits[:, -1, :] -> [B, V]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.linear = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.linear(hidden_states)  # [B, S, V]
        return logits


class DecoderOnlyTransformer(nn.Module):
    """Full decoder-only Transformer.

    Role:
        Autoregressive next-token model. It reads token ids and returns logits
        for predicting the next token at every position.

    Main structure:
        input_ids
          -> TokenEmbedding
          -> DecoderBlock x L, with RoPE applied inside attention
          -> Final RMSNorm
          -> LMHead
          -> logits

    Forward input:
        input_ids: LongTensor [B, S]
        attention_mask: optional additive Tensor broadcastable to [B, H, S, Skv + S]
        position_ids: optional LongTensor [B, S] or [S]
        past_key_values: optional list length L
            each item:
                past_key: Tensor [B, Hkv, Skv, Dh]
                past_value: Tensor [B, Hkv, Skv, Dh]
        use_cache: bool

    Forward output:
        logits: Tensor [B, S, V]
        present_key_values: optional list length L
            each item:
                present_key: Tensor [B, Hkv, Skv + S, Dh]
                present_value: Tensor [B, Hkv, Skv + S, Dh]

    Training I/O:
        tokens: [B, S + 1]
        input_ids = tokens[:, :-1] -> [B, S]
        target_ids = tokens[:, 1:]  -> [B, S]
        logits: [B, S, V]
        loss: scalar

    Prefill inference I/O:
        input_ids: [B, S]
        logits: [B, S, V]
        present_key_values: L * ([B, Hkv, S, Dh], [B, Hkv, S, Dh])

    Decode inference I/O:
        input_ids: [B, 1]
        past_key_values: L * ([B, Hkv, Skv, Dh], [B, Hkv, Skv, Dh])
        logits: [B, 1, V]
        next_token_logits = logits[:, -1, :] -> [B, V]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config)
        self.lm_head = LMHead(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[LayerKV | None] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[LayerKV] | None]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, S]")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids cannot be empty")

        batch_size, seq_length = input_ids.shape

        # Give every decoder layer exactly one cache slot so the layer loop can
        # treat prefill, decode, and no-cache forward uniformly.
        if past_key_values is None:
            past_key_values = [None] * len(self.layers)
        if len(past_key_values) != len(self.layers):
            raise ValueError("past_key_values length must match num_hidden_layers")

        # All layers must share the same cached sequence length; otherwise a
        # single position_ids tensor would not describe every layer correctly.
        past_length = 0
        if past_key_values and past_key_values[0] is not None:
            past_length = past_key_values[0][0].shape[2]
        for past_key_value in past_key_values:
            layer_past_length = 0 if past_key_value is None else past_key_value[0].shape[2]
            if layer_past_length != past_length:
                raise ValueError("all layers must have the same past sequence length")

        end_position = past_length + seq_length
        if end_position > self.config.max_position_embeddings:
            raise ValueError("sequence length exceeds max_position_embeddings")

        # RoPE is applied inside each attention block, so the full model only
        # needs to provide the token positions for the current chunk.
        if position_ids is None:
            position_ids = torch.arange(
                past_length,
                end_position,
                device=input_ids.device,
                dtype=torch.long,
            )
        else:
            if position_ids.ndim == 1:
                if position_ids.shape[0] != seq_length:
                    raise ValueError("1-D position_ids must have shape [S]")
            elif position_ids.ndim == 2:
                if position_ids.shape != (batch_size, seq_length):
                    raise ValueError("2-D position_ids must have shape [B, S]")
            else:
                raise ValueError("position_ids must have shape [S] or [B, S]")
            position_ids = position_ids.to(device=input_ids.device, dtype=torch.long)
            if torch.any(position_ids < 0):
                raise ValueError("position_ids must be non-negative")
            if torch.any(position_ids >= self.config.max_position_embeddings):
                raise ValueError("position_ids exceed max_position_embeddings")

        hidden_states = self.token_embedding(input_ids)

        # Each DecoderBlock consumes its own past K/V and optionally returns the
        # updated K/V for the same layer.
        present_key_values: list[LayerKV] = []
        for layer, past_key_value in zip(self.layers, past_key_values, strict=True):
            hidden_states, present_key_value = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
            )
            if use_cache:
                assert present_key_value is not None
                present_key_values.append(present_key_value)

        # Final decoder norm feeds the vocabulary projection.
        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits, present_key_values if use_cache else None


class NextTokenSelector:
    """Greedy next-token selector.

    Role:
        Convert model logits into a token id during generation by selecting
        the maximum-logit vocabulary entry at the last sequence position.

    Input:
        logits: Tensor [B, S, V]

    Output:
        next_token_id: LongTensor [B]
            ``argmax(logits[:, -1, :], dim=-1)``.
    """

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        next_token_logits = logits[:, -1, :]
        return next_token_logits.argmax(dim=-1)
