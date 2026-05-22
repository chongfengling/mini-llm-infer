"""Decoder-only Transformer skeleton.

This file intentionally describes the model structure instead of implementing
the math. Each module declares its role, expected inputs, outputs, and tensor
shapes.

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

from dataclasses import dataclass

import torch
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

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        """Dh = D / H."""

        return self.hidden_size // self.num_attention_heads


class TokenEmbedding(nn.Module):
    """Token embedding layer.

    Role:
        Convert discrete token ids into continuous hidden vectors.

    Parameters:
        embedding_table: [V, D]

    Forward input:
        input_ids: LongTensor [B, S]
            Token ids produced by a tokenizer.

    Forward output:
        token_embeds: Tensor [B, S, D]
            Dense vector representation for every token.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        # Example real implementation:
        # self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TokenEmbedding is a structural skeleton.")


class PositionEmbedding(nn.Module):
    """Learned absolute position embedding.

    Role:
        Add explicit position information to token embeddings.

    Parameters:
        position_table: [max_position_embeddings, D]

    Forward input:
        token_embeds: Tensor [B, S, D]
            Output from TokenEmbedding.
        position_ids: LongTensor [B, S] or [S]
            Position index for each token.

    Forward output:
        hidden_states: Tensor [B, S, D]
            token_embeds + position_embeds.

    Note:
        Modern LLaMA/Qwen-style models commonly use RoPE instead of learned
        absolute position embedding. In that case, this module may be omitted,
        and position information is injected inside attention through Q/K.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        # Example real implementation:
        # self.embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)

    def forward(self, token_embeds: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("PositionEmbedding is a structural skeleton.")


class RMSNorm(nn.Module):
    """RMSNorm / normalization layer.

    Role:
        Normalize hidden states to stabilize training and inference.

    Parameters:
        weight: [D]

    Forward input:
        hidden_states: Tensor [B, S, D]

    Forward output:
        normalized_states: Tensor [B, S, D]

    Note:
        Decoder-only LLMs usually use Pre-Norm:
            x = x + Attention(RMSNorm(x))
            x = x + MLP(RMSNorm(x))
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        # Example real implementation:
        # self.weight = nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("RMSNorm is a structural skeleton.")


class QKVProjection(nn.Module):
    """Projection from hidden states to Q, K, and V.

    Role:
        Produce query, key, and value tensors used by self-attention.

    Parameters:
        q_proj: [D, H * Dh] == [D, D]
        k_proj: [D, Hkv * Dh]
        v_proj: [D, Hkv * Dh]

    Forward input:
        hidden_states: Tensor [B, S, D]

    Forward output:
        query: Tensor [B, H, S, Dh]
        key:   Tensor [B, Hkv, S, Dh]
        value: Tensor [B, Hkv, S, Dh]

    Note:
        If Hkv == H, this is normal multi-head attention.
        If Hkv < H, this is grouped-query attention or multi-query attention.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        # Example real implementation:
        # self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        # kv_size = config.num_key_value_heads * config.head_dim
        # self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=False)
        # self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError("QKVProjection is a structural skeleton.")


class RotaryPositionEmbedding(nn.Module):
    """RoPE applied to Q and K.

    Role:
        Inject relative position information into attention without adding a
        separate position embedding tensor to hidden states.

    Forward input:
        query: Tensor [B, H, S, Dh]
        key: Tensor [B, Hkv, S, Dh]
        position_ids: LongTensor [B, S] or [S]

    Forward output:
        query: Tensor [B, H, S, Dh]
        key: Tensor [B, Hkv, S, Dh]

    Note:
        RoPE is applied to Q/K, not V.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("RotaryPositionEmbedding is a structural skeleton.")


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
        Training usually does not use KV cache.
    """

    def forward(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        past_key_value: LayerKV | None = None,
    ) -> LayerKV:
        raise NotImplementedError("KVCache is a structural skeleton.")


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention.

    Role:
        Let each token aggregate information from itself and previous tokens.
        The causal mask prevents position i from attending to future positions.

    Submodules:
        qkv_proj: QKVProjection
        rope: optional RotaryPositionEmbedding
        kv_cache: optional KVCache during inference
        o_proj: output projection [D, D]

    Forward input:
        hidden_states: Tensor [B, S, D]
        attention_mask: optional Tensor [B, 1, S, Skv + S] or [1, 1, S, Skv + S]
        position_ids: optional LongTensor [B, S] or [S]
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
        self.config = config
        self.qkv_proj = QKVProjection(config)
        self.rope = RotaryPositionEmbedding(config)
        self.kv_cache = KVCache()
        # Example real implementation:
        # self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: LayerKV | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerKV | None]:
        raise NotImplementedError("CausalSelfAttention is a structural skeleton.")


class FeedForward(nn.Module):
    """Transformer MLP / FFN.

    Role:
        Apply a per-token non-linear transformation. It changes features inside
        each token representation but does not mix information across tokens.

    Common SwiGLU parameters:
        gate_proj: [D, Dff]
        up_proj: [D, Dff]
        down_proj: [Dff, D]

    Forward input:
        hidden_states: Tensor [B, S, D]

    Internal shapes:
        gate: Tensor [B, S, Dff]
        up: Tensor [B, S, Dff]
        activated: Tensor [B, S, Dff]

    Forward output:
        mlp_output: Tensor [B, S, D]
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        # Example real implementation:
        # self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("FeedForward is a structural skeleton.")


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
        attention_mask: optional Tensor [B, 1, S, Skv + S]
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
        raise NotImplementedError("DecoderBlock is a structural skeleton.")


class LMHead(nn.Module):
    """Language modeling head.

    Role:
        Map hidden states to vocabulary logits for next-token prediction.

    Parameters:
        lm_head_weight: [D, V] or [V, D]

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
        # Example real implementation:
        # self.linear = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("LMHead is a structural skeleton.")


class DecoderOnlyTransformer(nn.Module):
    """Full decoder-only Transformer.

    Role:
        Autoregressive next-token model. It reads token ids and returns logits
        for predicting the next token at every position.

    Main structure:
        input_ids
          -> TokenEmbedding
          -> optional PositionEmbedding, or RoPE inside attention
          -> DecoderBlock x L
          -> Final RMSNorm
          -> LMHead
          -> logits

    Forward input:
        input_ids: LongTensor [B, S]
        attention_mask: optional Tensor [B, 1, S, Skv + S]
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
        self.position_embedding = PositionEmbedding(config)
        self.layers = nn.ModuleList([DecoderBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config)
        self.lm_head = LMHead(config)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[LayerKV] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[LayerKV] | None]:
        raise NotImplementedError("DecoderOnlyTransformer is a structural skeleton.")


class NextTokenSelector:
    """Select the next token from logits.

    Role:
        Convert model logits into a token id during generation.

    Input:
        logits: Tensor [B, S, V]

    Output:
        next_token_logits: Tensor [B, V]
            Usually logits[:, -1, :].
        next_token_id: LongTensor [B]
            Produced by greedy decoding, top-k/top-p sampling, or another
            decoding strategy.
    """

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("NextTokenSelector is a structural skeleton.")
