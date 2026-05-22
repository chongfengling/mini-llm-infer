from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from mini_llm_infer.reference.transformer import (
    SinusoidalPositionEncoding,
    TokenEmbedding,
    TransformerConfig,
)


def make_config(
    *,
    vocab_size: int = 32,
    hidden_size: int = 6,
    num_attention_heads: int = 2,
    max_position_embeddings: int = 12,
) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_attention_heads,
        max_position_embeddings=max_position_embeddings,
    )


def expected_sinusoidal(position_ids: torch.Tensor, hidden_size: int) -> torch.Tensor:
    max_position = int(position_ids.max().item()) + 1
    positions = torch.arange(max_position, dtype=torch.float32)
    div_term = torch.exp(
        torch.arange(0, hidden_size, 2, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / hidden_size)
    )

    table = torch.zeros(max_position, hidden_size, dtype=torch.float32)
    angles = torch.outer(positions, div_term)
    table[:, 0::2] = torch.sin(angles)
    table[:, 1::2] = torch.cos(angles[:, : table[:, 1::2].shape[1]])
    return F.embedding(position_ids, table)


def test_transformer_config_head_dim() -> None:
    config = make_config(hidden_size=64, num_attention_heads=4)

    assert config.head_dim == config.hidden_size // config.num_attention_heads
    assert config.head_dim == 16


def test_token_embedding_shapes_lookup_and_exact_values() -> None:
    config = make_config(vocab_size=7, hidden_size=4)
    embedding = TokenEmbedding(config)
    with torch.no_grad():
        embedding.embedding.weight.copy_(
            torch.arange(config.vocab_size * config.hidden_size, dtype=torch.float32).view(
                config.vocab_size,
                config.hidden_size,
            )
        )
    input_ids = torch.tensor([[0, 1, 6], [3, 4, 5]], dtype=torch.long)

    token_embeds = embedding(input_ids)

    assert embedding.embedding.weight.shape == (config.vocab_size, config.hidden_size)
    assert token_embeds.shape == (2, 3, config.hidden_size)
    assert token_embeds.dtype == embedding.embedding.weight.dtype
    expected = F.embedding(input_ids, embedding.embedding.weight)
    torch.testing.assert_close(token_embeds, expected, rtol=0, atol=0)


def test_token_embedding_backpropagates_to_selected_rows() -> None:
    config = make_config(vocab_size=5, hidden_size=3, num_attention_heads=1)
    embedding = TokenEmbedding(config)
    input_ids = torch.tensor([[1, 2, 1]], dtype=torch.long)

    loss = embedding(input_ids).sum()
    loss.backward()

    expected_grad = torch.zeros_like(embedding.embedding.weight)
    expected_grad[1] = 2.0
    expected_grad[2] = 1.0
    assert embedding.embedding.weight.grad is not None
    torch.testing.assert_close(embedding.embedding.weight.grad, expected_grad, rtol=0, atol=0)


def test_sinusoidal_position_encoding_matches_formula_for_batched_ids() -> None:
    config = make_config(hidden_size=6, num_attention_heads=2, max_position_embeddings=8)
    position_encoding = SinusoidalPositionEncoding(config)
    token_embeds = torch.zeros(2, 3, config.hidden_size)
    position_ids = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)

    hidden_states = position_encoding(token_embeds, position_ids)
    expected = expected_sinusoidal(position_ids, config.hidden_size)

    assert hidden_states.shape == (2, 3, config.hidden_size)
    torch.testing.assert_close(hidden_states, expected, rtol=1e-6, atol=1e-7)


def test_sinusoidal_position_encoding_adds_to_token_embeds_and_broadcasts_1d_ids() -> None:
    config = make_config(hidden_size=6, num_attention_heads=2, max_position_embeddings=8)
    position_encoding = SinusoidalPositionEncoding(config)
    token_embeds = torch.full((2, 3, config.hidden_size), 0.25, dtype=torch.float64)
    position_ids = torch.tensor([0, 2, 4], dtype=torch.long)

    hidden_states = position_encoding(token_embeds, position_ids)
    expected = token_embeds + expected_sinusoidal(position_ids, config.hidden_size).to(
        dtype=token_embeds.dtype,
    ).unsqueeze(0)

    assert hidden_states.dtype == token_embeds.dtype
    torch.testing.assert_close(hidden_states, expected, rtol=1e-6, atol=1e-7)


def test_sinusoidal_position_encoding_supports_odd_hidden_size() -> None:
    config = make_config(hidden_size=5, num_attention_heads=1, max_position_embeddings=6)
    position_encoding = SinusoidalPositionEncoding(config)
    token_embeds = torch.zeros(1, 4, config.hidden_size)
    position_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    hidden_states = position_encoding(token_embeds, position_ids)
    expected = expected_sinusoidal(position_ids, config.hidden_size).unsqueeze(0)

    assert hidden_states.shape == (1, 4, config.hidden_size)
    torch.testing.assert_close(hidden_states, expected, rtol=1e-6, atol=1e-7)
