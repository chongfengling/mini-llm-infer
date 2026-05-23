from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from mini_llm_infer.reference.transformer import (
    CausalSelfAttention,
    DecoderBlock,
    DecoderOnlyTransformer,
    FeedForward,
    KVCache,
    LMHead,
    NextTokenSelector,
    QKVProjection,
    RMSNorm,
    RotaryPositionEmbedding,
    SinusoidalPositionEncoding,
    TokenEmbedding,
    TransformerConfig,
)


def make_config(
    *,
    vocab_size: int = 32,
    hidden_size: int = 6,
    intermediate_size: int = 16,
    num_attention_heads: int = 2,
    num_key_value_heads: int | None = None,
    max_position_embeddings: int = 12,
) -> TransformerConfig:
    return TransformerConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=(
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        ),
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


def expected_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hidden_states_fp32 = hidden_states.to(dtype=torch.float32)
    variance = hidden_states_fp32.pow(2).mean(dim=-1, keepdim=True)
    normalized = hidden_states_fp32 * torch.rsqrt(variance + eps)
    return normalized.to(dtype=hidden_states.dtype) * weight


def expected_rope(
    states: torch.Tensor,
    position_ids: torch.Tensor,
    theta: float,
) -> torch.Tensor:
    head_dim = states.shape[-1]
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=states.device) / head_dim)
    )
    angles = position_ids.to(device=states.device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    cos = torch.cos(angles).to(dtype=states.dtype)
    sin = torch.sin(angles).to(dtype=states.dtype)
    if position_ids.ndim == 1:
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


def test_transformer_config_head_dim() -> None:
    config = make_config(hidden_size=64, num_attention_heads=4)

    assert config.head_dim == config.hidden_size // config.num_attention_heads
    assert config.head_dim == 16


def test_transformer_config_rejects_invalid_attention_dimensions() -> None:
    with pytest.raises(ValueError, match="hidden_size must be divisible"):
        make_config(hidden_size=7, num_attention_heads=2)
    with pytest.raises(ValueError, match="num_attention_heads must be divisible"):
        make_config(hidden_size=8, num_attention_heads=2, num_key_value_heads=3)
    with pytest.raises(ValueError, match="vocab_size must be positive"):
        make_config(vocab_size=0)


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


def test_qkv_projection_matches_exact_values_and_gqa_layout() -> None:
    config = make_config(hidden_size=6, num_attention_heads=3, num_key_value_heads=1)
    qkv_projection = QKVProjection(config)
    hidden_states = torch.tensor(
        [
            [
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
            ],
            [
                [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                [110.0, 111.0, 112.0, 113.0, 114.0, 115.0],
                [120.0, 121.0, 122.0, 123.0, 124.0, 125.0],
            ],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        qkv_projection.q_proj.weight.copy_(torch.eye(config.hidden_size))
        qkv_projection.k_proj.weight.zero_()
        qkv_projection.k_proj.weight[0, 4] = 1.0
        qkv_projection.k_proj.weight[1, 5] = 1.0
        qkv_projection.v_proj.weight.zero_()
        qkv_projection.v_proj.weight[0, 1] = 1.0
        qkv_projection.v_proj.weight[1, 3] = -1.0

    query, key, value = qkv_projection(hidden_states)

    expected_query = hidden_states.view(
        2,
        3,
        config.num_attention_heads,
        config.head_dim,
    ).transpose(1, 2)
    expected_key = hidden_states[..., [4, 5]].view(
        2,
        3,
        config.num_key_value_heads,
        config.head_dim,
    ).transpose(1, 2)
    expected_value_linear = torch.stack((hidden_states[..., 1], -hidden_states[..., 3]), dim=-1)
    expected_value = expected_value_linear.view(
        2,
        3,
        config.num_key_value_heads,
        config.head_dim,
    ).transpose(1, 2)

    assert qkv_projection.q_proj.bias is None
    assert qkv_projection.k_proj.bias is None
    assert qkv_projection.v_proj.bias is None
    assert qkv_projection.q_proj.weight.shape == (config.hidden_size, config.hidden_size)
    assert qkv_projection.k_proj.weight.shape == (
        config.num_key_value_heads * config.head_dim,
        config.hidden_size,
    )
    assert qkv_projection.v_proj.weight.shape == qkv_projection.k_proj.weight.shape
    assert query.shape == (2, config.num_attention_heads, 3, config.head_dim)
    assert key.shape == (2, config.num_key_value_heads, 3, config.head_dim)
    assert value.shape == key.shape
    torch.testing.assert_close(query, expected_query, rtol=0, atol=0)
    torch.testing.assert_close(key, expected_key, rtol=0, atol=0)
    torch.testing.assert_close(value, expected_value, rtol=0, atol=0)


def test_rotary_position_embedding_matches_formula_for_batched_positions() -> None:
    config = make_config(hidden_size=8, num_attention_heads=2, num_key_value_heads=1)
    rope = RotaryPositionEmbedding(config)
    query = torch.arange(2 * 2 * 3 * config.head_dim, dtype=torch.float32).view(
        2,
        config.num_attention_heads,
        3,
        config.head_dim,
    )
    key = torch.arange(
        100.0,
        100.0 + 2 * config.num_key_value_heads * 3 * config.head_dim,
        dtype=torch.float32,
    ).view(2, config.num_key_value_heads, 3, config.head_dim)
    position_ids = torch.tensor([[0, 1, 3], [2, 4, 5]], dtype=torch.long)

    rotated_query, rotated_key = rope(query, key, position_ids)

    assert rotated_query.shape == query.shape
    assert rotated_key.shape == key.shape
    assert rotated_query.dtype == query.dtype
    assert rotated_key.dtype == key.dtype
    torch.testing.assert_close(
        rotated_query,
        expected_rope(query, position_ids, config.rope_theta),
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(
        rotated_key,
        expected_rope(key, position_ids, config.rope_theta),
        rtol=1e-6,
        atol=1e-6,
    )


def test_rotary_position_embedding_broadcasts_1d_positions_across_batch() -> None:
    config = make_config(hidden_size=8, num_attention_heads=2, num_key_value_heads=1)
    rope = RotaryPositionEmbedding(config)
    base_query = torch.tensor(
        [
            [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]],
            [[[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]],
        ],
        dtype=torch.float64,
    )
    query = torch.cat((base_query, base_query + 100.0), dim=1)
    key = base_query + 20.0
    position_ids = torch.tensor([0, 2], dtype=torch.long)

    rotated_query, rotated_key = rope(query, key, position_ids)

    assert rotated_query.dtype == torch.float64
    assert rotated_key.dtype == torch.float64
    torch.testing.assert_close(
        rotated_query,
        expected_rope(query, position_ids, config.rope_theta),
        rtol=1e-12,
        atol=1e-12,
    )
    torch.testing.assert_close(
        rotated_key,
        expected_rope(key, position_ids, config.rope_theta),
        rtol=1e-12,
        atol=1e-12,
    )


def test_rotary_position_embedding_rejects_odd_head_dim() -> None:
    config = make_config(hidden_size=6, num_attention_heads=2, num_key_value_heads=1)
    rope = RotaryPositionEmbedding(config)
    query = torch.zeros(1, config.num_attention_heads, 2, config.head_dim)
    key = torch.zeros(1, config.num_key_value_heads, 2, config.head_dim)
    position_ids = torch.tensor([0, 1], dtype=torch.long)

    with pytest.raises(ValueError, match="even head_dim"):
        rope(query, key, position_ids)


def test_kv_cache_returns_current_tensors_without_past() -> None:
    kv_cache = KVCache()
    key = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
    value = key + 1000.0

    present_key, present_value = kv_cache(key, value)

    assert present_key is key
    assert present_value is value


def test_kv_cache_appends_past_and_current_sequence_dim_exact_values() -> None:
    kv_cache = KVCache()
    past_key = torch.arange(1 * 2 * 3 * 4, dtype=torch.float32).view(1, 2, 3, 4)
    past_value = past_key + 100.0
    key = torch.arange(200.0, 200.0 + 1 * 2 * 2 * 4, dtype=torch.float32).view(1, 2, 2, 4)
    value = key + 100.0

    present_key, present_value = kv_cache(key, value, (past_key, past_value))

    assert present_key.shape == (1, 2, 5, 4)
    assert present_value.shape == present_key.shape
    torch.testing.assert_close(present_key, torch.cat((past_key, key), dim=2), rtol=0, atol=0)
    torch.testing.assert_close(
        present_value,
        torch.cat((past_value, value), dim=2),
        rtol=0,
        atol=0,
    )


def test_kv_cache_rejects_incompatible_shapes() -> None:
    kv_cache = KVCache()
    key = torch.zeros(1, 2, 1, 4)
    value = torch.zeros(1, 2, 2, 4)

    with pytest.raises(ValueError, match="same shape"):
        kv_cache(key, value)

    past_key = torch.zeros(1, 3, 2, 4)
    past_value = torch.zeros_like(past_key)
    value = torch.zeros_like(key)

    with pytest.raises(ValueError, match="share B, Hkv, and Dh"):
        kv_cache(key, value, (past_key, past_value))


def test_causal_self_attention_matches_reference_formula_with_gqa_and_mask() -> None:
    config = make_config(hidden_size=4, num_attention_heads=2, num_key_value_heads=1)
    attention = CausalSelfAttention(config)
    hidden_states = torch.tensor(
        [[[1.0, 0.5, -1.0, 2.0], [0.25, -0.5, 1.5, -1.0], [2.0, 1.0, 0.0, -0.5]]],
        dtype=torch.float32,
    )
    position_ids = torch.zeros(3, dtype=torch.long)
    attention_mask = torch.zeros(1, 1, 3, 3, dtype=torch.float32)
    attention_mask[..., 1, 0] = -10000.0

    with torch.no_grad():
        attention.qkv_proj.q_proj.weight.copy_(torch.eye(config.hidden_size))
        attention.qkv_proj.k_proj.weight.copy_(
            torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        )
        attention.qkv_proj.v_proj.weight.copy_(
            torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        )
        attention.o_proj.weight.copy_(torch.eye(config.hidden_size))

    attn_output, present_key_value = attention(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )

    query, key, value = attention.qkv_proj(hidden_states)
    query, key = attention.rope(query, key, position_ids)
    key = key.repeat_interleave(config.num_attention_heads // config.num_key_value_heads, dim=1)
    value = value.repeat_interleave(config.num_attention_heads // config.num_key_value_heads, dim=1)
    scores = torch.matmul(query, key.transpose(-1, -2)) / (config.head_dim**0.5)
    causal_mask = torch.arange(3)[None, :] > torch.arange(3)[:, None]
    scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)
    scores = scores + attention_mask
    probs = F.softmax(scores.float(), dim=-1).to(dtype=hidden_states.dtype)
    context = torch.matmul(probs, value).transpose(1, 2).contiguous().view(1, 3, config.hidden_size)
    expected = F.linear(context, attention.o_proj.weight)

    assert present_key_value is None
    assert attn_output.shape == hidden_states.shape
    torch.testing.assert_close(attn_output, expected, rtol=1e-6, atol=1e-6)


def test_causal_self_attention_decode_cache_matches_full_forward_last_token() -> None:
    torch.manual_seed(1234)
    config = make_config(hidden_size=8, num_attention_heads=2, num_key_value_heads=1)
    attention = CausalSelfAttention(config)
    prompt_states = torch.randn(1, 3, config.hidden_size)
    next_state = torch.randn(1, 1, config.hidden_size)

    _, cache = attention(prompt_states, use_cache=True)
    assert cache is not None
    decode_output, next_cache = attention(next_state, past_key_value=cache, use_cache=True)
    full_output, full_cache = attention(torch.cat((prompt_states, next_state), dim=1), use_cache=True)

    assert next_cache is not None
    assert full_cache is not None
    assert next_cache[0].shape == full_cache[0].shape == (
        1,
        config.num_key_value_heads,
        4,
        config.head_dim,
    )
    assert next_cache[1].shape == next_cache[0].shape
    torch.testing.assert_close(decode_output, full_output[:, -1:, :], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(next_cache[0], full_cache[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(next_cache[1], full_cache[1], rtol=1e-5, atol=1e-5)


def test_causal_self_attention_rejects_bad_attention_mask_shape() -> None:
    config = make_config(hidden_size=8, num_attention_heads=2, num_key_value_heads=1)
    attention = CausalSelfAttention(config)
    hidden_states = torch.randn(1, 3, config.hidden_size)

    with pytest.raises(ValueError, match="attention_mask must match"):
        attention(hidden_states, attention_mask=torch.zeros(1, 1, 3, 2))
    with pytest.raises(ValueError, match="head dimension"):
        attention(hidden_states, attention_mask=torch.zeros(1, 3, 3, 3))


def test_decoder_block_applies_pre_norm_residuals_and_forwards_cache_args() -> None:
    class AddOneNorm(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states + 1.0

    class SubtractHalfNorm(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states - 0.5

    class CapturingAttention(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen: dict[str, object] = {}
            self.present = (torch.tensor([1.0]), torch.tensor([2.0]))

        def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            self.seen = {
                "hidden_states": hidden_states,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "past_key_value": past_key_value,
                "use_cache": use_cache,
            }
            return hidden_states * 2.0, self.present

    class TripleMLP(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states * 3.0

    config = make_config(hidden_size=4, num_attention_heads=2)
    block = DecoderBlock(config)
    attention = CapturingAttention()
    block.input_norm = AddOneNorm()
    block.self_attn = attention
    block.post_attention_norm = SubtractHalfNorm()
    block.mlp = TripleMLP()
    hidden_states = torch.tensor([[[1.0, -2.0, 3.0, -4.0]]])
    attention_mask = torch.tensor([[[[0.0]]]])
    position_ids = torch.tensor([5])
    past_key_value = (torch.zeros(1, 2, 3, 2), torch.ones(1, 2, 3, 2))

    output, present_key_value = block(
        hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        use_cache=True,
    )

    input_normed = hidden_states + 1.0
    after_attention = hidden_states + input_normed * 2.0
    expected = after_attention + (after_attention - 0.5) * 3.0

    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert present_key_value is attention.present
    torch.testing.assert_close(attention.seen["hidden_states"], input_normed, rtol=0, atol=0)
    assert attention.seen["attention_mask"] is attention_mask
    assert attention.seen["position_ids"] is position_ids
    assert attention.seen["past_key_value"] is past_key_value
    assert attention.seen["use_cache"] is True


def test_decoder_only_transformer_wires_layers_final_norm_lm_head_and_cache() -> None:
    class CapturingLayer(torch.nn.Module):
        def __init__(self, offset: float) -> None:
            super().__init__()
            self.offset = offset
            self.seen: dict[str, object] = {}
            self.present = (torch.full((1, 1), offset), torch.full((1, 1), -offset))

        def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
            use_cache: bool = False,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            self.seen = {
                "hidden_states": hidden_states,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "past_key_value": past_key_value,
                "use_cache": use_cache,
            }
            return hidden_states + self.offset, self.present

    class DoubleNorm(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states * 2.0

    class SumHead(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return hidden_states.sum(dim=-1, keepdim=True)

    config = make_config(vocab_size=6, hidden_size=3, num_attention_heads=1, max_position_embeddings=8)
    model = DecoderOnlyTransformer(config)
    layer0 = CapturingLayer(1.0)
    layer1 = CapturingLayer(2.0)
    model.layers = torch.nn.ModuleList([layer0, layer1])
    model.final_norm = DoubleNorm()
    model.lm_head = SumHead()
    with torch.no_grad():
        model.token_embedding.embedding.weight.copy_(
            torch.arange(config.vocab_size * config.hidden_size, dtype=torch.float32).view(
                config.vocab_size,
                config.hidden_size,
            )
        )
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)
    attention_mask = torch.zeros(1, 1, 2, 5)
    past_key_values = [
        (torch.zeros(1, 1, 3, 3), torch.ones(1, 1, 3, 3)),
        (torch.full((1, 1, 3, 3), 2.0), torch.full((1, 1, 3, 3), 3.0)),
    ]

    logits, present_key_values = model(
        input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )

    embeds = F.embedding(input_ids, model.token_embedding.embedding.weight)
    expected_hidden = (embeds + 1.0 + 2.0) * 2.0
    expected_logits = expected_hidden.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    assert present_key_values == [layer0.present, layer1.present]
    torch.testing.assert_close(layer0.seen["hidden_states"], embeds, rtol=0, atol=0)
    torch.testing.assert_close(layer1.seen["hidden_states"], embeds + 1.0, rtol=0, atol=0)
    assert layer0.seen["attention_mask"] is attention_mask
    assert layer1.seen["attention_mask"] is attention_mask
    torch.testing.assert_close(layer0.seen["position_ids"], torch.tensor([3, 4]), rtol=0, atol=0)
    torch.testing.assert_close(layer1.seen["position_ids"], torch.tensor([3, 4]), rtol=0, atol=0)
    assert layer0.seen["past_key_value"] is past_key_values[0]
    assert layer1.seen["past_key_value"] is past_key_values[1]
    assert layer0.seen["use_cache"] is True
    assert layer1.seen["use_cache"] is True


def test_decoder_only_transformer_returns_no_cache_when_disabled_and_validates_inputs() -> None:
    config = make_config(vocab_size=6, hidden_size=4, num_attention_heads=2, max_position_embeddings=4)
    model = DecoderOnlyTransformer(config)
    input_ids = torch.tensor([[1, 2]], dtype=torch.long)

    logits, present_key_values = model(input_ids, use_cache=False)

    assert logits.shape == (1, 2, config.vocab_size)
    assert present_key_values is None
    with pytest.raises(ValueError, match="input_ids must have shape"):
        model(torch.tensor([1, 2], dtype=torch.long))
    with pytest.raises(ValueError, match="cannot be empty"):
        model(torch.empty(1, 0, dtype=torch.long))
    with pytest.raises(ValueError, match="past_key_values length"):
        model(input_ids, past_key_values=[])
    with pytest.raises(ValueError, match="exceed max_position_embeddings"):
        model(input_ids, position_ids=torch.tensor([0, 4]))


def test_decoder_only_transformer_decode_cache_matches_full_forward_last_token() -> None:
    torch.manual_seed(4321)
    config = make_config(
        vocab_size=11,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=8,
    )
    model = DecoderOnlyTransformer(config)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    next_id = torch.tensor([[4]], dtype=torch.long)

    _, cache = model(prompt, use_cache=True)
    assert cache is not None
    decode_logits, next_cache = model(next_id, past_key_values=cache, use_cache=True)
    full_logits, _ = model(torch.cat((prompt, next_id), dim=1), use_cache=False)

    assert next_cache is not None
    assert len(next_cache) == config.num_hidden_layers
    torch.testing.assert_close(decode_logits, full_logits[:, -1:, :], rtol=1e-5, atol=1e-5)


def test_decoder_only_transformer_backpropagates_next_token_loss() -> None:
    torch.manual_seed(8765)
    config = make_config(
        vocab_size=13,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=8,
    )
    model = DecoderOnlyTransformer(config)
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    input_ids = tokens[:, :-1]
    target_ids = tokens[:, 1:]

    logits, cache = model(input_ids, use_cache=False)
    loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), target_ids.reshape(-1))
    loss.backward()

    assert cache is None
    assert torch.isfinite(loss)
    assert model.token_embedding.embedding.weight.grad is not None
    assert torch.isfinite(model.token_embedding.embedding.weight.grad).all()
    assert model.lm_head.linear.weight.grad is not None
    assert torch.isfinite(model.lm_head.linear.weight.grad).all()


def test_feed_forward_matches_swiglu_reference_formula() -> None:
    config = make_config(hidden_size=3, intermediate_size=4, num_attention_heads=1)
    feed_forward = FeedForward(config)
    hidden_states = torch.tensor(
        [
            [[-1.0, 0.5, 2.0], [3.0, -0.5, 1.0]],
            [[0.25, -2.0, 1.5], [2.0, 1.0, -1.0]],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        feed_forward.gate_proj.weight.copy_(
            torch.tensor(
                [
                    [1.0, -1.0, 0.5],
                    [0.0, 2.0, -0.5],
                    [-1.5, 0.0, 1.0],
                    [0.25, -0.75, 1.25],
                ],
                dtype=torch.float32,
            )
        )
        feed_forward.up_proj.weight.copy_(
            torch.tensor(
                [
                    [0.5, 1.0, -1.0],
                    [-1.0, 0.25, 0.75],
                    [1.5, -0.5, 0.0],
                    [0.0, 1.25, -0.25],
                ],
                dtype=torch.float32,
            )
        )
        feed_forward.down_proj.weight.copy_(
            torch.tensor(
                [
                    [1.0, -0.5, 0.25, 0.0],
                    [0.0, 0.75, -1.0, 0.5],
                    [-0.25, 0.0, 0.5, 1.0],
                ],
                dtype=torch.float32,
            )
        )

    mlp_output = feed_forward(hidden_states)

    gate = F.silu(F.linear(hidden_states, feed_forward.gate_proj.weight))
    up = F.linear(hidden_states, feed_forward.up_proj.weight)
    expected = F.linear(gate * up, feed_forward.down_proj.weight)

    assert feed_forward.gate_proj.bias is None
    assert feed_forward.up_proj.bias is None
    assert feed_forward.down_proj.bias is None
    assert feed_forward.gate_proj.weight.shape == (
        config.intermediate_size,
        config.hidden_size,
    )
    assert feed_forward.up_proj.weight.shape == feed_forward.gate_proj.weight.shape
    assert feed_forward.down_proj.weight.shape == (
        config.hidden_size,
        config.intermediate_size,
    )
    assert mlp_output.shape == hidden_states.shape
    torch.testing.assert_close(mlp_output, expected, rtol=0, atol=0)


def test_lm_head_matches_linear_projection_exact_values() -> None:
    config = make_config(vocab_size=5, hidden_size=3, num_attention_heads=1)
    lm_head = LMHead(config)
    hidden_states = torch.tensor(
        [
            [[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]],
            [[-1.0, 0.25, 2.0], [4.0, -0.5, 1.5]],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        lm_head.linear.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, -1.0],
                    [0.5, -0.5, 0.25],
                    [-1.0, 2.0, 0.0],
                    [0.0, 1.5, -0.5],
                    [2.0, -1.0, 1.0],
                ],
                dtype=torch.float32,
            )
        )

    logits = lm_head(hidden_states)
    expected = F.linear(hidden_states, lm_head.linear.weight)

    assert lm_head.linear.bias is None
    assert lm_head.linear.weight.shape == (config.vocab_size, config.hidden_size)
    assert logits.shape == (2, 2, config.vocab_size)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_next_token_selector_returns_last_position_greedy_ids() -> None:
    selector = NextTokenSelector()
    logits = torch.tensor(
        [
            [[100.0, 0.0, 0.0, 0.0], [0.1, 2.0, 0.3, 1.0]],
            [[0.0, 50.0, 0.0, 0.0], [-1.0, -2.0, 5.0, 4.0]],
        ],
        dtype=torch.float32,
    )

    next_token_ids = selector(logits)

    assert next_token_ids.shape == (2,)
    assert next_token_ids.dtype == torch.long
    torch.testing.assert_close(next_token_ids, torch.tensor([1, 2], dtype=torch.long))


def test_rms_norm_matches_reference_formula_and_scales_channels() -> None:
    config = make_config(hidden_size=4, num_attention_heads=2)
    rms_norm = RMSNorm(config)
    hidden_states = torch.tensor(
        [[[1.0, -2.0, 3.0, -4.0], [0.25, -0.5, 1.0, -2.0]]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        rms_norm.weight.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))

    normalized_states = rms_norm(hidden_states)
    expected = expected_rms_norm(hidden_states, rms_norm.weight, config.rms_norm_eps)

    assert normalized_states.shape == hidden_states.shape
    torch.testing.assert_close(normalized_states, expected, rtol=1e-6, atol=1e-7)


def test_rms_norm_accumulates_statistics_in_float32_for_half_precision() -> None:
    config = make_config(hidden_size=4, num_attention_heads=2)
    rms_norm = RMSNorm(config).to(dtype=torch.float16)
    hidden_states = torch.tensor(
        [[[256.0, -256.0, 128.0, -128.0], [512.0, -256.0, 64.0, -32.0]]],
        dtype=torch.float16,
    )
    with torch.no_grad():
        rms_norm.weight.copy_(torch.tensor([1.0, 0.5, 2.0, -1.0], dtype=torch.float16))

    naive_variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
    normalized_states = rms_norm(hidden_states)
    expected = expected_rms_norm(hidden_states, rms_norm.weight, config.rms_norm_eps)

    assert torch.isinf(naive_variance).any()
    assert normalized_states.dtype == torch.float16
    assert torch.isfinite(normalized_states).all()
    torch.testing.assert_close(normalized_states, expected, rtol=0, atol=0)


def test_rms_norm_preserves_input_dtype_when_weight_is_float32() -> None:
    config = make_config(hidden_size=4, num_attention_heads=2)
    rms_norm = RMSNorm(config)
    hidden_states = torch.tensor([[[1.0, -2.0, 3.0, -4.0]]], dtype=torch.float16)

    normalized_states = rms_norm(hidden_states)

    assert rms_norm.weight.dtype == torch.float32
    assert normalized_states.dtype == hidden_states.dtype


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
