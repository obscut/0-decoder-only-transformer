import math

import torch
from torch import Tensor, nn

from mini_lm.config import ModelConfig
from mini_lm.linear import Linear
from mini_lm.rope import RotaryPositionalEmbedding


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(
            "query and key must have the same head dimension"
        )
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(
            "key and value must have the same sequence length"
        )

    head_dim = query.shape[-1]
    scores = query @ key.transpose(-1, -2)
    scores = scores / math.sqrt(head_dim)

    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError(
                "mask must be a boolean tensor"
            )
        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

    attention_weights = torch.softmax(
        scores.float(),
        dim=-1,
    ).to(query.dtype)
    return attention_weights @ value


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.context_length = config.context_length
        self.head_dim = (
            config.d_model // config.num_heads
        )

        self.q_proj = Linear(
            config.d_model,
            config.d_model,
        )
        self.k_proj = Linear(
            config.d_model,
            config.d_model,
        )
        self.v_proj = Linear(
            config.d_model,
            config.d_model,
        )
        self.output_proj = Linear(
            config.d_model,
            config.d_model,
        )

        self.rope = RotaryPositionalEmbedding(
            head_dim=self.head_dim,
            max_sequence_length=config.context_length,
            theta=config.rope_theta,
        )

        causal_mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool,
            )
        )
        self.register_buffer(
            "causal_mask",
            causal_mask.unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _split_heads(
        self,
        x: Tensor,
    ) -> Tensor:
        batch_size, sequence_length, _ = x.shape
        x = x.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        )
        return x.transpose(1, 2)

    def _merge_heads(
        self,
        x: Tensor,
    ) -> Tensor:
        batch_size, _, sequence_length, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(
            batch_size,
            sequence_length,
            self.d_model,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.ndim != 3:
            raise ValueError(
                "x must have shape [batch, sequence, d_model]"
            )
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected d_model={self.d_model}, got {x.shape[-1]}"
            )

        sequence_length = x.shape[1]
        if sequence_length > self.context_length:
            raise ValueError(
                "sequence length exceeds context_length"
            )

        query = self._split_heads(self.q_proj(x))
        key = self._split_heads(self.k_proj(x))
        value = self._split_heads(self.v_proj(x))

        query = self.rope(query)
        key = self.rope(key)

        mask = self.causal_mask[
            :,
            :,
            :sequence_length,
            :sequence_length,
        ]
        attention_output = scaled_dot_product_attention(
            query=query,
            key=key,
            value=value,
            mask=mask,
        )

        attention_output = self._merge_heads(
            attention_output
        )
        return self.output_proj(attention_output)
