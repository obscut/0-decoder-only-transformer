import torch
from torch import Tensor, nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_sequence_length: int,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()

        if head_dim <= 0:
            raise ValueError("head_dim must be positive")
        if head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE"
            )
        if max_sequence_length <= 0:
            raise ValueError(
                "max_sequence_length must be positive"
            )

        self.head_dim = head_dim
        self.max_sequence_length = max_sequence_length

        dimension_indices = torch.arange(
            0,
            head_dim,
            2,
            dtype=torch.float32,
        )
        inverse_frequencies = theta ** (
            -dimension_indices / head_dim
        )
        positions = torch.arange(
            max_sequence_length,
            dtype=torch.float32,
        )
        angles = torch.outer(
            positions,
            inverse_frequencies,
        )

        self.register_buffer(
            "cos_cached",
            angles.cos(),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            angles.sin(),
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected last dimension {self.head_dim}, "
                f"but got {x.shape[-1]}"
            )

        sequence_length = x.shape[-2]
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                "sequence length exceeds "
                "max_sequence_length"
            )

        cos = self.cos_cached[:sequence_length].to(
            device=x.device,
            dtype=x.dtype,
        )
        sin = self.sin_cached[:sequence_length].to(
            device=x.device,
            dtype=x.dtype,
        )

        while cos.ndim < x.ndim - 1:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_even * sin + x_odd * cos

        rotated = torch.stack(
            (rotated_even, rotated_odd),
            dim=-1,
        )
        return rotated.flatten(start_dim=-2)
