import torch
from torch import Tensor, nn

from mini_lm.config import ModelConfig
from mini_lm.linear import Linear


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    输入:
        x: [B, T, d_model]

    输出:
        [B, T, d_model]
    """

    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.gate_proj = Linear(
            in_features=config.d_model,
            out_features=config.d_ff,
        )

        self.up_proj = Linear(
            in_features=config.d_model,
            out_features=config.d_ff,
        )

        self.down_proj = Linear(
            in_features=config.d_ff,
            out_features=config.d_model,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        gate = self.gate_proj(x)
        value = self.up_proj(x)

        hidden = (
            torch.nn.functional.silu(gate)
            * value
        )

        output = self.down_proj(hidden)

        return output