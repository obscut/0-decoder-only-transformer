from torch import Tensor, nn

from mini_lm.attention import CausalSelfAttention
from mini_lm.config import ModelConfig
from mini_lm.ffn import SwiGLUFeedForward
from mini_lm.rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    """
    一个 Pre-Norm Transformer Block。

    结构:

        x = x + attention(norm1(x))
        x = x + ffn(norm2(x))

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

        self.attention_norm = RMSNorm(
            d_model=config.d_model,
            eps=config.rms_norm_eps,
        )

        self.attention = CausalSelfAttention(
            config
        )

        self.ffn_norm = RMSNorm(
            d_model=config.d_model,
            eps=config.rms_norm_eps,
        )

        self.ffn = SwiGLUFeedForward(
            config
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        # 第一条 residual connection
        x = (
            x
            + self.attention(
                self.attention_norm(x)
            )
        )

        # 第二条 residual connection
        x = (
            x
            + self.ffn(
                self.ffn_norm(x)
            )
        )

        return x