import torch

from mini_lm.config import ModelConfig
from mini_lm.ffn import SwiGLUFeedForward


def test_ffn_output_shape() -> None:
    config = ModelConfig(
        vocab_size=100,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    ffn = SwiGLUFeedForward(config)

    x = torch.randn(
        2,
        16,
        64,
    )

    output = ffn(x)

    assert output.shape == (
        2,
        16,
        64,
    )


def test_ffn_output_is_finite() -> None:
    config = ModelConfig(
        vocab_size=100,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    ffn = SwiGLUFeedForward(config)

    x = torch.randn(
        2,
        16,
        64,
    )

    output = ffn(x)

    assert torch.isfinite(
        output
    ).all()