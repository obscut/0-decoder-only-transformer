import torch

from mini_lm.block import TransformerBlock
from mini_lm.config import ModelConfig


def test_transformer_block_output_shape() -> None:
    config = ModelConfig(
        vocab_size=100,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    block = TransformerBlock(
        config
    )

    x = torch.randn(
        2,
        16,
        64,
    )

    output = block(x)

    assert output.shape == (
        2,
        16,
        64,
    )


def test_transformer_block_output_is_finite() -> None:
    config = ModelConfig(
        vocab_size=100,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    block = TransformerBlock(
        config
    )

    x = torch.randn(
        2,
        16,
        64,
    )

    output = block(x)

    assert torch.isfinite(
        output
    ).all()