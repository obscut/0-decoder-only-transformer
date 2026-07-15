import torch

from mini_lm.config import ModelConfig
from mini_lm.transformer_lm import TransformerLM


def test_transformer_lm_output_shape() -> None:
    config = ModelConfig(
        vocab_size=256,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    model = TransformerLM(config)

    token_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
        dtype=torch.long,
    )

    logits = model(token_ids)

    assert logits.shape == (
        2,
        16,
        256,
    )


def test_transformer_lm_output_is_finite() -> None:
    config = ModelConfig(
        vocab_size=256,
        context_length=32,
        d_model=64,
        num_layers=2,
        num_heads=4,
        d_ff=192,
    )

    model = TransformerLM(config)

    token_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 16),
        dtype=torch.long,
    )

    logits = model(token_ids)

    assert torch.isfinite(
        logits
    ).all()