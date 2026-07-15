import torch

from mini_lm.rope import RotaryPositionalEmbedding


def test_rope_preserves_shape() -> None:
    rope = RotaryPositionalEmbedding(
        head_dim=8,
        max_sequence_length=32,
    )

    x = torch.randn(
        2,
        4,
        16,
        8,
    )

    output = rope(x)

    assert output.shape == x.shape


def test_rope_output_is_finite() -> None:
    rope = RotaryPositionalEmbedding(
        head_dim=8,
        max_sequence_length=32,
    )

    x = torch.randn(
        2,
        4,
        16,
        8,
    )

    output = rope(x)

    assert torch.isfinite(output).all()


def test_position_zero_is_unchanged() -> None:
    rope = RotaryPositionalEmbedding(
        head_dim=8,
        max_sequence_length=32,
    )

    x = torch.randn(
        2,
        4,
        16,
        8,
    )

    output = rope(x)

    torch.testing.assert_close(
        output[..., 0, :],
        x[..., 0, :],
    )


def test_rope_rejects_odd_head_dim() -> None:
    try:
        RotaryPositionalEmbedding(
            head_dim=7,
            max_sequence_length=32,
        )
    except ValueError:
        return

    raise AssertionError(
        "Expected ValueError for odd head_dim"
    )