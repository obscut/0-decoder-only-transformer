import torch

from mini_lm.rmsnorm import RMSNorm


def test_rmsnorm_output_shape() -> None:
    norm = RMSNorm(
        d_model=8
    )

    x = torch.randn(
        2,
        4,
        8,
    )

    output = norm(x)

    assert output.shape == x.shape


def test_rmsnorm_output_is_finite() -> None:
    norm = RMSNorm(
        d_model=8
    )

    x = torch.randn(
        2,
        4,
        8,
    )

    output = norm(x)

    assert torch.isfinite(
        output
    ).all()


def test_rmsnorm_matches_manual_computation() -> None:
    eps = 1e-5

    norm = RMSNorm(
        d_model=4,
        eps=eps,
    )

    x = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0, 4.0]
            ]
        ]
    )

    output = norm(x)

    mean_square = (
        x.pow(2)
        .mean(
            dim=-1,
            keepdim=True,
        )
    )

    expected = (
        x
        / torch.sqrt(
            mean_square + eps
        )
    )

    torch.testing.assert_close(
        output,
        expected,
    )

def test_rmsnorm_normalizes_root_mean_square() -> None:
    norm = RMSNorm(
        d_model=8,
        eps=1e-8,
    )

    x = torch.randn(
        2,
        4,
        8,
    )

    output = norm(x)

    output_rms = torch.sqrt(
        output.pow(2).mean(
            dim=-1
        )
    )

    torch.testing.assert_close(
        output_rms,
        torch.ones_like(output_rms),
        rtol=1e-4,
        atol=1e-4,
    )