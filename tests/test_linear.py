import torch

from mini_lm.linear import Linear


def test_linear_output_shape_2d() -> None:
    linear = Linear(
        in_features=4,
        out_features=8,
    )

    x = torch.randn(3, 4)

    output = linear(x)

    assert output.shape == (3, 8)


def test_linear_output_shape_3d() -> None:
    linear = Linear(
        in_features=4,
        out_features=8,
    )

    x = torch.randn(
        2,
        5,
        4,
    )

    output = linear(x)

    assert output.shape == (
        2,
        5,
        8,
    )


def test_linear_matches_manual_matrix_multiplication() -> None:
    linear = Linear(
        in_features=2,
        out_features=3,
    )

    with torch.no_grad():
        linear.weight.copy_(
            torch.tensor(
                [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                ]
            )
        )

    x = torch.tensor(
        [
            [10.0, 20.0],
        ]
    )

    output = linear(x)

    expected = torch.tensor(
        [
            [
                50.0,
                110.0,
                170.0,
            ]
        ]
    )

    torch.testing.assert_close(
        output,
        expected,
    )