import math

import torch
from torch import Tensor, nn


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
    ) -> None:
        super().__init__()

        if in_features <= 0:
            raise ValueError(
                "in_features must be positive"
            )
        if out_features <= 0:
            raise ValueError(
                "out_features must be positive"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features,
            )
        )

        std = math.sqrt(
            2.0 / (in_features + out_features)
        )
        nn.init.trunc_normal_(
            self.weight,
            mean=0.0,
            std=std,
            a=-3.0 * std,
            b=3.0 * std,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                "Expected last dimension to match "
                f"in_features={self.in_features}, "
                f"but got x.shape={tuple(x.shape)}"
            )

        return x @ self.weight.transpose(-1, -2)
