import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError(
                "d_model must be positive"
            )

        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(d_model)
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                "Last dimension must equal d_model, "
                f"got {x.shape[-1]} and {self.d_model}"
            )

        input_dtype = x.dtype
        x_float = x.float()
        mean_square = x_float.pow(2).mean(
            dim=-1,
            keepdim=True,
        )
        normalized = x_float * torch.rsqrt(
            mean_square + self.eps
        )
        output = normalized * self.weight.float()
        return output.to(input_dtype)
