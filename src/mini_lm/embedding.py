import torch
from torch import Tensor, nn


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()

        if num_embeddings <= 0:
            raise ValueError(
                "num_embeddings must be positive"
            )
        if embedding_dim <= 0:
            raise ValueError(
                "embedding_dim must be positive"
            )

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(
                num_embeddings,
                embedding_dim,
            )
        )
        nn.init.normal_(
            self.weight,
            mean=0.0,
            std=embedding_dim**-0.5,
        )

    def forward(
        self,
        token_ids: Tensor,
    ) -> Tensor:
        if token_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(
                "token_ids must contain integer indices"
            )

        return self.weight[token_ids]
