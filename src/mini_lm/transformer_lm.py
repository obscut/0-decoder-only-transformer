from torch import Tensor, nn

from mini_lm.block import TransformerBlock
from mini_lm.config import ModelConfig
from mini_lm.embedding import Embedding
from mini_lm.linear import Linear
from mini_lm.rmsnorm import RMSNorm


class TransformerLM(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.config = config
        self.token_embeddings = Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(config)
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(
            d_model=config.d_model,
            eps=config.rms_norm_eps,
        )
        self.lm_head = Linear(
            in_features=config.d_model,
            out_features=config.vocab_size,
        )

    def forward(
        self,
        token_ids: Tensor,
    ) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence]"
            )

        sequence_length = token_ids.shape[1]
        if sequence_length > self.config.context_length:
            raise ValueError(
                "input sequence length exceeds context_length"
            )

        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.lm_head(x)
