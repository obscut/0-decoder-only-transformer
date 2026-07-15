import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_lm.config import ModelConfig
from mini_lm.transformer_lm import TransformerLM


def main() -> None:
    config = ModelConfig()
    model = TransformerLM(config)

    token_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(2, 8),
        dtype=torch.long,
    )
    logits = model(token_ids)
    print(
        "Forward pass ok:",
        tuple(logits.shape),
    )


if __name__ == "__main__":
    main()
