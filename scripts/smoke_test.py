import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_lm.config import ModelConfig
from mini_lm.transformer_lm import TransformerLM


def main() -> None:
    config = ModelConfig(
        vocab_size=128,
        context_length=16,
        d_model=32,
        num_heads=4,
        num_layers=2,
        d_ff=96,
    )
    model = TransformerLM(config)

    token_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(1, 12),
        dtype=torch.long,
    )
    logits = model(token_ids)

    assert logits.shape == (1, 12, 128)
    assert torch.isfinite(logits).all()
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
