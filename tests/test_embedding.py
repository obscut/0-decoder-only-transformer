import torch

from mini_lm.embedding import Embedding


def test_embedding_output_shape() -> None:
    embedding = Embedding(
        num_embeddings=100,
        embedding_dim=32,
    )

    token_ids = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        dtype=torch.long,
    )

    output = embedding(token_ids)

    assert output.shape == (2, 3, 32)


def test_embedding_returns_correct_rows() -> None:
    embedding = Embedding(
        num_embeddings=10,
        embedding_dim=4,
    )

    token_ids = torch.tensor(
        [
            [1, 3],
        ],
        dtype=torch.long,
    )

    output = embedding(token_ids)

    torch.testing.assert_close(
        output[0, 0],
        embedding.weight[1],
    )

    torch.testing.assert_close(
        output[0, 1],
        embedding.weight[3],
    )


def test_same_token_has_same_embedding() -> None:
    embedding = Embedding(
        num_embeddings=10,
        embedding_dim=4,
    )

    token_ids = torch.tensor(
        [
            [2, 5, 2],
        ],
        dtype=torch.long,
    )

    output = embedding(token_ids)

    torch.testing.assert_close(
        output[0, 0],
        output[0, 2],
    )