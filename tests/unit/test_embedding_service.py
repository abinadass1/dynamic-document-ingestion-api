
import numpy as np
import pytest

from app.embeddings import embedding_service


class FakeEmbeddingModel:
    """Lightweight model for testing the embedding service."""

    def encode(
        self,
        texts,
        batch_size,
        max_length,
        return_dense,
        return_sparse,
        return_colbert_vecs,
    ):
        dense_vectors = np.ones(
            (len(texts), embedding_service.EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

        sparse_vectors = [
            {101: 0.75, 202: 0.50}
            for _ in texts
        ]

        return {
            "dense_vecs": dense_vectors,
            "lexical_weights": sparse_vectors,
        }


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeEmbeddingModel()

    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda: model,
    )

    return model


def test_generate_embedding_bundle(fake_model):
    texts = [
        "Artificial intelligence",
        "செயற்கை நுண்ணறிவு",
    ]

    result = embedding_service.generate_embedding_bundle(texts)

    assert len(result["dense"]) == 2
    assert len(result["sparse"]) == 2

    assert len(result["dense"][0]) == 1024
    assert result["sparse"][0] == {101: 0.75, 202: 0.50}

    for vector in result["dense"]:
        assert np.isclose(np.linalg.norm(vector), 1.0)


def test_generate_embeddings_returns_dense_vectors(fake_model):
    result = embedding_service.generate_embeddings(
        ["Document processing"]
    )

    assert len(result) == 1
    assert len(result[0]) == 1024


def test_empty_input_returns_empty_bundle():
    result = embedding_service.generate_embedding_bundle([])

    assert result == {
        "dense": [],
        "sparse": [],
    }


def test_single_string_is_rejected():
    with pytest.raises(TypeError):
        embedding_service.generate_embeddings("This is not a list")


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings([""])


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(
            ["Test text"],
            batch_size=0,
        )


def test_invalid_max_length_is_rejected():
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings(
            ["Test text"],
            max_length=9000,
        )


def test_non_string_input_is_rejected():
    with pytest.raises(TypeError):
        embedding_service.generate_embeddings(
            ["Valid text", 123]
        )
