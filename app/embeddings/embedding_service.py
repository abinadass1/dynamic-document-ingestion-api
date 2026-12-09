
from functools import lru_cache
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
from FlagEmbedding import BGEM3FlagModel


# BGE-M3 supports multilingual dense and sparse embeddings.
MODEL_NAME = "BAAI/bge-m3"

# BGE-M3 dense vector size.
EMBEDDING_DIMENSION = 1024

# Conservative defaults for CPU-based processing.
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_LENGTH = 1024

# BGE-M3 supports up to 8192 tokens.
MAX_SUPPORTED_LENGTH = 8192


class EmbeddingBundle(TypedDict):
    dense: list[list[float]]
    sparse: list[dict[int, float]]


@lru_cache(maxsize=1)
def get_embedding_model() -> BGEM3FlagModel:
    """
    Load BGE-M3 once and reuse the model.
    """
    return BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=False,
    )


def _validate_inputs(
    texts: Sequence[str],
    batch_size: int,
    max_length: int,
) -> None:
    """
    Validate embedding input before loading or calling the model.
    """
    if isinstance(texts, (str, bytes)):
        raise TypeError(
            "texts must be a sequence of strings, not a single string"
        )

    if not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    if not isinstance(max_length, int) or isinstance(max_length, bool):
        raise TypeError("max_length must be an integer")

    if not 1 <= max_length <= MAX_SUPPORTED_LENGTH:
        raise ValueError(
            f"max_length must be between 1 and {MAX_SUPPORTED_LENGTH}"
        )

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"Text at index {index} must be a string")

        if not text.strip():
            raise ValueError(f"Text at index {index} cannot be empty")


def generate_embedding_bundle(
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> EmbeddingBundle:
    """
    Generate BGE-M3 dense and learned sparse embeddings.

    Returns:
        {
            "dense": [
                [1024-dimensional vector],
                ...
            ],
            "sparse": [
                {token_id: weight},
                ...
            ]
        }
    """
    _validate_inputs(texts, batch_size, max_length)

    if not texts:
        return {
            "dense": [],
            "sparse": [],
        }

    model = get_embedding_model()

    result = model.encode(
        list(texts),
        batch_size=batch_size,
        max_length=max_length,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    # Validate and normalize dense vectors.
    dense_array = np.asarray(result["dense_vecs"], dtype=np.float32)

    expected_shape = (len(texts), EMBEDDING_DIMENSION)

    if dense_array.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected dense embedding shape: {dense_array.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(dense_array).all():
        raise RuntimeError("Dense embeddings contain invalid values")

    norms = np.linalg.norm(dense_array, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise RuntimeError("A dense embedding has zero magnitude")

    dense_array = dense_array / norms

    # Convert sparse token weights into integer token IDs and float weights.
    sparse_outputs = result["lexical_weights"]

    if len(sparse_outputs) != len(texts):
        raise RuntimeError("Unexpected number of sparse embeddings")

    sparse_vectors: list[dict[int, float]] = []

    for vector in sparse_outputs:
        if not isinstance(vector, dict):
            raise RuntimeError("Invalid sparse embedding format")

        converted_vector: dict[int, float] = {}

        for token_id, weight in vector.items():
            index = int(token_id)
            value = float(weight)

            if not np.isfinite(value):
                raise RuntimeError("Sparse embedding contains invalid values")

            converted_vector[index] = value

        sparse_vectors.append(converted_vector)

    return {
        "dense": dense_array.astype(float).tolist(),
        "sparse": sparse_vectors,
    }


def generate_embeddings(
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> list[list[float]]:
    """
    Generate normalized dense embeddings.

    This function preserves the simple interface used by the
    previous embedding service.
    """
    bundle = generate_embedding_bundle(
        texts=texts,
        batch_size=batch_size,
        max_length=max_length,
    )

    return bundle["dense"]
