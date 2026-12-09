
from collections import defaultdict
from typing import Any

from qdrant_client import models

from app.embeddings.embedding_service import generate_embedding_bundle
from app.vectorstore.qdrant_service import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ensure_collection,
    get_qdrant_client,
)


DEFAULT_SEARCH_LIMIT = 10
DEFAULT_RRF_K = 60


def _validate_search_inputs(
    query: str,
    limit: int,
    rrf_k: int,
) -> None:
    """Validate hybrid search parameters."""

    if not isinstance(query, str):
        raise TypeError("query must be a string")

    if not query.strip():
        raise ValueError("query cannot be empty")

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError("limit must be an integer")

    if limit <= 0:
        raise ValueError("limit must be greater than zero")

    if not isinstance(rrf_k, int) or isinstance(rrf_k, bool):
        raise TypeError("rrf_k must be an integer")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero")


def reciprocal_rank_fusion(
    dense_results: list,
    sparse_results: list,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """
    Combine dense and sparse search rankings using RRF.

    RRF formula:

        score = sum(1 / (rrf_k + rank))

    A document appearing high in both rankings receives a
    stronger combined score.
    """

    if not isinstance(rrf_k, int) or isinstance(rrf_k, bool):
        raise TypeError("rrf_k must be an integer")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero")

    fused = {}

    result_lists = [
        ("dense", dense_results),
        ("sparse", sparse_results),
    ]

    for search_type, results in result_lists:

        for rank, point in enumerate(results, start=1):

            point_id = str(point.id)

            if point_id not in fused:
                fused[point_id] = {
                    "point_id": point_id,
                    "score": 0.0,
                    "dense_score": None,
                    "sparse_score": None,
                    "payload": point.payload or {},
                }

            fused[point_id]["score"] += (
                1.0 / (rrf_k + rank)
            )

            fused[point_id][f"{search_type}_score"] = float(
                point.score
            )

    return sorted(
        fused.values(),
        key=lambda item: item["score"],
        reverse=True,
    )


def hybrid_search(
    query: str,
    limit: int = DEFAULT_SEARCH_LIMIT,
    rrf_k: int = DEFAULT_RRF_K,
    document_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Search Qdrant using BGE-M3 dense and sparse embeddings.

    Search process:
        1. Generate query embeddings.
        2. Perform dense vector search.
        3. Perform sparse vector search.
        4. Combine rankings using Reciprocal Rank Fusion.
        5. Return the highest-ranked chunks.

    Args:
        query: User's natural-language question.
        limit: Maximum number of results to return.
        rrf_k: RRF ranking constant.
        document_id: Optional document ID filter.

    Returns:
        Ranked document chunks with payload and relevance scores.
    """

    _validate_search_inputs(
        query=query,
        limit=limit,
        rrf_k=rrf_k,
    )

    if document_id is not None:
        if not isinstance(document_id, str):
            raise TypeError("document_id must be a string or None")

        if not document_id.strip():
            raise ValueError("document_id cannot be empty")

    collection_name = ensure_collection()
    client = get_qdrant_client()

    # Step 1: Generate dense and sparse query embeddings.
    embedding_bundle = generate_embedding_bundle(
        [query],
        batch_size=1,
    )

    dense_vectors = embedding_bundle["dense"]
    sparse_vectors = embedding_bundle["sparse"]

    if len(dense_vectors) != 1 or len(sparse_vectors) != 1:
        raise RuntimeError(
            "Query embedding generation returned an unexpected result"
        )

    dense_vector = dense_vectors[0]
    sparse_weights = sparse_vectors[0]

    if not dense_vector:
        raise RuntimeError("Dense query embedding is empty")

    if not sparse_weights:
        raise RuntimeError("Sparse query embedding is empty")

    # BGE-M3 sparse token IDs must be sorted for Qdrant.
    sparse_indices = sorted(
        int(token_id) for token_id in sparse_weights
    )

    sparse_values = [
        float(sparse_weights[token_id])
        for token_id in sparse_indices
    ]

    sparse_vector = models.SparseVector(
        indices=sparse_indices,
        values=sparse_values,
    )

    # Step 2: Build optional document metadata filter.
    query_filter = None

    if document_id is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    # Step 3: Dense semantic retrieval.
    dense_response = client.query_points(
        collection_name=collection_name,
        query=dense_vector,
        using=DENSE_VECTOR_NAME,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    dense_results = dense_response.points

    # Step 4: Sparse lexical retrieval.
    sparse_response = client.query_points(
        collection_name=collection_name,
        query=sparse_vector,
        using=SPARSE_VECTOR_NAME,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    sparse_results = sparse_response.points

    # Step 5: Combine both rankings using RRF.
    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        rrf_k=rrf_k,
    )

    # Step 6: Return the requested number of results.
    return fused_results[:limit]
