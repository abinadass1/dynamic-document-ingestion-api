
from types import SimpleNamespace

import pytest

from app.retrieval.hybrid_search import reciprocal_rank_fusion


def make_point(point_id, score, payload=None):
    return SimpleNamespace(
        id=point_id,
        score=score,
        payload=payload or {},
    )


def test_rrf_combines_dense_and_sparse_results():
    dense = [
        make_point("A", 0.95, {"text": "Chunk A"}),
        make_point("B", 0.85, {"text": "Chunk B"}),
    ]

    sparse = [
        make_point("B", 0.90, {"text": "Chunk B"}),
        make_point("C", 0.80, {"text": "Chunk C"}),
    ]

    results = reciprocal_rank_fusion(dense, sparse)

    assert len(results) == 3

    # B appears in both rankings, so it should rank first.
    assert results[0]["point_id"] == "B"

    assert results[0]["dense_score"] == 0.85
    assert results[0]["sparse_score"] == 0.90

    assert results[1]["point_id"] == "A"
    assert results[2]["point_id"] == "C"


def test_rrf_preserves_payload():
    dense = [
        make_point(
            "A",
            0.95,
            {"filename": "sample.txt"},
        )
    ]

    results = reciprocal_rank_fusion(dense, [])

    assert results[0]["payload"]["filename"] == "sample.txt"


def test_rrf_handles_empty_results():
    results = reciprocal_rank_fusion([], [])

    assert results == []


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], rrf_k=0)


def test_rrf_rejects_boolean_k():
    with pytest.raises(TypeError):
        reciprocal_rank_fusion([], [], rrf_k=True)
