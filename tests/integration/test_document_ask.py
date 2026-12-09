
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def mock_retrieval(monkeypatch):
    """Mock hybrid search and BGE reranking."""

    results = [
        {
            "point_id": "test-point-1",
            "score": 0.03,
            "dense_score": 0.90,
            "sparse_score": 0.85,
            "payload": {
                "document_id": "test-document-1",
                "filename": "sample.txt",
                "chunk_id": "chunk-1",
                "page_numbers": [1],
                "text": (
                    "BGE-M3 is a multilingual embedding model "
                    "supporting dense and sparse retrieval."
                ),
            },
        }
    ]

    monkeypatch.setattr(
        "app.main.hybrid_search",
        lambda **kwargs: results,
    )

    def mock_rerank(query, results, top_k):
        return [
            {
                **result,
                "rerank_score": 0.99,
                "rerank_rank": 1,
            }
            for result in results[:top_k]
        ]

    monkeypatch.setattr(
        "app.main.rerank_results",
        mock_rerank,
    )

    return results


def test_ask_returns_grounded_answer(
    client,
    mock_retrieval,
    monkeypatch,
):
    """A retrieved document should produce an answer with sources."""

    monkeypatch.setattr(
        "app.main.generate_grounded_answer",
        lambda question, context: (
            "BGE-M3 is a multilingual embedding model [S1, p. 1]."
        ),
    )

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What is BGE-M3?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer_status"] == "generated"
    assert "BGE-M3" in data["answer"]
    assert data["total_sources"] == 1
    assert data["sources"][0]["source_id"] == "S1"
    assert data["sources"][0]["filename"] == "sample.txt"
    assert data["sources"][0]["page_numbers"] == [1]


def test_ask_handles_no_retrieved_results(
    client,
    monkeypatch,
):
    """No retrieved chunks should return insufficient context."""

    monkeypatch.setattr(
        "app.main.hybrid_search",
        lambda **kwargs: [],
    )

    def unexpected_generation(*args, **kwargs):
        pytest.fail("Gemini should not be called without retrieved results.")

    monkeypatch.setattr(
        "app.main.generate_grounded_answer",
        unexpected_generation,
    )

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What is an unknown topic?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer_status"] == "insufficient_context"
    assert data["total_sources"] == 0
    assert data["sources"] == []


def test_ask_handles_chunks_without_text(
    client,
    monkeypatch,
):
    """Retrieved chunks without usable text should not call Gemini."""

    results = [
        {
            "point_id": "empty-point",
            "score": 0.02,
            "dense_score": 0.80,
            "sparse_score": 0.70,
            "payload": {
                "document_id": "test-document",
                "filename": "empty.txt",
                "chunk_id": "empty-chunk",
                "page_numbers": [1],
                "text": "",
                "markdown": "",
            },
        }
    ]

    monkeypatch.setattr(
        "app.main.hybrid_search",
        lambda **kwargs: results,
    )

    monkeypatch.setattr(
        "app.main.rerank_results",
        lambda query, results, top_k: [
            {
                **result,
                "rerank_score": 0.90,
                "rerank_rank": 1,
            }
            for result in results[:top_k]
        ],
    )

    def unexpected_generation(*args, **kwargs):
        pytest.fail("Gemini should not be called without usable text.")

    monkeypatch.setattr(
        "app.main.generate_grounded_answer",
        unexpected_generation,
    )

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "Explain this document.",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer_status"] == "insufficient_context"
    assert data["total_sources"] == 0
    assert data["sources"] == []


def test_ask_handles_gemini_failure(
    client,
    mock_retrieval,
    monkeypatch,
):
    """A Gemini failure should return a controlled HTTP 500."""

    def failed_generation(question, context):
        raise RuntimeError("Simulated Gemini failure")

    monkeypatch.setattr(
        "app.main.generate_grounded_answer",
        failed_generation,
    )

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What is BGE-M3?",
        },
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Document question answering failed. Please try again."
    )


def test_ask_rejects_empty_question(client):
    """An empty question should fail request validation."""

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "   ",
        },
    )

    assert response.status_code == 422


def test_ask_rejects_missing_question(client):
    """A missing question should fail request validation."""

    response = client.post(
        "/api/v1/ask",
        json={
            "limit": 5,
        },
    )

    assert response.status_code == 422
