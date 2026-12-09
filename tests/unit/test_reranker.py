import pytest

from app.retrieval import reranker


@pytest.fixture
def sample_results():
    return [
        {
            "point_id": "point-1",
            "score": 0.03,
            "dense_score": 0.80,
            "sparse_score": 0.60,
            "payload": {
                "text": "Python is a programming language.",
                "filename": "python.txt",
            },
        },
        {
            "point_id": "point-2",
            "score": 0.02,
            "dense_score": 0.70,
            "sparse_score": 0.50,
            "payload": {
                "text": "Machine learning is a branch of artificial intelligence.",
                "filename": "ml.txt",
            },
        },
        {
            "point_id": "point-3",
            "score": 0.01,
            "dense_score": 0.60,
            "sparse_score": 0.40,
            "payload": {
                "text": "BGE-M3 supports multilingual embeddings.",
                "filename": "bge.txt",
            },
        },
    ]


class MockReranker:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def compute_score(self, sentence_pairs):
        self.received_pairs = sentence_pairs
        return self.scores


def test_rerank_results_sorts_by_score(
    monkeypatch,
    sample_results,
):
    mock_model = MockReranker([0.20, 0.95, 0.50])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    results = reranker.rerank_results(
        query="Explain artificial intelligence",
        results=sample_results,
    )

    assert len(results) == 3

    assert [item["point_id"] for item in results] == [
        "point-2",
        "point-3",
        "point-1",
    ]

    assert [item["rerank_rank"] for item in results] == [
        1,
        2,
        3,
    ]

    assert [item["rerank_score"] for item in results] == [
        0.95,
        0.50,
        0.20,
    ]


def test_rerank_results_preserves_original_fields(
    monkeypatch,
    sample_results,
):
    mock_model = MockReranker([0.20, 0.95, 0.50])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    results = reranker.rerank_results(
        query="Explain artificial intelligence",
        results=sample_results,
    )

    best_result = results[0]

    assert best_result["point_id"] == "point-2"
    assert best_result["filename"] if "filename" in best_result else True
    assert best_result["payload"]["filename"] == "ml.txt"
    assert best_result["dense_score"] == 0.70
    assert best_result["sparse_score"] == 0.50
    assert "rerank_score" in best_result
    assert "rerank_rank" in best_result


def test_rerank_results_respects_top_k(
    monkeypatch,
    sample_results,
):
    mock_model = MockReranker([0.20, 0.95, 0.50])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    results = reranker.rerank_results(
        query="Explain artificial intelligence",
        results=sample_results,
        top_k=2,
    )

    assert len(results) == 2

    assert [item["point_id"] for item in results] == [
        "point-2",
        "point-3",
    ]

    assert [item["rerank_rank"] for item in results] == [
        1,
        2,
    ]


def test_rerank_results_sends_query_and_passages_to_model(
    monkeypatch,
    sample_results,
):
    mock_model = MockReranker([0.20, 0.95, 0.50])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    reranker.rerank_results(
        query="  What is Python?  ",
        results=sample_results,
    )

    assert mock_model.received_pairs == [
        (
            "What is Python?",
            "Python is a programming language.",
        ),
        (
            "What is Python?",
            "Machine learning is a branch of artificial intelligence.",
        ),
        (
            "What is Python?",
            "BGE-M3 supports multilingual embeddings.",
        ),
    ]


def test_rerank_results_supports_markdown_payload(
    monkeypatch,
):
    results = [
        {
            "point_id": "point-1",
            "payload": {
                "markdown": "# Document\n\nThis is Markdown content."
            },
        }
    ]

    mock_model = MockReranker([0.85])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    output = reranker.rerank_results(
        query="Explain the document",
        results=results,
    )

    assert output[0]["rerank_score"] == 0.85

    assert mock_model.received_pairs == [
        (
            "Explain the document",
            "# Document\n\nThis is Markdown content.",
        )
    ]


def test_rerank_results_returns_empty_list_without_loading_model(
    monkeypatch,
):
    def unexpected_model_load():
        raise AssertionError("Model should not load for empty results")

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        unexpected_model_load,
    )

    results = reranker.rerank_results(
        query="What is Python?",
        results=[],
    )

    assert results == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_rerank_results_rejects_invalid_query(
    query,
    sample_results,
):
    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        reranker.rerank_results(
            query=query,
            results=sample_results,
        )


def test_rerank_results_rejects_non_list_results():
    with pytest.raises(ValueError, match="Results must be a list"):
        reranker.rerank_results(
            query="What is Python?",
            results=None,
        )


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        1.5,
        "2",
        True,
    ],
)
def test_rerank_results_rejects_invalid_top_k(
    top_k,
    sample_results,
):
    with pytest.raises(ValueError):
        reranker.rerank_results(
            query="What is Python?",
            results=sample_results,
            top_k=top_k,
        )


def test_rerank_results_rejects_missing_passage_text(
    monkeypatch,
):
    results = [
        {
            "point_id": "point-1",
            "payload": {},
        }
    ]

    with pytest.raises(
        ValueError,
        match="Every search result must contain non-empty text or markdown",
    ):
        reranker.rerank_results(
            query="What is Python?",
            results=results,
        )


def test_rerank_results_rejects_incorrect_score_count(
    monkeypatch,
    sample_results,
):
    mock_model = MockReranker([0.80])

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    with pytest.raises(
        RuntimeError,
        match="different number of scores",
    ):
        reranker.rerank_results(
            query="What is Python?",
            results=sample_results,
        )


def test_rerank_results_handles_single_numeric_score(
    monkeypatch,
):
    results = [
        {
            "point_id": "point-1",
            "text": "Python is a programming language.",
        }
    ]

    mock_model = MockReranker(0.92)

    monkeypatch.setattr(
        reranker,
        "_get_reranker",
        lambda: mock_model,
    )

    output = reranker.rerank_results(
        query="What is Python?",
        results=results,
    )

    assert len(output) == 1
    assert output[0]["rerank_score"] == 0.92
    assert output[0]["rerank_rank"] == 1
