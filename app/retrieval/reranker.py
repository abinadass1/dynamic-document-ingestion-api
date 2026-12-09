
from functools import lru_cache
from typing import Any

from FlagEmbedding import FlagReranker


RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 16


@lru_cache(maxsize=1)
def _get_reranker() -> FlagReranker:
    """
    Load the multilingual reranker once and reuse it.

    The model is loaded only when reranking is first requested.
    """
    return FlagReranker(
        RERANKER_MODEL_NAME,
        use_fp16=False,
        batch_size=DEFAULT_BATCH_SIZE,
        max_length=DEFAULT_MAX_LENGTH,
        normalize=True,
    )


def _get_passage_text(result: dict[str, Any]) -> str:
    """Extract the passage text from a hybrid-search result."""
    payload = result.get("payload") or {}

    text = (
        result.get("text")
        or payload.get("text")
        or payload.get("markdown")
        or result.get("markdown")
    )

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "Every search result must contain non-empty text or markdown."
        )

    return text.strip()


def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Rerank hybrid-search results using BGE Reranker.

    Args:
        query: User's natural-language question.
        results: Results returned by hybrid_search().
        top_k: Maximum number of reranked results to return.
               If None, all results are returned.

    Returns:
        Search results sorted by reranker score, highest first.
        Original result fields are preserved.
        Each result also contains rerank_score and rerank_rank.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(results, list):
        raise ValueError("Results must be a list.")

    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer.")

        if top_k < 1:
            raise ValueError("top_k must be greater than or equal to 1.")

    if not results:
        return []

    passages = [_get_passage_text(result) for result in results]

    sentence_pairs = [
        (query.strip(), passage)
        for passage in passages
    ]

    reranker = _get_reranker()

    raw_scores = reranker.compute_score(sentence_pairs)

    try:
        scores = list(raw_scores)
    except TypeError:
        scores = [raw_scores]

    if len(scores) != len(results):
        raise RuntimeError(
            "Reranker returned a different number of scores "
            "than the number of search results."
        )

    reranked_results = []

    for result, score in zip(results, scores):
        updated_result = dict(result)
        updated_result["rerank_score"] = float(score)
        reranked_results.append(updated_result)

    reranked_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    if top_k is not None:
        reranked_results = reranked_results[:top_k]

    for rank, result in enumerate(reranked_results, start=1):
        result["rerank_rank"] = rank

    return reranked_results
