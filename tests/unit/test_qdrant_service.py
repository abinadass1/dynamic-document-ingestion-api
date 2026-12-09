
from types import SimpleNamespace

import pytest

from app.vectorstore import qdrant_service


class FakeQdrantClient:
    def __init__(self, fail_on_upsert=None):
        self.upsert_calls = []
        self.delete_calls = []
        self.fail_on_upsert = fail_on_upsert

    def upsert(self, collection_name, points, wait):
        self.upsert_calls.append({
            "collection_name": collection_name,
            "points": points,
            "wait": wait,
        })

        if (
            self.fail_on_upsert is not None
            and len(self.upsert_calls) == self.fail_on_upsert
        ):
            raise RuntimeError("Simulated Qdrant failure")

    def delete(self, collection_name, points_selector, wait):
        self.delete_calls.append({
            "collection_name": collection_name,
            "points_selector": points_selector,
            "wait": wait,
        })


def make_chunk(index=0, document_id="document-123"):
    return SimpleNamespace(
        markdown=f"Sample document content {index}",
        document=SimpleNamespace(
            document_id=document_id,
            filename="sample.pdf",
            document_type="unknown",
            file_type="pdf",
            total_pages=2,
        ),
        metadata=SimpleNamespace(
            chunk_id=f"{document_id}-chunk-{index:05d}",
            chunk_index=index,
            page_numbers=[1, 2],
            section_heading="Introduction",
            content_type="paragraph",
        ),
    )


@pytest.fixture
def fake_qdrant(monkeypatch):
    client = FakeQdrantClient()

    monkeypatch.setattr(
        qdrant_service,
        "ensure_collection",
        lambda: "documents",
    )

    monkeypatch.setattr(
        qdrant_service,
        "get_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        qdrant_service,
        "generate_embedding_bundle",
        lambda texts, batch_size: {
            "dense": [
                [0.1] * qdrant_service.DENSE_VECTOR_SIZE
                for _ in texts
            ],
            "sparse": [
                {101: 0.75, 202: 0.50}
                for _ in texts
            ],
        },
    )

    return client


def test_index_document_chunks_stores_dense_sparse_and_payload(fake_qdrant):
    chunks = [
        make_chunk(0),
        make_chunk(1),
    ]

    result = qdrant_service.index_document_chunks(
        chunks,
        batch_size=2,
    )

    assert result == 2
    assert len(fake_qdrant.upsert_calls) == 1

    call = fake_qdrant.upsert_calls[0]

    assert call["collection_name"] == "documents"
    assert call["wait"] is True
    assert len(call["points"]) == 2

    point = call["points"][0]

    assert len(point.vector["dense"]) == 1024
    assert point.vector["sparse"].indices == [101, 202]
    assert point.vector["sparse"].values == [0.75, 0.50]

    assert point.payload["document_id"] == "document-123"
    assert point.payload["filename"] == "sample.pdf"
    assert point.payload["chunk_index"] == 0
    assert point.payload["page_numbers"] == [1, 2]
    assert point.payload["section_heading"] == "Introduction"
    assert point.payload["text"] == "Sample document content 0"


def test_index_document_chunks_uses_batches(fake_qdrant):
    chunks = [
        make_chunk(0),
        make_chunk(1),
        make_chunk(2),
    ]

    result = qdrant_service.index_document_chunks(
        chunks,
        batch_size=2,
    )

    assert result == 3
    assert len(fake_qdrant.upsert_calls) == 2
    assert len(fake_qdrant.upsert_calls[0]["points"]) == 2
    assert len(fake_qdrant.upsert_calls[1]["points"]) == 1


def test_empty_chunks_return_zero(fake_qdrant):
    result = qdrant_service.index_document_chunks([])

    assert result == 0
    assert fake_qdrant.upsert_calls == []


def test_invalid_batch_size_is_rejected(fake_qdrant):
    with pytest.raises(ValueError):
        qdrant_service.index_document_chunks(
            [make_chunk()],
            batch_size=0,
        )


def test_mixed_document_ids_are_rejected(fake_qdrant):
    chunks = [
        make_chunk(0, "document-123"),
        make_chunk(1, "document-456"),
    ]

    with pytest.raises(ValueError, match="different document"):
        qdrant_service.index_document_chunks(chunks)

    assert fake_qdrant.upsert_calls == []


def test_failed_indexing_attempts_document_cleanup(
    monkeypatch,
):
    client = FakeQdrantClient(fail_on_upsert=2)

    monkeypatch.setattr(
        qdrant_service,
        "ensure_collection",
        lambda: "documents",
    )

    monkeypatch.setattr(
        qdrant_service,
        "get_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        qdrant_service,
        "generate_embedding_bundle",
        lambda texts, batch_size: {
            "dense": [
                [0.1] * 1024
                for _ in texts
            ],
            "sparse": [
                {101: 0.75}
                for _ in texts
            ],
        },
    )

    chunks = [
        make_chunk(0),
        make_chunk(1),
    ]

    with pytest.raises(RuntimeError, match="Simulated Qdrant failure"):
        qdrant_service.index_document_chunks(
            chunks,
            batch_size=1,
        )

    assert len(client.upsert_calls) == 2
    assert len(client.delete_calls) == 1
    assert client.delete_calls[0]["collection_name"] == "documents"
    assert client.delete_calls[0]["wait"] is True
