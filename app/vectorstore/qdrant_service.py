
import atexit
import logging
from functools import lru_cache
from typing import Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import get_settings
from app.chunking.schemas import DocumentChunk
from app.embeddings.embedding_service import generate_embedding_bundle


logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_SIZE = 1024

DEFAULT_INDEX_BATCH_SIZE = 4


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return one reusable persistent local Qdrant client."""

    settings = get_settings()
    settings.QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(settings.QDRANT_PATH))


def ensure_collection() -> str:
    """Create the configured collection if it does not exist."""

    settings = get_settings()
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION_NAME

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=DENSE_VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            },
        )

    return collection_name


def get_collection_info():
    """Return information about the configured collection."""

    collection_name = ensure_collection()

    return get_qdrant_client().get_collection(
        collection_name=collection_name
    )


def _make_point_id(chunk_id: str) -> str:
    """Convert a chunk ID into a deterministic UUID accepted by Qdrant."""

    return str(uuid5(NAMESPACE_URL, chunk_id))


def delete_document_points(document_id: str) -> None:
    """Delete all Qdrant points belonging to one document."""

    collection_name = ensure_collection()

    selector = models.FilterSelector(
        filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )
    )

    get_qdrant_client().delete(
        collection_name=collection_name,
        points_selector=selector,
        wait=True,
    )


def index_document_chunks(
    chunks: Sequence[DocumentChunk],
    batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
) -> int:
    """
    Generate BGE-M3 dense and sparse embeddings and store chunks in Qdrant.

    Each point stores both vectors and the original chunk metadata.
    If indexing fails, points for this document are removed.
    """

    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    if not chunks:
        return 0

    document_id = chunks[0].document.document_id

    for index, chunk in enumerate(chunks):
        if chunk.document.document_id != document_id:
            raise ValueError(
                f"Chunk at index {index} belongs to a different document"
            )

        if not chunk.markdown.strip():
            raise ValueError(
                f"Chunk at index {index} contains empty Markdown"
            )

    collection_name = ensure_collection()
    client = get_qdrant_client()

    indexed_count = 0

    try:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [chunk.markdown for chunk in batch]

            embeddings = generate_embedding_bundle(
                texts,
                batch_size=min(batch_size, len(batch)),
            )

            dense_vectors = embeddings["dense"]
            sparse_vectors = embeddings["sparse"]

            if len(dense_vectors) != len(batch):
                raise RuntimeError(
                    "Dense embedding count does not match chunk count"
                )

            if len(sparse_vectors) != len(batch):
                raise RuntimeError(
                    "Sparse embedding count does not match chunk count"
                )

            points = []

            for chunk, dense, sparse in zip(
                batch,
                dense_vectors,
                sparse_vectors,
            ):
                if len(dense) != DENSE_VECTOR_SIZE:
                    raise RuntimeError(
                        "Dense embedding has an unexpected dimension"
                    )

                sparse_indices = sorted(
                    int(token_id) for token_id in sparse
                )
                sparse_values = [
                    float(sparse[token_id])
                    for token_id in sparse_indices
                ]

                sparse_vector = models.SparseVector(
                    indices=sparse_indices,
                    values=sparse_values,
                )

                payload = {
                    "document_id": chunk.document.document_id,
                    "filename": chunk.document.filename,
                    "document_type": chunk.document.document_type,
                    "file_type": chunk.document.file_type,
                    "total_pages": chunk.document.total_pages,
                    "chunk_id": chunk.metadata.chunk_id,
                    "chunk_index": chunk.metadata.chunk_index,
                    "page_numbers": chunk.metadata.page_numbers,
                    "section_heading": chunk.metadata.section_heading,
                    "content_type": chunk.metadata.content_type,
                    "text": chunk.markdown,
                    "markdown": chunk.markdown,
                }

                points.append(
                    models.PointStruct(
                        id=_make_point_id(chunk.metadata.chunk_id),
                        vector={
                            DENSE_VECTOR_NAME: dense,
                            SPARSE_VECTOR_NAME: sparse_vector,
                        },
                        payload=payload,
                    )
                )

            client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )

            indexed_count += len(points)

        logger.info(
            "Indexed %s chunks for document %s",
            indexed_count,
            document_id,
        )

        return indexed_count

    except Exception:
        logger.exception(
            "Qdrant indexing failed for document %s. "
            "Attempting to remove its indexed points.",
            document_id,
        )

        try:
            delete_document_points(document_id)
        except Exception:
            logger.exception(
                "Could not clean up Qdrant points for document %s",
                document_id,
            )

        raise


def close_qdrant_client() -> None:
    """Close the cached Qdrant client safely."""

    if get_qdrant_client.cache_info().currsize:
        client = get_qdrant_client()

        try:
            client.close()
        finally:
            get_qdrant_client.cache_clear()


atexit.register(close_qdrant_client)
