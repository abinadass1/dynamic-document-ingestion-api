
import logging
import json
import re
import uuid

from pathlib import Path
from typing import Any

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.ingestion.validators import validate_document_file
from app.ingestion.resource_validator import validate_document_resources
from app.processing.document_processor import process_document
from app.chunking.chunker import chunk_document
from app.chunking.schemas import DocumentMetadata
from app.vectorstore.qdrant_service import (
    index_document_chunks,
    delete_document_points,
)
from app.retrieval.search_schemas import SearchRequest
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank_results
from app.generation.ask_schemas import AskRequest
from app.generation.gemini_service import generate_grounded_answer


settings = get_settings()

settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

CHUNK_SIZE = 1024 * 1024


def sanitize_filename(filename: str) -> str:
    """Sanitize the original filename for display purposes."""

    filename = Path(filename.replace("\\", "/")).name
    filename = re.sub(r"[\x00-\x1f\x7f]", "", filename)

    return filename.strip()[:255]


async def save_upload(file: UploadFile, destination: Path) -> int:
    """Save an uploaded file in chunks with a size limit."""

    total_size = 0

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    try:
        with temporary_path.open("xb") as buffer:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > settings.MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="Uploaded file exceeds the maximum allowed size.",
                    )

                buffer.write(chunk)

        temporary_path.replace(destination)

        return total_size

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()


async def cleanup_document_files(
    document_id: str,
    file_path: Path,
) -> None:
    """Remove uploaded and processed files for a failed document."""

    file_path.unlink(missing_ok=True)

    for suffix in (".md", ".json", "_chunks.json"):
        processed_path = settings.PROCESSED_DIR / f"{document_id}{suffix}"
        processed_path.unlink(missing_ok=True)


async def cleanup_document_vectors(document_id: str) -> None:
    """Safely remove partially or fully indexed vectors."""

    try:
        await run_in_threadpool(
            delete_document_points,
            document_id,
        )
    except Exception:
        logger.exception(
            "Could not clean up Qdrant points for document ID: %s",
            document_id,
        )


@app.get("/")
async def home() -> dict[str, str]:
    return {
        "message": f"{settings.APP_NAME} is running"
    }


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {
        "status": "healthy"
    }


# ============================================================
# DOCUMENT UPLOAD ENDPOINT
# Existing upload implementation - preserved
# ============================================================

@app.post(
    f"{settings.API_V1_PREFIX}/documents/upload",
    status_code=status.HTTP_200_OK,
)
async def upload_document(
    file: UploadFile = File(...),
) -> dict[str, Any]:

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    original_filename = sanitize_filename(file.filename)

    if not original_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    extension = Path(original_filename).suffix.lower()

    if extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported document format.",
        )

    document_id = str(uuid.uuid4())

    saved_filename = f"{document_id}{extension}"
    file_path = settings.UPLOAD_DIR / saved_filename

    indexing_started = False

    try:
        # Stage 1: Save the upload with size enforcement.
        file_size = await save_upload(file, file_path)

        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        # Stage 2: Validate actual file content.
        await run_in_threadpool(
            validate_document_file,
            file_path,
        )

        # Stage 2.5: Validate document resource limits.
        await run_in_threadpool(
            validate_document_resources,
            file_path,
        )

        # Stage 3: Extract document content.
        if extension == ".txt":
            markdown = file_path.read_text(encoding="utf-8")

            pages = [{
                "page_number": 1,
                "markdown": markdown,
            }]

            metadata = {
                "filename": original_filename,
                "file_type": "txt",
                "page_count": 1,
                "parser": "direct_text",
                "ocr_backend": None,
                "extraction_status": "completed",
            }

        elif extension == ".pdf":
            result = await run_in_threadpool(
                process_document,
                str(file_path),
            )

            markdown = result["markdown"]
            pages = result["pages"]
            metadata = result["metadata"]

            metadata["filename"] = original_filename

        else:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="DOCX processing is not yet implemented.",
            )

        # Stage 4: Create document-level metadata.
        document_metadata = DocumentMetadata(
            document_id=document_id,
            filename=original_filename,
            document_type="unknown",
            file_type=extension.lstrip("."),
            total_pages=metadata["page_count"],
        )

        # Stage 5: Generate structure-aware chunks.
        chunks = await run_in_threadpool(
            chunk_document,
            pages,
            document_metadata,
        )

        # Stage 6: Save the Markdown artifact.
        markdown_path = settings.PROCESSED_DIR / f"{document_id}.md"
        metadata_path = settings.PROCESSED_DIR / f"{document_id}.json"
        chunks_path = settings.PROCESSED_DIR / f"{document_id}_chunks.json"

        markdown_path.write_text(
            markdown,
            encoding="utf-8",
        )

        # Stage 7: Prepare and save document and chunk metadata.
        metadata["document_id"] = document_id
        metadata["document_type"] = document_metadata.document_type
        metadata["file_size_bytes"] = file_size
        metadata["total_chunks"] = len(chunks)
        metadata["markdown_file"] = markdown_path.name
        metadata["metadata_file"] = metadata_path.name
        metadata["chunks_file"] = chunks_path.name
        metadata["chunks"] = [
            chunk.metadata.model_dump()
            for chunk in chunks
        ]

        chunks_data = [
            chunk.model_dump()
            for chunk in chunks
        ]

        chunks_path.write_text(
            json.dumps(
                chunks_data,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Stage 8: Generate BGE-M3 embeddings and index chunks in Qdrant.
        indexing_started = True

        indexed_chunks = await run_in_threadpool(
            index_document_chunks,
            chunks,
        )

        # Stage 9: Record successful vector indexing in document metadata.
        vector_indexing = {
            "status": "completed",
            "collection": settings.QDRANT_COLLECTION_NAME,
            "indexed_chunks": indexed_chunks,
        }

        metadata["vector_indexing"] = vector_indexing

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Stage 10: Return the upload and indexing result.
        return {
            "document_id": document_id,
            "processing_status": "completed",
            "metadata": metadata,
            "markdown": markdown,
            "markdown_file": markdown_path.name,
            "metadata_file": metadata_path.name,
            "chunks_file": chunks_path.name,
            "total_chunks": len(chunks),
            "chunks": chunks_data,
            "vector_indexing": vector_indexing,
        }

    except HTTPException:
        if indexing_started:
            await cleanup_document_vectors(document_id)

        await cleanup_document_files(
            document_id,
            file_path,
        )

        raise

    except Exception:
        logger.exception(
            "Document processing failed. Document ID: %s",
            document_id,
        )

        if indexing_started:
            await cleanup_document_vectors(document_id)

        await cleanup_document_files(
            document_id,
            file_path,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Document processing failed. "
                "Please contact the administrator if the problem persists."
            ),
        )



# ============================================================
# HYBRID DOCUMENT SEARCH + RERANKING ENDPOINT
# BGE-M3 + Qdrant + RRF + BGE Reranker
# ============================================================

@app.post(
    f"{settings.API_V1_PREFIX}/search",
    status_code=status.HTTP_200_OK,
)
async def search_documents(
    request: SearchRequest,
) -> dict[str, Any]:
    """
    Search indexed documents using hybrid retrieval
    and optionally rerank the retrieved chunks.
    """

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Search query cannot be empty.",
        )

    try:
        # Stage 1: Determine how many candidate chunks to retrieve.
        if request.rerank:
            candidate_limit = min(request.limit * 3, 50)
        else:
            candidate_limit = request.limit

        # Stage 2: Retrieve candidates using BGE-M3
        # dense search + sparse search + RRF.
        results = await run_in_threadpool(
            hybrid_search,
            query=query,
            limit=candidate_limit,
            document_id=request.document_id,
        )

        retrieved_candidates = len(results)

        # Stage 3: Rerank candidates using BGE Reranker.
        if request.rerank and results:
            results = await run_in_threadpool(
                rerank_results,
                query=query,
                results=results,
                top_k=request.limit,
            )

        # Stage 4: Format the final search results.
        formatted_results = []

        for rank, result in enumerate(results, start=1):
            payload = result.get("payload") or {}

            formatted_result = {
                "rank": rank,
                "point_id": result["point_id"],
                "rrf_score": result["score"],
                "dense_score": result["dense_score"],
                "sparse_score": result["sparse_score"],
                "document_id": payload.get("document_id"),
                "filename": payload.get("filename"),
                "chunk_id": payload.get("chunk_id"),
                "chunk_index": payload.get("chunk_index"),
                "page_numbers": payload.get("page_numbers", []),
                "section_heading": payload.get("section_heading"),
                "content_type": payload.get("content_type"),
                "text": payload.get("text") or payload.get("markdown"),
            }

            # Include reranker scores when reranking is enabled.
            if request.rerank:
                formatted_result["rerank_score"] = result["rerank_score"]
                formatted_result["rerank_rank"] = result["rerank_rank"]

            formatted_results.append(formatted_result)

        # Stage 5: Return the final response.
        return {
            "query": query,
            "total_results": len(formatted_results),
            "retrieved_candidates": retrieved_candidates,
            "search_type": "hybrid",
            "ranking_method": (
                "reciprocal_rank_fusion_then_bge_reranker"
                if request.rerank
                else "reciprocal_rank_fusion"
            ),
            "reranking_enabled": request.rerank,
            "results": formatted_results,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Document hybrid search or reranking failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document search failed. Please try again.",
        ) from exc

@app.post(
    f"{settings.API_V1_PREFIX}/ask",
    status_code=status.HTTP_200_OK,
)
async def ask_documents(
    request: AskRequest,
) -> dict[str, Any]:
    """
    Answer questions using hybrid retrieval, BGE reranking,
    and Gemini grounded generation.
    """

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question cannot be empty.",
        )

    try:
        # Stage 1: Retrieve candidate chunks using hybrid search.
        candidate_limit = min(request.limit * 3, 50)

        results = await run_in_threadpool(
            hybrid_search,
            query=question,
            limit=candidate_limit,
            document_id=request.document_id,
        )

        retrieved_candidates = len(results)

        # Stage 2: Rerank retrieved chunks.
        if results:
            results = await run_in_threadpool(
                rerank_results,
                query=question,
                results=results,
                top_k=request.limit,
            )

        # Stage 3: Handle cases where no relevant chunks were found.
        if not results:
            return {
                "question": question,
                "answer": (
                    "The available documents do not contain relevant "
                    "information to answer this question."
                ),
                "answer_status": "insufficient_context",
                "total_sources": 0,
                "retrieved_candidates": retrieved_candidates,
                "search_type": "hybrid",
                "ranking_method": (
                    "reciprocal_rank_fusion_then_bge_reranker"
                ),
                "sources": [],
            }

        # Stage 4: Build grounded context and source metadata.
        context_blocks = []
        sources = []

        for index, result in enumerate(results, start=1):
            payload = result.get("payload") or {}

            source_id = f"S{index}"

            filename = payload.get("filename") or "Unknown document"
            document_id = payload.get("document_id")
            chunk_id = payload.get("chunk_id")
            page_numbers = payload.get("page_numbers") or []

            content = (
                payload.get("text")
                or payload.get("markdown")
                or ""
            ).strip()

            if not content:
                continue

            pages_text = (
                ", ".join(str(page) for page in page_numbers)
                if page_numbers
                else "Not available"
            )

            context_blocks.append(
                f"""
[{source_id}]
Filename: {filename}
Document ID: {document_id or "Not available"}
Chunk ID: {chunk_id or "Not available"}
Pages: {pages_text}

Content:
{content}
""".strip()
            )

            sources.append(
                {
                    "source_id": source_id,
                    "filename": filename,
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "page_numbers": page_numbers,
                    "rerank_score": result.get("rerank_score"),
                }
            )

        # Stage 5: Handle chunks without usable text.
        if not context_blocks:
            return {
                "question": question,
                "answer": (
                    "Relevant document records were retrieved, "
                    "but they did not contain usable text."
                ),
                "answer_status": "insufficient_context",
                "total_sources": 0,
                "retrieved_candidates": retrieved_candidates,
                "search_type": "hybrid",
                "ranking_method": (
                    "reciprocal_rank_fusion_then_bge_reranker"
                ),
                "sources": [],
            }

        context = "\n\n".join(context_blocks)

        # Stage 6: Generate an answer using Gemini.
        answer = await run_in_threadpool(
            generate_grounded_answer,
            question=question,
            context=context,
        )

        # Stage 7: Return the answer with source metadata.
        return {
            "question": question,
            "answer": answer,
            "answer_status": "generated",
            "total_sources": len(sources),
            "retrieved_candidates": retrieved_candidates,
            "search_type": "hybrid",
            "ranking_method": (
                "reciprocal_rank_fusion_then_bge_reranker"
            ),
            "sources": sources,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Document question answering failed")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document question answering failed. Please try again.",
        ) from exc