
import io
from zipfile import ZipFile, ZIP_DEFLATED

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import get_settings


@pytest.fixture
def client(monkeypatch):
    """
    Mock vector indexing for integration tests.

    These tests should not download or load the real BGE-M3 model.
    """
    monkeypatch.setattr(
        "app.main.index_document_chunks",
        lambda chunks: len(chunks),
    )

    return TestClient(app)


@pytest.fixture
def upload_dirs(tmp_path, monkeypatch):
    """
    Use temporary upload and processed directories
    to keep tests isolated from actual project data.
    """
    settings = get_settings()

    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"

    upload_dir.mkdir()
    processed_dir.mkdir()

    monkeypatch.setattr(
        settings,
        "UPLOAD_DIR",
        upload_dir,
    )

    monkeypatch.setattr(
        settings,
        "PROCESSED_DIR",
        processed_dir,
    )

    return upload_dir, processed_dir


def create_pdf(page_count=1):
    """Create a minimal PDF for upload validation tests."""

    document = pymupdf.open()

    for _ in range(page_count):
        document.new_page()

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def create_docx(entries):
    """Create a DOCX-like ZIP archive for validation tests."""

    buffer = io.BytesIO()

    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)

    return buffer.getvalue()


def test_valid_txt_upload(client, upload_dirs):
    """A valid TXT upload should be processed and indexed."""

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "test.txt",
                b"Enterprise document integration test",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["processing_status"] == "completed"
    assert result["metadata"]["file_type"] == "txt"

    assert (
        "Enterprise document integration test"
        in result["markdown"]
    )

    assert result["vector_indexing"]["status"] == "completed"

    assert (
        result["vector_indexing"]["indexed_chunks"]
        == result["total_chunks"]
    )

    assert (
        result["metadata"]["vector_indexing"]["collection"]
        == get_settings().QDRANT_COLLECTION_NAME
    )

    upload_dir, processed_dir = upload_dirs

    assert len(list(upload_dir.iterdir())) == 1
    assert len(list(processed_dir.iterdir())) == 3


def test_invalid_pdf_rejected(client, upload_dirs):
    """An invalid PDF should be rejected."""

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "invalid.pdf",
                b"This is not a PDF",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 415

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_oversized_pdf_rejected(client, upload_dirs):
    """A PDF exceeding the configured page limit should be rejected."""

    pdf_bytes = create_pdf(page_count=201)

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "oversized.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
    )

    assert response.status_code == 413

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_corrupted_docx_rejected(client, upload_dirs):
    """A corrupted DOCX archive should be rejected."""

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "corrupted.docx",
                b"This is not a valid DOCX archive",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 415

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_valid_docx_reaches_unimplemented_parser(client, upload_dirs):
    """A valid DOCX archive should reach the unimplemented parser."""

    docx_bytes = create_docx([
        (
            "[Content_Types].xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<Types xmlns="http://schemas.openxmlformats.org/'
                'package/2006/content-types">'
                '<Default Extension="xml" ContentType="application/xml"/>'
                '</Types>'
            ),
        ),
        (
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Test</w:t></w:r></w:p>'
                '</w:body></w:document>'
            ),
        ),
    ])

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "valid.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 501

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_unsupported_extension_rejected(client, upload_dirs):
    """An unsupported file extension should be rejected."""

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "program.exe",
                b"test executable content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_empty_upload_rejected(client, upload_dirs):
    """An empty TXT upload should be rejected."""

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400

    upload_dir, processed_dir = upload_dirs

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []


def test_indexing_failure_cleans_upload_and_processed_files(
    client,
    upload_dirs,
    monkeypatch,
):
    """
    If vector indexing fails, the API should:
    1. Return HTTP 500.
    2. Attempt Qdrant vector cleanup.
    3. Remove the uploaded file.
    4. Remove generated Markdown and JSON files.
    """

    upload_dir, processed_dir = upload_dirs

    cleanup_calls = []

    def fail_indexing(chunks):
        raise RuntimeError(
            "Simulated Qdrant indexing failure"
        )

    def record_vector_cleanup(document_id):
        cleanup_calls.append(document_id)

    monkeypatch.setattr(
        "app.main.index_document_chunks",
        fail_indexing,
    )

    monkeypatch.setattr(
        "app.main.delete_document_points",
        record_vector_cleanup,
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "indexing_failure.txt",
                b"This document is used to test indexing failure cleanup.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 500

    assert len(cleanup_calls) == 1

    assert list(upload_dir.iterdir()) == []
    assert list(processed_dir.iterdir()) == []
