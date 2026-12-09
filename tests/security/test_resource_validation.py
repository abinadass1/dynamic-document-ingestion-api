from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf
import pytest
from fastapi import HTTPException

import app.ingestion.resource_validator as resource_validator


def create_docx(file_path, entries):
    """Create a DOCX-like ZIP archive for testing."""
    with ZipFile(file_path, "w", ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)


def valid_docx_entries():
    return [
        ("[Content_Types].xml", "<Types/>"),
        ("word/document.xml", "<document/>"),
    ]


def test_valid_pdf_accepted(tmp_path):
    file_path = tmp_path / "valid.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(file_path)
    document.close()

    resource_validator.validate_pdf_resources(file_path)


def test_pdf_exceeding_page_limit_rejected(tmp_path):
    file_path = tmp_path / "oversized.pdf"

    document = pymupdf.open()

    for _ in range(201):
        document.new_page()

    document.save(file_path)
    document.close()

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_pdf_resources(file_path)

    assert error.value.status_code == 413


def test_encrypted_pdf_rejected(tmp_path):
    file_path = tmp_path / "encrypted.pdf"

    document = pymupdf.open()
    document.new_page()

    document.save(
        file_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-password",
        user_pw="user-password",
    )
    document.close()

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_pdf_resources(file_path)

    assert error.value.status_code == 415


def test_valid_docx_accepted(tmp_path):
    file_path = tmp_path / "valid.docx"

    create_docx(file_path, valid_docx_entries())

    resource_validator.validate_docx_resources(file_path)


def test_docx_uncompressed_size_limit_rejected(tmp_path, monkeypatch):
    file_path = tmp_path / "large.docx"

    monkeypatch.setattr(
        resource_validator.settings,
        "MAX_DOCX_UNCOMPRESSED_SIZE_BYTES",
        100,
    )

    create_docx(
        file_path,
        [
            ("[Content_Types].xml", "<Types/>"),
            ("word/document.xml", "A" * 200),
        ],
    )

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_docx_resources(file_path)

    assert error.value.status_code == 413


def test_docx_compression_ratio_limit_rejected(tmp_path, monkeypatch):
    file_path = tmp_path / "high_ratio.docx"

    monkeypatch.setattr(
        resource_validator.settings,
        "MAX_DOCX_COMPRESSION_RATIO",
        2.0,
    )

    create_docx(
        file_path,
        [
            ("[Content_Types].xml", "<Types/>"),
            ("word/document.xml", "A" * 100_000),
        ],
    )

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_docx_resources(file_path)

    assert error.value.status_code == 413


def test_docx_archive_entry_limit_rejected(tmp_path, monkeypatch):
    file_path = tmp_path / "many_entries.docx"

    monkeypatch.setattr(
        resource_validator.settings,
        "MAX_DOCX_ARCHIVE_ENTRIES",
        2,
    )

    create_docx(
        file_path,
        [
            ("[Content_Types].xml", "<Types/>"),
            ("word/document.xml", "<document/>"),
            ("word/styles.xml", "<styles/>"),
        ],
    )

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_docx_resources(file_path)

    assert error.value.status_code == 413


def test_docx_unsafe_path_rejected(tmp_path):
    file_path = tmp_path / "unsafe.docx"

    create_docx(
        file_path,
        valid_docx_entries() + [
            ("../outside.txt", "unsafe content"),
        ],
    )

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_docx_resources(file_path)

    assert error.value.status_code == 415


def test_docx_duplicate_entries_rejected(tmp_path):
    file_path = tmp_path / "duplicate.docx"

    with pytest.warns(UserWarning, match="Duplicate name"):
        with ZipFile(file_path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("word/document.xml", "<document/>")
            archive.writestr("word/document.xml", "<different-document/>")

    with pytest.raises(HTTPException) as error:
        resource_validator.validate_docx_resources(file_path)

    assert error.value.status_code == 415
