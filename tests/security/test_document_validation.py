from zipfile import ZipFile

import pytest
from fastapi import HTTPException

from app.ingestion.validators import (
    validate_pdf,
    validate_docx,
    validate_txt,
    validate_document_file,
)


def test_valid_pdf_signature(tmp_path):
    file_path = tmp_path / "valid.pdf"
    file_path.write_bytes(b"%PDF-1.7\nTest PDF")

    validate_pdf(file_path)


def test_invalid_pdf_signature_rejected(tmp_path):
    file_path = tmp_path / "invalid.pdf"
    file_path.write_bytes(b"This is not a PDF")

    with pytest.raises(HTTPException) as error:
        validate_pdf(file_path)

    assert error.value.status_code == 415


def test_valid_docx_structure(tmp_path):
    file_path = tmp_path / "valid.docx"

    with ZipFile(file_path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")

    validate_docx(file_path)


def test_docx_missing_required_components_rejected(tmp_path):
    file_path = tmp_path / "invalid.docx"

    with ZipFile(file_path, "w") as archive:
        archive.writestr("word/styles.xml", "<styles/>")

    with pytest.raises(HTTPException) as error:
        validate_docx(file_path)

    assert error.value.status_code == 415


def test_corrupted_docx_rejected(tmp_path):
    file_path = tmp_path / "corrupted.docx"
    file_path.write_bytes(b"Not a valid ZIP archive")

    with pytest.raises(HTTPException) as error:
        validate_docx(file_path)

    assert error.value.status_code == 415


def test_valid_utf8_txt(tmp_path):
    file_path = tmp_path / "valid.txt"
    file_path.write_text("Enterprise document test", encoding="utf-8")

    validate_txt(file_path)


def test_invalid_utf8_txt_rejected(tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(HTTPException) as error:
        validate_txt(file_path)

    assert error.value.status_code == 415


def test_txt_with_null_bytes_rejected(tmp_path):
    file_path = tmp_path / "binary.txt"
    file_path.write_bytes(b"Hello\x00World")

    with pytest.raises(HTTPException) as error:
        validate_txt(file_path)

    assert error.value.status_code == 415


def test_empty_document_rejected(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(b"")

    with pytest.raises(HTTPException) as error:
        validate_document_file(file_path)

    assert error.value.status_code == 400


def test_missing_document_rejected(tmp_path):
    file_path = tmp_path / "missing.pdf"

    with pytest.raises(HTTPException) as error:
        validate_document_file(file_path)

    assert error.value.status_code == 400


def test_unsupported_extension_rejected(tmp_path):
    file_path = tmp_path / "malicious.exe"
    file_path.write_bytes(b"Some content")

    with pytest.raises(HTTPException) as error:
        validate_document_file(file_path)

    assert error.value.status_code == 415