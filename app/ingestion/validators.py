from pathlib import Path
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException, status


PDF_SIGNATURE = b"%PDF-"

REQUIRED_DOCX_FILES = {
    "[Content_Types].xml",
    "word/document.xml",
}


def validate_pdf(file_path: Path) -> None:
    """Validate the basic PDF file signature."""

    with file_path.open("rb") as file:
        signature = file.read(5)

    if signature != PDF_SIGNATURE:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file is not a valid PDF."
        )


def validate_docx(file_path: Path) -> None:
    """Validate DOCX archive structure and required Word components."""

    try:
        with ZipFile(file_path, "r") as archive:

            # Read archive metadata without decompressing file contents.
            archive_files = {
                entry.filename
                for entry in archive.infolist()
            }

            if not REQUIRED_DOCX_FILES.issubset(archive_files):
                raise ValueError("Required DOCX components are missing")

    except (BadZipFile, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file is not a valid DOCX document."
        )


def validate_txt(file_path: Path) -> None:
    """Validate UTF-8 text and reject binary content."""

    try:
        with file_path.open("rb") as file:
            content = file.read()

        content.decode("utf-8")

        if b"\x00" in content:
            raise ValueError("Null byte detected")

    except (UnicodeDecodeError, ValueError, OSError):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file must contain valid UTF-8 text."
        )


def validate_document_file(file_path: Path) -> None:
    """Validate uploaded document content against its extension."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file could not be accessed."
        )

    if file_path.stat().st_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty."
        )

    extension = file_path.suffix.lower()

    validators = {
        ".pdf": validate_pdf,
        ".docx": validate_docx,
        ".txt": validate_txt,
    }

    validator = validators.get(extension)

    if validator is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported document format."
        )

    validator(file_path)
