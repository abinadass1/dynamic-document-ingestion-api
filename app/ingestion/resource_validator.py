from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from zipfile import BadZipFile, ZipFile

import pymupdf
from fastapi import HTTPException, status

from app.core.config import get_settings


settings = get_settings()


def validate_pdf_resources(file_path: Path) -> None:
    """Validate PDF structure and enforce the configured page limit."""

    try:
        with pymupdf.open(file_path) as document:

            if document.is_encrypted:
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail="Password-protected PDF documents are not supported."
                )

            if document.page_count > settings.MAX_PDF_PAGES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="PDF exceeds the maximum allowed page count."
                )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded PDF is damaged or cannot be read."
        )


def validate_docx_resources(file_path: Path) -> None:
    """Inspect DOCX archive metadata without extracting or decompressing files."""

    try:
        with ZipFile(file_path, "r") as archive:

            entries = archive.infolist()

            if len(entries) > settings.MAX_DOCX_ARCHIVE_ENTRIES:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="DOCX contains too many archive entries."
                )

            total_uncompressed_size = 0
            seen_names = set()

            for entry in entries:

                name = entry.filename
                archive_path = PurePosixPath(name)

                if (
                    not name
                    or "\x00" in name
                    or "\\" in name
                    or archive_path.is_absolute()
                    or ".." in archive_path.parts
                    or (archive_path.parts and ":" in archive_path.parts[0])
                ):
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="DOCX contains an unsafe archive path."
                    )

                if name in seen_names:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="DOCX contains duplicate archive entries."
                    )

                seen_names.add(name)

                if entry.flag_bits & 0x1:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="Encrypted DOCX archive entries are not supported."
                    )

                file_mode = entry.external_attr >> 16

                if S_ISLNK(file_mode):
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail="DOCX contains an unsupported symbolic link."
                    )

                if entry.is_dir():
                    continue

                total_uncompressed_size += entry.file_size

                if (
                    total_uncompressed_size
                    > settings.MAX_DOCX_UNCOMPRESSED_SIZE_BYTES
                ):
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail="DOCX exceeds the maximum allowed uncompressed size."
                    )

                if entry.file_size > 0:
                    if entry.compress_size == 0:
                        raise HTTPException(
                            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail="DOCX contains an invalid compressed entry."
                        )

                    compression_ratio = (
                        entry.file_size / entry.compress_size
                    )

                    if (
                        compression_ratio
                        > settings.MAX_DOCX_COMPRESSION_RATIO
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail="DOCX exceeds the maximum allowed compression ratio."
                        )

    except HTTPException:
        raise

    except (BadZipFile, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded DOCX archive is damaged or invalid."
        )


def validate_document_resources(file_path: Path) -> None:
    """Apply resource limits based on the document extension."""

    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        validate_pdf_resources(file_path)

    elif extension == ".docx":
        validate_docx_resources(file_path)
