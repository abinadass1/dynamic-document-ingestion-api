import json
from pathlib import Path

from app.processing.document_processor import process_document
from app.chunking.chunker import chunk_document
from app.chunking.schemas import DocumentMetadata


# Original document ID
DOCUMENT_ID = "90e280f9-c660-4dc4-8569-93e6f90c081d"

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "uploads" / f"{DOCUMENT_ID}.pdf"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

MARKDOWN_PATH = PROCESSED_DIR / f"{DOCUMENT_ID}.md"
METADATA_PATH = PROCESSED_DIR / f"{DOCUMENT_ID}.json"
CHUNKS_PATH = PROCESSED_DIR / f"{DOCUMENT_ID}_chunks.json"


def main():

    print("Starting document reprocessing...")

    # Verify original PDF and existing metadata.
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Existing metadata not found: {METADATA_PATH}"
        )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        existing_metadata = json.load(file)

    # Stage 1: Extract document again using Docling + RapidOCR.
    print("Extracting document...")

    result = process_document(str(PDF_PATH))

    markdown = result["markdown"]
    pages = result["pages"]
    processing_metadata = result["metadata"]

    print(f"Pages extracted: {processing_metadata['page_count']}")
    print(f"Markdown characters: {len(markdown)}")

    # Stage 2: Preserve original document identity.
    filename = existing_metadata.get(
        "filename",
        PDF_PATH.name
    )

    document_type = existing_metadata.get(
        "document_type",
        "unknown"
    )

    document_metadata = DocumentMetadata(
        document_id=DOCUMENT_ID,
        filename=filename,
        document_type=document_type,
        file_type="pdf",
        total_pages=processing_metadata["page_count"]
    )

    # Stage 3: Generate chunks using the updated chunker.
    print("Generating chunks...")

    chunks = chunk_document(
        pages,
        document_metadata
    )

    print(f"Chunks generated: {len(chunks)}")

    # Stage 4: Update metadata while preserving existing identity.
    updated_metadata = existing_metadata.copy()

    updated_metadata.update(processing_metadata)

    updated_metadata.update({
        "document_id": DOCUMENT_ID,
        "filename": filename,
        "document_type": document_type,
        "file_size_bytes": PDF_PATH.stat().st_size,
        "total_chunks": len(chunks),
        "markdown_file": MARKDOWN_PATH.name,
        "metadata_file": METADATA_PATH.name,
        "chunks_file": CHUNKS_PATH.name,
        "chunks": [
            chunk.metadata.model_dump()
            for chunk in chunks
        ]
    })

    # Stage 5: Prepare output data.
    chunks_data = [
        chunk.model_dump()
        for chunk in chunks
    ]

    markdown_temp = MARKDOWN_PATH.with_suffix(".md.tmp")
    metadata_temp = METADATA_PATH.with_suffix(".json.tmp")
    chunks_temp = CHUNKS_PATH.with_suffix(".json.tmp")

    # Write temporary files first.
    markdown_temp.write_text(
        markdown,
        encoding="utf-8"
    )

    chunks_temp.write_text(
        json.dumps(
            chunks_data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    metadata_temp.write_text(
        json.dumps(
            updated_metadata,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Replace previous artifacts only after successful generation.
    markdown_temp.replace(MARKDOWN_PATH)
    chunks_temp.replace(CHUNKS_PATH)
    metadata_temp.replace(METADATA_PATH)

    print("\nReprocessing completed successfully.")

    print(f"Document ID: {DOCUMENT_ID}")
    print(f"Pages: {processing_metadata['page_count']}")
    print(f"Markdown characters: {len(markdown)}")
    print(f"Total chunks: {len(chunks)}")

    print("\nUpdated artifacts:")
    print(MARKDOWN_PATH)
    print(METADATA_PATH)
    print(CHUNKS_PATH)


if __name__ == "__main__":
    main()