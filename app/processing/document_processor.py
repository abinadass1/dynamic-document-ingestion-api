from pathlib import Path

from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    RapidOcrOptions,
)

from app.processing.markdown_processor import process_markdown
from app.processing.reading_order import correct_reading_order


def process_document(file_path):

    file_path = Path(file_path)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.ocr_options = RapidOcrOptions()

    pipeline_options.heading_hierarchy_options.enabled = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        }
    )

    result = converter.convert(str(file_path))

    document = result.document

    # Correct verified numbered-list ordering before Markdown serialization.
    reading_order_corrections = correct_reading_order(document)

    page_count = len(document.pages)

    pages = []

    for page_number in range(1, page_count + 1):

        raw_page_markdown = document.export_to_markdown(
            page_no=page_number
        )

        if not raw_page_markdown.strip():
            continue

        formatted_page_markdown = process_markdown(
            raw_page_markdown
        )

        if formatted_page_markdown:
            pages.append({
                "page_number": page_number,
                "markdown": formatted_page_markdown,
            })

    markdown = "\n\n".join(
        page["markdown"] for page in pages
    )

    metadata = {
        "filename": file_path.name,
        "file_type": file_path.suffix.lower().replace(".", ""),
        "page_count": page_count,
        "parser": "docling",
        "ocr_backend": "rapidocr",
        "extraction_status": "completed",
        "reading_order_corrections": reading_order_corrections,
    }

    return {
        "markdown": markdown,
        "pages": pages,
        "metadata": metadata,
    }
