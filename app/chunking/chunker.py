import re
from typing import Any

from transformers import AutoTokenizer

from app.chunking.schemas import (
    DocumentChunk,
    DocumentMetadata,
    ChunkMetadata,
)


DEFAULT_MODEL = "BAAI/bge-m3"

DEFAULT_TARGET_TOKENS = 500
DEFAULT_MAX_TOKENS = 700
DEFAULT_OVERLAP_TOKENS = 100


_tokenizer = None


def get_tokenizer(model_name: str = DEFAULT_MODEL):
    """Load the tokenizer once and reuse it."""

    global _tokenizer

    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=True
        )

    return _tokenizer


def count_tokens(text: str) -> int:
    """Count tokens without adding special model tokens."""

    tokenizer = get_tokenizer()

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


def split_text_by_tokens(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split long text into token-based pieces with overlap."""

    tokenizer = get_tokenizer()

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    if len(token_ids) <= max_tokens:
        return [text.strip()] if text.strip() else []

    chunks = []
    start = 0

    while start < len(token_ids):

        end = min(start + max_tokens, len(token_ids))

        chunk_ids = token_ids[start:end]

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= len(token_ids):
            break

        next_start = end - overlap_tokens

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def is_table_separator(line: str) -> bool:
    """Identify normal and escaped Markdown table separator rows."""

    normalized_line = line.strip()

    # Accept an escaped leading pipe without changing stored Markdown.
    if normalized_line.startswith(r"\|"):
        normalized_line = normalized_line[1:]

    return bool(
        re.match(
            r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$",
            normalized_line
        )
    )


def is_table_start(lines: list[str], index: int) -> bool:
    """Check whether a Markdown table starts at the given line."""

    if index + 1 >= len(lines):
        return False

    return (
        "|" in lines[index]
        and is_table_separator(lines[index + 1])
    )


def is_heading(line: str) -> str | None:
    """Recognise headings in the project's Markdown format."""

    match = re.match(
        r"^\s*\*\*#{1,6}\s+(.+?)\*\*\s*$",
        line
    )

    if match:
        return match.group(1).strip()

    match = re.match(
        r"^\s*#{1,6}\s+(.+?)\s*$",
        line
    )

    if match:
        return match.group(1).strip()

    return None


def extract_blocks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Convert page-level Markdown into ordered heading,
    paragraph, and table blocks.
    """

    blocks = []
    current_heading = None

    for page in pages:

        page_number = page["page_number"]
        markdown = page.get("markdown", "")

        # Exclude image-only placeholders from embedding chunks.
        # The original page Markdown remains unchanged.
        lines = [
            line for line in markdown.splitlines()
            if not re.fullmatch(r"\\?<!--\s*image\s*-->", line.strip(), re.IGNORECASE)
        ]
        index = 0

        while index < len(lines):

            line = lines[index].strip()

            if not line:
                index += 1
                continue

            heading = is_heading(line)

            if heading is not None:

                current_heading = heading

                blocks.append({
                    "content": line,
                    "content_type": "heading",
                    "section_heading": heading,
                    "page_number": page_number,
                })

                index += 1
                continue

            if is_table_start(lines, index):

                table_lines = []

                while index < len(lines):

                    table_line = lines[index].strip()

                    if not table_line or "|" not in table_line:
                        break

                    table_lines.append(table_line)
                    index += 1

                blocks.append({
                    "content": "\n".join(table_lines),
                    "content_type": "table",
                    "section_heading": current_heading,
                    "page_number": page_number,
                })

                continue

            paragraph_lines = []

            while index < len(lines):

                paragraph_line = lines[index].strip()

                if not paragraph_line:
                    index += 1
                    break

                if is_heading(paragraph_line):
                    break

                if is_table_start(lines, index):
                    break

                paragraph_lines.append(paragraph_line)
                index += 1

            if paragraph_lines:

                blocks.append({
                    "content": "\n".join(paragraph_lines),
                    "content_type": "paragraph",
                    "section_heading": current_heading,
                    "page_number": page_number,
                })

    return blocks


def split_table(
    table_markdown: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> list[str]:
    """
    Split a Markdown table by rows.

    Repeat genuine headers in every chunk.
    Preserve headerless table rows without duplication.
    """

    lines = table_markdown.splitlines()

    if len(lines) < 3:
        return [table_markdown]

    first_row = lines[0]
    separator = lines[1]

    # Determine whether the first row is a genuine header.
    header_cells = [
        cell.strip()
        for cell in first_row.strip().strip("|").split("|")
    ]

    looks_like_header = all(
        len(cell) <= 60 and len(cell.split()) <= 8
        for cell in header_cells
    )

    if looks_like_header:
        table_header = f"{first_row}\n{separator}"
        rows = lines[2:]
    else:
        # Headerless table: retain the first row as data.
        table_header = ""
        rows = [first_row] + lines[2:]

    chunks = []
    current_rows = []

    for row in rows:
        candidate_rows = current_rows + [row]

        candidate = (
            f"{table_header}\n" if table_header else ""
        ) + "\n".join(candidate_rows)

        if current_rows and count_tokens(candidate) > max_tokens:

            chunk = (
                f"{table_header}\n" if table_header else ""
            ) + "\n".join(current_rows)

            chunks.append(chunk)
            current_rows = [row]

        else:
            current_rows.append(row)

    if current_rows:
        chunk = (
            f"{table_header}\n" if table_header else ""
        ) + "\n".join(current_rows)

        chunks.append(chunk)

    return chunks


def chunk_document(
    pages: list[dict[str, Any]],
    document_metadata: DocumentMetadata | dict,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """
    Create structure-aware Markdown chunks from page-level
    document output.

    Each chunk retains its document metadata, section heading,
    page provenance, content type, and sequential index.
    """

    if target_tokens <= 0:
        raise ValueError("target_tokens must be greater than zero")

    if max_tokens < target_tokens:
        raise ValueError(
            "max_tokens must be greater than or equal to target_tokens"
        )

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(
            "overlap_tokens must be non-negative and smaller than max_tokens"
        )

    if isinstance(document_metadata, dict):
        document_metadata = DocumentMetadata.model_validate(
            document_metadata
        )

    blocks = extract_blocks(pages)

    prepared_chunks = []

    pending_paragraphs = []
    pending_pages = []
    pending_heading = None

    def flush_paragraph_buffer():

        nonlocal pending_paragraphs
        nonlocal pending_pages

        if not pending_paragraphs:
            return

        heading_prefix = ""

        if pending_heading:
            heading_prefix = f"**## {pending_heading}**\n\n"

        content = "\n\n".join(pending_paragraphs)

        if count_tokens(content) > max_tokens:

            content_parts = split_text_by_tokens(
                content,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens
            )

        else:
            content_parts = [content]

        for part in content_parts:

            prepared_chunks.append({
                "markdown": heading_prefix + part,
                "content_type": "paragraph",
                "section_heading": pending_heading,
                "page_numbers": sorted(set(pending_pages)),
            })

        pending_paragraphs = []
        pending_pages = []

    for block in blocks:

        content = block["content"]
        content_type = block["content_type"]
        section_heading = block["section_heading"]
        page_number = block["page_number"]

        if content_type == "heading":

            flush_paragraph_buffer()

            pending_heading = section_heading

            continue

        if content_type == "table":

            flush_paragraph_buffer()

            heading_prefix = ""

            if section_heading:
                heading_prefix = f"**## {section_heading}**\n\n"

            content_parts = split_table(
                content,
                max_tokens=max_tokens
            )

            for part in content_parts:

                prepared_chunks.append({
                    "markdown": heading_prefix + part,
                    "content_type": "table",
                    "section_heading": section_heading,
                    "page_numbers": [page_number],
                })

            continue

        if content_type == "paragraph":

            candidate_paragraphs = (
                pending_paragraphs + [content]
            )

            candidate_content = "\n\n".join(
                candidate_paragraphs
            )

            heading_prefix = ""

            if section_heading:
                heading_prefix = f"**## {section_heading}**\n\n"

            candidate_tokens = count_tokens(
                heading_prefix + candidate_content
            )

            if (
                pending_paragraphs
                and (
                    pending_heading != section_heading
                    or candidate_tokens > target_tokens
                )
            ):

                flush_paragraph_buffer()

            paragraph_tokens = count_tokens(
                heading_prefix + content
            )

            if paragraph_tokens > max_tokens:

                flush_paragraph_buffer()

                content_parts = split_text_by_tokens(
                    content,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens
                )

                for part in content_parts:

                    prepared_chunks.append({
                        "markdown": heading_prefix + part,
                        "content_type": "paragraph",
                        "section_heading": section_heading,
                        "page_numbers": [page_number],
                    })

            else:

                pending_heading = section_heading
                pending_paragraphs.append(content)
                pending_pages.append(page_number)

    flush_paragraph_buffer()

    document_chunks = []

    for index, item in enumerate(prepared_chunks):

        chunk_id = (
            f"{document_metadata.document_id}"
            f"-chunk-{index:05d}"
        )

        chunk = DocumentChunk(
            markdown=item["markdown"],
            document=document_metadata,
            metadata=ChunkMetadata(
                chunk_id=chunk_id,
                chunk_index=index,
                page_numbers=item["page_numbers"],
                section_heading=item["section_heading"],
                content_type=item["content_type"],
            )
        )

        document_chunks.append(chunk)

    return document_chunks
