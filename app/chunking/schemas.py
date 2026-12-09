from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentMetadata(BaseModel):
    """Metadata describing the original source document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    document_type: str = Field(min_length=1)
    file_type: str | None = None
    total_pages: int | None = Field(default=None, ge=1)


class ChunkMetadata(BaseModel):
    """Metadata describing an individual document chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    page_numbers: list[int] = Field(default_factory=list)
    section_heading: str | None = None

    content_type: Literal[
        "heading",
        "paragraph",
        "table"
    ]


class DocumentChunk(BaseModel):
    """Markdown content and metadata for one searchable chunk."""

    model_config = ConfigDict(extra="forbid")

    markdown: str = Field(min_length=1)
    document: DocumentMetadata
    metadata: ChunkMetadata
