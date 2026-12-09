
from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    """Request schema for document-grounded RAG answers."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=8000,
        description="Natural-language question about uploaded documents",
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve before reranking",
    )

    document_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional document ID to restrict the search",
    )
