
from pydantic import BaseModel, Field, ConfigDict


class SearchRequest(BaseModel):
    """Request body for document hybrid and reranked search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=8000,
        description="Natural-language search question",
    )

    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of final results to return",
    )

    document_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional document ID filter",
    )

    rerank: bool = Field(
        default=True,
        description="Whether to rerank hybrid search results",
    )
