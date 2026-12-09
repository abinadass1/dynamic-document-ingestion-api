
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Dynamic Document Ingestion API"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "testing", "production"] = "development"
    DEBUG: bool = False

    # API
    API_V1_PREFIX: str = "/api/v1"

    # Upload configuration
    UPLOAD_DIR: Path = PROJECT_ROOT / "data" / "uploads"
    PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
    QDRANT_PATH: Path = PROJECT_ROOT / "qdrant_data"
    QDRANT_COLLECTION_NAME: str = "documents"

    MAX_UPLOAD_SIZE_BYTES: int = Field(
        default=25 * 1024 * 1024,
        gt=0,
    )
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")

    # Processing
    DOCUMENT_PROCESSING_TIMEOUT_SECONDS: int = Field(
        default=300,
        gt=0,
    )

    # Document resource limits
    MAX_PDF_PAGES: int = Field(
        default=200,
        gt=0,
    )

    MAX_DOCX_UNCOMPRESSED_SIZE_BYTES: int = Field(
        default=100 * 1024 * 1024,
        gt=0,
    )

    MAX_DOCX_ARCHIVE_ENTRIES: int = Field(
        default=5000,
        gt=0,
    )

    MAX_DOCX_COMPRESSION_RATIO: float = Field(
        default=100.0,
        gt=1.0,
    )

    # Gemini LLM configuration
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"
    GEMINI_MAX_OUTPUT_TOKENS: int = Field(
        default=2048,
        gt=0,
        le=8192,
    )

    # Logging
    LOG_LEVEL: str = "INFO"

    @field_validator("ALLOWED_EXTENSIONS")
    @classmethod
    def normalize_extensions(cls, extensions):
        normalized = tuple(
            extension.lower().strip()
            for extension in extensions
        )

        if not normalized or any(
            not extension.startswith(".") or len(extension) < 2
            for extension in normalized
        ):
            raise ValueError("Invalid allowed document extensions")

        return normalized

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, value):
        allowed_levels = {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }
        normalized = value.upper()

        if normalized not in allowed_levels:
            raise ValueError("Invalid logging level")

        return normalized


@lru_cache
def get_settings() -> Settings:
    return Settings()
