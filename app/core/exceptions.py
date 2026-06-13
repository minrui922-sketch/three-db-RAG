"""
Custom exception hierarchy for the RAG Q&A system.
"""


class RAGAppException(Exception):
    """Base exception for the application."""

    def __init__(self, message: str, status_code: int = 500, detail: dict | None = None):
        self.message = message
        self.status_code = status_code
        self.detail = detail or {}
        super().__init__(message)


# --- Resource Errors ---


class NotFoundError(RAGAppException):
    """Requested resource not found."""

    def __init__(self, message: str = "Resource not found", detail: dict | None = None):
        super().__init__(message, status_code=404, detail=detail)


class DocumentNotFoundError(NotFoundError):
    """Document not found."""

    def __init__(self, document_id: int):
        super().__init__(
            f"Document with id={document_id} not found",
            detail={"document_id": document_id},
        )


class QueryNotFoundError(NotFoundError):
    """Query log entry not found."""

    def __init__(self, query_id: str):
        super().__init__(
            f"Query with id={query_id} not found",
            detail={"query_id": query_id},
        )


# --- Validation Errors ---


class ValidationError(RAGAppException):
    """Input validation failed."""

    def __init__(self, message: str = "Validation error", detail: dict | None = None):
        super().__init__(message, status_code=422, detail=detail)


class EmptyQuestionError(ValidationError):
    """Question text is empty."""

    def __init__(self):
        super().__init__("Question text cannot be empty")


# --- Service Errors ---


class ServiceUnavailableError(RAGAppException):
    """A required service is unavailable."""

    def __init__(self, service: str, detail: dict | None = None):
        super().__init__(
            f"Service '{service}' is unavailable",
            status_code=503,
            detail={"service": service, **(detail or {})},
        )


class DatabaseError(RAGAppException):
    """Database operation failed."""

    def __init__(self, message: str = "Database error", detail: dict | None = None):
        super().__init__(message, status_code=500, detail=detail)


class EmbeddingError(RAGAppException):
    """Embedding generation failed."""

    def __init__(self, message: str = "Embedding generation failed", detail: dict | None = None):
        super().__init__(message, status_code=500, detail=detail)


class ClassificationError(RAGAppException):
    """Question classification failed."""

    def __init__(self, message: str = "Classification failed", detail: dict | None = None):
        super().__init__(message, status_code=500, detail=detail)


class LLMError(RAGAppException):
    """LLM generation failed."""

    def __init__(self, message: str = "LLM call failed", detail: dict | None = None):
        super().__init__(message, status_code=500, detail=detail)


class IngestionError(RAGAppException):
    """Document ingestion failed."""

    def __init__(self, message: str = "Ingestion failed", detail: dict | None = None):
        super().__init__(message, status_code=500, detail=detail)


# --- Rate Limiting ---


class RateLimitError(RAGAppException):
    """Rate limit exceeded."""

    def __init__(self, retry_after_seconds: int = 60):
        super().__init__(
            "Rate limit exceeded",
            status_code=429,
            detail={"retry_after_seconds": retry_after_seconds},
        )
