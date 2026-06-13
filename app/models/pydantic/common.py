"""
Common Pydantic schemas shared across API endpoints.
"""

from pydantic import BaseModel, Field


class PaginationParams(BaseModel):
    """Pagination query parameters."""
    page: int = Field(default=1, ge=1, description="Page number (1-indexed)")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")


class PaginatedResponse(BaseModel):
    """Paginated response wrapper."""
    items: list = Field(default_factory=list)
    total: int = Field(default=0, description="Total number of items")
    page: int = Field(default=1)
    page_size: int = Field(default=20)


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Human-readable error message")
    detail: dict | None = Field(default=None, description="Additional error details")


class HealthStatus(BaseModel):
    """Health check response for a single service."""
    status: str = Field(..., description="Service status: 'connected' or 'disconnected'")


class HealthResponse(BaseModel):
    """Full health check response."""
    status: str = Field(..., description="Overall system status: 'healthy' or 'degraded'")
    services: dict[str, str] = Field(default_factory=dict)
    version: str = Field(default="1.0.0")
    uptime_seconds: float = Field(default=0.0)
