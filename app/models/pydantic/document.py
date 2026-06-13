"""
Document management Pydantic schemas.
"""

from typing import Any, Dict, List, Optional
from datetime import datetime

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    """Document metadata response."""
    id: int
    title: str
    source: Optional[str] = None
    file_type: str
    chunk_count: int
    status: str
    metadata: Optional[Dict[str, Any]] = Field(default=None, alias="metadata_")
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DocumentDetailResponse(DocumentResponse):
    """Document detail with chunks."""
    chunks: List["ChunkResponse"] = Field(default_factory=list)


class ChunkResponse(BaseModel):
    """Document chunk response."""
    id: int
    chunk_index: int
    content: str
    token_count: int
    created_at: Optional[str] = None


class DocumentUploadResponse(BaseModel):
    """Response after document upload."""
    documents: List[DocumentResponse] = Field(default_factory=list)
    message: str = "Documents queued for ingestion"


class IngestionRequest(BaseModel):
    """Request to trigger ingestion for specific documents."""
    document_ids: Optional[List[int]] = Field(
        default=None, description="List of document IDs to ingest. null = all pending."
    )
    async_mode: bool = Field(
        default=True, description="If true, ingestion runs in background"
    )


class IngestionResponse(BaseModel):
    """Response after ingestion."""
    processed: int = 0
    failed: int = 0
    details: List[Dict[str, Any]] = Field(default_factory=list)
    message: str = ""


class DocumentListResponse(BaseModel):
    """Paginated document list."""
    items: List[DocumentResponse]
    total: int
    page: int
    page_size: int
