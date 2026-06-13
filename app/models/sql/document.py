"""
Document and DocumentChunk ORM models — stored in MySQL.
"""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import DateTime, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.sql.base import Base


class Document(Base):
    """Uploaded document metadata and extracted content."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False, comment="Document title")
    source: Mapped[Optional[str]] = mapped_column(
        String(512), nullable=True, comment="Original file path or URL",
    )
    file_type: Mapped[str] = mapped_column(
        String(32), nullable=False, comment="File type: pdf, docx, txt, md",
    )
    raw_content: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="Extracted full text content",
    )
    chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="Number of chunks created",
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending",
        comment="Ingestion status: pending/parsed/chunked/embedded/indexed/failed",
    )
    metadata_: Mapped[Optional[dict]] = mapped_column(
        "metadata", JSON, nullable=True, comment="Custom metadata JSON",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now(),
    )

    # Relationship
    chunks: Mapped[List["DocumentChunk"]] = relationship(
        "DocumentChunk", back_populates="document", cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} title={self.title!r} status={self.status}>"


class DocumentChunk(Base):
    """Individual text chunk from a document."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False,
    )
    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="Position within the source document",
    )
    content: Mapped[str] = mapped_column(
        Text, nullable=False, comment="The chunk text content",
    )
    token_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, comment="Estimated token count",
    )
    chunk_hash: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="SHA-256 hash for deduplication",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(),
    )

    # Relationship
    document: Mapped["Document"] = relationship("Document", back_populates="chunks")

    def __repr__(self) -> str:
        return f"<DocumentChunk id={self.id} doc={self.document_id} index={self.chunk_index}>"
