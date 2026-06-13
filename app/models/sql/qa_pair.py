"""
Q&A pair ORM model — stored in MySQL standard Q&A database.
"""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.sql.base import Base


class QAPair(Base):
    """Standardized Q&A pair for the structured knowledge base."""

    __tablename__ = "qa_pairs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(Text, nullable=False, comment="The standard question text")
    answer: Mapped[str] = mapped_column(Text, nullable=False, comment="The standard answer text")
    category: Mapped[str] = mapped_column(
        String(32), nullable=False, default="general",
        comment="Question category: 'general' or 'professional'",
    )
    tags: Mapped[Optional[dict]] = mapped_column(
        JSON, nullable=True, comment="Tags e.g. ['hr', 'benefits', 'onboarding']",
    )
    priority: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0,
        comment="0=normal, 1=high-frequency (cached in Redis)",
    )
    source_doc_id: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="FK to documents if sourced from ingested doc",
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, comment="Soft delete flag",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now(),
    )

    def __repr__(self) -> str:
        return f"<QAPair id={self.id} category={self.category} priority={self.priority}>"
