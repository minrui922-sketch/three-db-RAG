"""
Query log ORM model — tracks every Q&A interaction for analytics and feedback.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.sql.base import Base


class QueryLog(Base):
    """Audit log of every query processed by the system."""

    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, comment="Session identifier for grouping queries",
    )
    question: Mapped[str] = mapped_column(
        Text, nullable=False, comment="The user's question text",
    )
    question_type: Mapped[str] = mapped_column(
        String(32), nullable=False,
        comment="Classification result: 'general' or 'professional'",
    )
    route: Mapped[str] = mapped_column(
        String(32), nullable=False,
        comment="Which route answered: 'redis', 'mysql', 'milvus', 'llm_direct'",
    )
    found_in: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True,
        comment="Which DB actually had the answer (may differ from route)",
    )
    answer: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="The generated/found answer",
    )
    confidence: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True, comment="Classifier confidence score",
    )
    llm_model: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, comment="Which LLM model generated the answer",
    )
    prompt_tokens: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="Number of prompt tokens used",
    )
    completion_tokens: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True, comment="Number of completion tokens used",
    )
    response_time_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="Total response time in milliseconds",
    )
    is_satisfied: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True, comment="User satisfaction (NULL = not rated)",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(),
    )

    def __repr__(self) -> str:
        return f"<QueryLog id={self.id} type={self.question_type} route={self.route}>"
