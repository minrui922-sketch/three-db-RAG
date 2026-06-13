"""
User feedback ORM model — ratings and corrections for Q&A responses.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.sql.base import Base


class Feedback(Base):
    """User feedback on a query answer."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_log_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("query_logs.id", ondelete="CASCADE"), nullable=False,
    )
    rating: Mapped[int] = mapped_column(
        Integer, nullable=False, comment="Rating on a 1-5 scale",
    )
    comment: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="User's free-text feedback",
    )
    corrected_answer: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True, comment="Admin-provided corrected answer",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(),
    )

    def __repr__(self) -> str:
        return f"<Feedback id={self.id} query_log={self.query_log_id} rating={self.rating}>"
