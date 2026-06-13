"""
Admin management Pydantic schemas.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QAPairCreate(BaseModel):
    """Create a new Q&A pair."""
    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=10000)
    category: str = Field(default="general", pattern="^(general|professional)$")
    tags: Optional[List[str]] = Field(default=None)
    priority: int = Field(default=0, ge=0, le=1, description="0=normal, 1=high-frequency")


class QAPairUpdate(BaseModel):
    """Update an existing Q&A pair (partial update)."""
    question: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    answer: Optional[str] = Field(default=None, min_length=1, max_length=10000)
    category: Optional[str] = Field(default=None, pattern="^(general|professional)$")
    tags: Optional[List[str]] = None
    priority: Optional[int] = Field(default=None, ge=0, le=1)
    is_active: Optional[bool] = None


class QAPairResponse(BaseModel):
    """Q&A pair response."""
    id: int
    question: str
    answer: str
    category: str
    tags: Optional[List[str]] = None
    priority: int
    is_active: bool
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class StatsResponse(BaseModel):
    """System statistics."""
    total_queries: int = 0
    queries_today: int = 0
    hit_rates: Dict[str, float] = Field(default_factory=dict)
    avg_response_time_ms: float = 0.0
    satisfaction_rate: Optional[float] = None
    documents_indexed: int = 0
    total_chunks: int = 0


class FeedbackResponse(BaseModel):
    """Feedback record."""
    id: int
    query_log_id: int
    rating: int
    comment: Optional[str] = None
    corrected_answer: Optional[str] = None
    created_at: Optional[str] = None
