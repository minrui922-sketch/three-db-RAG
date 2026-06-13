"""
Query request/response Pydantic schemas.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Main Q&A query request."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question text",
        examples=["公司年假政策是什么？"],
    )
    session_id: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional session ID for grouping queries",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of document sources to return",
    )
    stream: bool = Field(
        default=False,
        description="If true, response is streamed as Server-Sent Events",
    )

    @field_validator("question")
    @classmethod
    def question_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question cannot be empty")
        return v


class SourceInfo(BaseModel):
    """A document source referenced in the answer."""
    document_id: int
    chunk_index: int
    source: str
    relevance: float
    preview: str


class QueryResponse(BaseModel):
    """Main Q&A query response."""
    query_id: str
    question: str
    answer: str
    question_type: str = Field(..., description="'general' or 'professional'")
    route: str = Field(..., description="'redis', 'mysql', 'milvus', or 'llm_direct'")
    sources: List[SourceInfo] = Field(default_factory=list)
    confidence: Optional[float] = None
    response_time_ms: float = 0.0
    token_usage: Dict[str, int] = Field(default_factory=dict)


class QueryLogResponse(BaseModel):
    """Historical query log entry."""
    query_id: int
    session_id: Optional[str]
    question: str
    question_type: str
    route: str
    found_in: Optional[str]
    answer: Optional[str]
    confidence: Optional[float]
    response_time_ms: int
    is_satisfied: Optional[bool]
    created_at: str


class FeedbackRequest(BaseModel):
    """Feedback submission request."""
    query_log_id: int = Field(..., description="FK to query_logs.id")
    rating: int = Field(..., ge=1, le=5, description="Rating on 1-5 scale")
    comment: Optional[str] = Field(default=None, max_length=1000, description="Free-text feedback")
