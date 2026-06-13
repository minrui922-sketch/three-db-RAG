"""
Admin API endpoints — Q&A pair management, statistics, feedback.
"""

from datetime import date, datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import RAGAppException
from app.core.logging import get_logger
from app.db.mysql import get_session
from app.models.pydantic.admin import (
    FeedbackResponse,
    QAPairCreate,
    QAPairResponse,
    QAPairUpdate,
    StatsResponse,
)
from app.models.pydantic.query import FeedbackRequest
from app.models.sql.feedback import Feedback
from app.models.sql.qa_pair import QAPair
from app.models.sql.query_log import QueryLog
from app.models.sql.document import Document

logger = get_logger(__name__)

router = APIRouter(tags=["admin"])


# --- Q&A Pair Management ---


@router.post("/admin/qa-pairs", response_model=QAPairResponse, status_code=201)
async def create_qa_pair(
    body: QAPairCreate,
    session: AsyncSession = Depends(get_session),
):
    """Create a new Q&A pair in MySQL. Optionally warms Redis cache if priority=1."""
    qa = QAPair(
        question=body.question,
        answer=body.answer,
        category=body.category,
        tags=body.tags,
        priority=body.priority,
    )
    session.add(qa)
    await session.commit()
    await session.refresh(qa)

    # Warm Redis cache for high-priority items
    if body.priority == 1:
        try:
            from app.services.retriever.redis_retriever import get_redis_retriever
            retriever = get_redis_retriever()
            await retriever.cache_qa_pair(
                question=body.question,
                answer=body.answer,
                category=body.category,
            )
        except Exception as e:
            logger.warning("Failed to warm Redis cache", error=str(e))

    return QAPairResponse(
        id=qa.id,
        question=qa.question,
        answer=qa.answer,
        category=qa.category,
        tags=qa.tags,
        priority=qa.priority,
        is_active=qa.is_active,
        created_at=qa.created_at.isoformat() if qa.created_at else None,
        updated_at=qa.updated_at.isoformat() if qa.updated_at else None,
    )


@router.put("/admin/qa-pairs/{qa_id}", response_model=QAPairResponse)
async def update_qa_pair(
    qa_id: int,
    body: QAPairUpdate,
    session: AsyncSession = Depends(get_session),
):
    """Update an existing Q&A pair. Invalidates Redis cache if applicable."""
    result = await session.execute(select(QAPair).where(QAPair.id == qa_id))
    qa = result.scalar_one_or_none()

    if qa is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": f"QA pair {qa_id} not found"})

    # Update fields
    update_data = body.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(qa, field, value)

    await session.commit()
    await session.refresh(qa)

    # Invalidate Redis cache
    try:
        from app.services.retriever.redis_retriever import get_redis_retriever
        retriever = get_redis_retriever()
        await retriever.invalidate(qa.question)
    except Exception as e:
        logger.warning("Failed to invalidate Redis cache", error=str(e))

    # Re-cache if high priority
    if qa.priority == 1 and qa.is_active:
        try:
            from app.services.retriever.redis_retriever import get_redis_retriever
            retriever = get_redis_retriever()
            await retriever.cache_qa_pair(
                question=qa.question,
                answer=qa.answer,
                category=qa.category,
            )
        except Exception as e:
            logger.warning("Failed to re-cache in Redis", error=str(e))

    return QAPairResponse(
        id=qa.id,
        question=qa.question,
        answer=qa.answer,
        category=qa.category,
        tags=qa.tags,
        priority=qa.priority,
        is_active=qa.is_active,
        created_at=qa.created_at.isoformat() if qa.created_at else None,
        updated_at=qa.updated_at.isoformat() if qa.updated_at else None,
    )


@router.delete("/admin/qa-pairs/{qa_id}")
async def delete_qa_pair(
    qa_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Soft-delete a Q&A pair (sets is_active=False)."""
    result = await session.execute(select(QAPair).where(QAPair.id == qa_id))
    qa = result.scalar_one_or_none()

    if qa is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": f"QA pair {qa_id} not found"})

    # Invalidate Redis cache
    try:
        from app.services.retriever.redis_retriever import get_redis_retriever
        retriever = get_redis_retriever()
        await retriever.invalidate(qa.question)
    except Exception as e:
        logger.warning("Failed to invalidate Redis cache", error=str(e))

    qa.is_active = False
    await session.commit()

    return {"message": f"QA pair {qa_id} deactivated"}


# --- Feedback ---


@router.post("/admin/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    body: FeedbackRequest,
    session: AsyncSession = Depends(get_session),
):
    """Submit user feedback/rating for a query response."""
    # Verify query log exists
    q_result = await session.execute(
        select(QueryLog).where(QueryLog.id == body.query_log_id)
    )
    query_log = q_result.scalar_one_or_none()

    if query_log is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": f"Query log {body.query_log_id} not found"})

    feedback = Feedback(
        query_log_id=body.query_log_id,
        rating=body.rating,
        comment=body.comment,
    )
    session.add(feedback)

    # Update satisfaction flag on query log
    query_log.is_satisfied = body.rating >= 3

    await session.commit()
    await session.refresh(feedback)

    return FeedbackResponse(
        id=feedback.id,
        query_log_id=feedback.query_log_id,
        rating=feedback.rating,
        comment=feedback.comment,
        created_at=feedback.created_at.isoformat() if feedback.created_at else None,
    )


# --- Statistics ---


@router.get("/admin/stats", response_model=StatsResponse)
async def get_stats(
    session: AsyncSession = Depends(get_session),
):
    """Get system-wide usage statistics."""
    today = date.today()
    today_start = datetime(today.year, today.month, today.day)

    # Total queries
    total_result = await session.execute(select(func.count(QueryLog.id)))
    total_queries = total_result.scalar() or 0

    # Queries today
    today_result = await session.execute(
        select(func.count(QueryLog.id)).where(QueryLog.created_at >= today_start)
    )
    queries_today = today_result.scalar() or 0

    # Hit rates by route
    route_result = await session.execute(
        select(QueryLog.route, func.count(QueryLog.id)).group_by(QueryLog.route)
    )
    route_counts = dict(route_result.all())
    hit_rates = {}
    if total_queries > 0:
        for route in ["redis", "mysql", "milvus", "llm_direct"]:
            hit_rates[route] = round(route_counts.get(route, 0) / total_queries, 4)

    # Average response time
    avg_time_result = await session.execute(
        select(func.avg(QueryLog.response_time_ms))
    )
    avg_time = avg_time_result.scalar()
    avg_response_time_ms = round(float(avg_time), 2) if avg_time else 0.0

    # Satisfaction rate
    satisfied_result = await session.execute(
        select(func.count(QueryLog.id)).where(QueryLog.is_satisfied == True)
    )
    rated_result = await session.execute(
        select(func.count(QueryLog.id)).where(QueryLog.is_satisfied != None)
    )
    satisfied = satisfied_result.scalar() or 0
    rated = rated_result.scalar() or 0
    satisfaction_rate = round(satisfied / rated, 4) if rated > 0 else None

    # Documents indexed
    doc_count_result = await session.execute(
        select(func.count(Document.id)).where(Document.status == "indexed")
    )
    documents_indexed = doc_count_result.scalar() or 0

    # Total chunks
    chunk_count_result = await session.execute(
        select(func.sum(Document.chunk_count))
    )
    total_chunks = chunk_count_result.scalar() or 0

    return StatsResponse(
        total_queries=total_queries,
        queries_today=queries_today,
        hit_rates=hit_rates,
        avg_response_time_ms=avg_response_time_ms,
        satisfaction_rate=satisfaction_rate,
        documents_indexed=documents_indexed,
        total_chunks=total_chunks,
    )
