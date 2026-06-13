"""
Query API endpoints — main Q&A interface.
"""

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from app.api.deps import get_query_router
from app.core.exceptions import EmptyQuestionError, RAGAppException
from app.core.logging import get_logger
from app.db.mysql import get_session
from app.models.pydantic.common import ErrorResponse
from app.models.pydantic.query import (
    FeedbackRequest,
    QueryLogResponse,
    QueryRequest,
    QueryResponse,
)
from app.models.sql.feedback import Feedback
from app.models.sql.query_log import QueryLog
from app.services.router.query_router import QueryRouter
from app.services.router.demo_router import get_demo_router, QueryResult as DemoQueryResult

logger = get_logger(__name__)

router = APIRouter(tags=["query"])


@router.get("/query")
async def query_usage():
    """Return API usage instructions for the /query endpoint.

    This handles browser GET requests — the actual Q&A endpoint is POST.
    """
    return {
        "endpoint": "/api/v1/query",
        "method": "POST",
        "description": "企业内部RAG问答接口 — 提交问题，返回AI生成的答案",
        "request_body": {
            "question": "string (必填) — 用户问题，最大2000字符",
            "session_id": "string (可选) — 会话ID，用于关联多轮对话",
            "max_results": "integer (可选, 默认5) — 返回的文档来源数量",
            "stream": "boolean (可选, 默认false) — 是否使用SSE流式响应",
        },
        "example": {
            "curl": 'curl -X POST http://localhost:8000/api/v1/query -H "Content-Type: application/json" -d \'{"question":"公司年假政策是什么？"}\'',
            "python": '''
import requests
response = requests.post(
    "http://localhost:8000/api/v1/query",
    json={"question": "公司年假政策是什么？"}
)
print(response.json())
'''.strip(),
        },
        "streaming_endpoint": "/api/v1/query/stream",
        "docs": "/docs",
    }


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def ask_question(
    body: QueryRequest,
):
    """Main Q&A endpoint — auto-selects demo mode if services unavailable."""
    import app.main as main_app

    try:
        if main_app.SERVICES_READY:
            # Full production pipeline
            from app.api.deps import get_query_router
            router_service = get_query_router()
            result = await router_service.route(
                question=body.question,
                session_id=body.session_id,
                max_results=body.max_results,
            )
        else:
            # Demo mode — no external services required
            demo = get_demo_router()
            result = await demo.route(
                question=body.question,
                session_id=body.session_id,
                max_results=body.max_results,
            )

        return QueryResponse(
            query_id=result.query_id,
            question=result.question,
            answer=result.answer,
            question_type=result.question_type,
            route=result.route,
            sources=result.sources,
            confidence=result.confidence,
            response_time_ms=result.response_time_ms,
            token_usage=result.token_usage,
        )

    except EmptyQuestionError as e:
        raise HTTPException(status_code=422, detail={"error": "empty_question", "message": e.message})
    except RAGAppException as e:
        raise HTTPException(status_code=e.status_code, detail={"error": type(e).__name__, "message": e.message})
    except Exception as e:
        logger.error("Unexpected error in /query", error=str(e))
        raise HTTPException(status_code=500, detail={"error": "internal_error", "message": "An unexpected error occurred"})


@router.post("/query/stream")
async def ask_question_stream(
    body: QueryRequest,
):
    """Streaming Q&A endpoint — auto-detects demo mode."""
    import app.main as main_app
    import asyncio

    async def event_generator():
        try:
            question = body.question.strip()
            if not question:
                yield {"event": "error", "data": json.dumps({"message": "Question cannot be empty"}, ensure_ascii=False)}
                return

            if main_app.SERVICES_READY:
                # Full production streaming pipeline
                from app.services.classifier.model import classify_question
                from app.services.retriever.redis_retriever import get_redis_retriever
                from app.services.retriever.mysql_retriever import get_mysql_retriever
                from app.services.llm.client import get_llm_client

                yield {"event": "status", "data": json.dumps({"stage": "classifying", "message": "正在分析问题类型..."}, ensure_ascii=False)}
                classification = classify_question(question)
                yield {"event": "classified", "data": json.dumps({"type": classification.label, "confidence": round(classification.confidence, 3)}, ensure_ascii=False)}

                yield {"event": "retrieving", "data": json.dumps({"route": "redis", "message": "检索 Redis 缓存..."}, ensure_ascii=False)}
                redis_result = await get_redis_retriever().lookup(question)
                if redis_result.found and redis_result.answer:
                    for ch in redis_result.answer:
                        yield {"event": "token", "data": json.dumps({"content": ch}, ensure_ascii=False)}
                        await asyncio.sleep(0.01)
                    yield {"event": "done", "data": json.dumps({"route": "redis", "question_type": classification.label}, ensure_ascii=False)}
                    return

                yield {"event": "retrieving", "data": json.dumps({"route": "mysql", "message": "检索 MySQL 标准库..."}, ensure_ascii=False)}
                mysql_result = await get_mysql_retriever().lookup(question, category=classification.label)
                if mysql_result.found and mysql_result.answer:
                    for ch in mysql_result.answer:
                        yield {"event": "token", "data": json.dumps({"content": ch}, ensure_ascii=False)}
                        await asyncio.sleep(0.01)
                    yield {"event": "done", "data": json.dumps({"route": "mysql", "question_type": classification.label}, ensure_ascii=False)}
                    return

                llm = get_llm_client()
                if classification.label == "general":
                    yield {"event": "generating", "data": json.dumps({"route": "llm_direct", "message": "LLM 直接生成..."}, ensure_ascii=False)}
                    async for token in llm.generate_direct_answer_stream(question):
                        yield {"event": "token", "data": json.dumps({"content": token}, ensure_ascii=False)}
                else:
                    yield {"event": "retrieving", "data": json.dumps({"route": "milvus", "message": "BGE-M3 向量检索..."}, ensure_ascii=False)}
                    from app.services.retriever.milvus_retriever import get_milvus_retriever
                    from app.services.reranker.bge_reranker import get_reranker
                    chunks = await get_milvus_retriever().search(question, top_k=20)
                    if chunks:
                        chunks = get_reranker().rerank(question, chunks)
                        yield {"event": "generating", "data": json.dumps({"route": "milvus", "message": "RAG 生成中..."}, ensure_ascii=False)}
                        async for token in llm.generate_rag_answer_stream(question, chunks):
                            yield {"event": "token", "data": json.dumps({"content": token}, ensure_ascii=False)}
                    else:
                        async for token in llm.generate_direct_answer_stream(question):
                            yield {"event": "token", "data": json.dumps({"content": token}, ensure_ascii=False)}
                yield {"event": "done", "data": json.dumps({"question_type": classification.label}, ensure_ascii=False)}

            else:
                # Demo mode — animated pipeline + real LLM if available
                from app.services.router.demo_router import get_demo_router, _classify_by_keywords

                # Step 1: classify (fast, no I/O)
                yield {"event": "status", "data": json.dumps({"stage": "classifying", "message": "🔍 正在分析问题类型..."}, ensure_ascii=False)}
                await asyncio.sleep(0.2)
                qtype, conf = _classify_by_keywords(question)
                yield {"event": "classified", "data": json.dumps({"type": qtype, "confidence": round(conf, 3), "label": "🧠 专业业务问题" if qtype == "professional" else "📋 通用日常问题"}, ensure_ascii=False)}

                # Step 2-4: search stages (animated)
                stages = [("redis", "⚡ 检索 Redis 高频缓存..."), ("mysql", "🗄️ 检索 MySQL 标准问答库...")]
                if qtype == "professional":
                    stages.append(("milvus", "🧠 BGE-M3 向量检索 Milvus..."))

                for route_name, msg in stages:
                    yield {"event": "retrieving", "data": json.dumps({"route": route_name, "message": msg}, ensure_ascii=False)}
                    await asyncio.sleep(0.15)

                # Step 5: generate answer (may call real LLM, could be slow)
                yield {"event": "generating", "data": json.dumps({"route": "llm", "message": "✨ 正在生成回答（可能调用 DeepSeek API）..."}, ensure_ascii=False)}
                demo = get_demo_router()
                result = await demo.route(question)

                route = result.route
                qtype = result.question_type

                # Stream answer character by character
                for i, ch in enumerate(result.answer):
                    yield {"event": "token", "data": json.dumps({"content": ch}, ensure_ascii=False)}
                    if i % 5 == 0:
                        await asyncio.sleep(0.005)

                yield {"event": "done", "data": json.dumps({"route": route, "question_type": qtype, "mode": "demo"}, ensure_ascii=False)}

        except Exception as e:
            logger.error("Streaming error", error=str(e))
            yield {"event": "error", "data": json.dumps({"message": str(e)}, ensure_ascii=False)}

    return EventSourceResponse(event_generator())


@router.get("/query/{query_log_id}", response_model=QueryLogResponse)
async def get_query_log(
    query_log_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Retrieve a historical query log by its ID."""
    result = await session.execute(
        select(QueryLog).where(QueryLog.id == query_log_id)
    )
    log_entry = result.scalar_one_or_none()

    if log_entry is None:
        raise HTTPException(status_code=404, detail={"error": "not_found", "message": f"Query log {query_log_id} not found"})

    return QueryLogResponse(
        query_id=log_entry.id,
        session_id=log_entry.session_id,
        question=log_entry.question,
        question_type=log_entry.question_type,
        route=log_entry.route,
        found_in=log_entry.found_in,
        answer=log_entry.answer,
        confidence=log_entry.confidence,
        response_time_ms=log_entry.response_time_ms,
        is_satisfied=log_entry.is_satisfied,
        created_at=log_entry.created_at.isoformat() if log_entry.created_at else None,
    )
