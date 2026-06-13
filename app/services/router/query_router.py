"""
Query Router — central orchestration of the RAG Q&A pipeline.

Orchestrates the full query flow:
  1. BERT Classifier → general / professional
  2. Redis lookup (high-frequency cache)
  3. MySQL lookup (standard Q&A)
  4. Branch:
     - general → LLM direct answer (no vector search)
     - professional → BGE M3 → Milvus → Rerank → LLM with RAG
  5. Log query trace to MySQL
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import EmptyQuestionError, ServiceUnavailableError
from app.core.logging import get_logger
from app.db.mysql import get_session_ctx
from app.models.sql.query_log import QueryLog
from app.services.classifier.model import ClassificationResult, classify_question
from app.services.llm.client import GenerationResult, get_llm_client
from app.services.retriever.milvus_retriever import MilvusRetriever, get_milvus_retriever
from app.services.retriever.mysql_retriever import MySQLLookupResult, MySQLRetriever, get_mysql_retriever
from app.services.retriever.redis_retriever import RedisLookupResult, RedisRetriever, get_redis_retriever
from app.services.reranker.bge_reranker import BGEReranker, ChunkResult, get_reranker
from app.utils.timer import ResponseTimer

logger = get_logger(__name__)


@dataclass
class QueryResult:
    """Complete result of a processed query."""
    query_id: str
    question: str
    answer: str
    question_type: str          # "general" or "professional"
    route: str                  # "redis", "mysql", "milvus", "llm_direct"
    found_in: Optional[str]     # Which DB actually had the answer
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: Optional[float] = None
    response_time_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)


class QueryRouter:
    """Main query orchestration service.

    Coordinates the full flow: classify → redis → mysql → (rag or direct) → answer.
    """

    def __init__(
        self,
        redis_retriever: RedisRetriever | None = None,
        mysql_retriever: MySQLRetriever | None = None,
        milvus_retriever: MilvusRetriever | None = None,
        reranker: BGEReranker | None = None,
    ):
        self.redis_retriever = redis_retriever or get_redis_retriever()
        self.mysql_retriever = mysql_retriever or get_mysql_retriever()
        self.milvus_retriever = milvus_retriever or get_milvus_retriever()
        self.reranker = reranker or get_reranker()
        self.llm_client = get_llm_client()

    async def route(
        self,
        question: str,
        session_id: str | None = None,
        max_results: int = 5,
    ) -> QueryResult:
        """Process a question through the full Q&A pipeline.

        Args:
            question: The user's question text.
            session_id: Optional session identifier for analytics.
            max_results: Maximum number of document sources to return.

        Returns:
            QueryResult with answer, sources, and metadata.

        Raises:
            EmptyQuestionError: If question is empty.
        """
        # Validate input
        if not question or not question.strip():
            raise EmptyQuestionError()

        question = question.strip()
        timer = ResponseTimer()
        query_id = str(uuid.uuid4())

        # --- Step 1: Classification ---
        classification = classify_question(question)
        logger.info(
            "Question classified",
            query_id=query_id,
            type=classification.label,
            confidence=f"{classification.confidence:.3f}",
            preview=question[:80],
        )

        # --- Step 2: Redis lookup ---
        redis_result = await self.redis_retriever.lookup(question)
        if redis_result.found and redis_result.answer:
            logger.info("Redis hit", query_id=query_id, category=redis_result.category)
            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="redis",
                found_in="redis",
                answer=redis_result.answer,
                confidence=classification.confidence,
                response_time_ms=timer.stop(),
            )
            return QueryResult(
                query_id=query_id,
                question=question,
                answer=redis_result.answer,
                question_type=classification.label,
                route="redis",
                found_in="redis",
                sources=[],
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
            )

        # --- Step 3: MySQL lookup ---
        mysql_result = await self.mysql_retriever.lookup(
            question, category=classification.label
        )
        if mysql_result.found and mysql_result.answer:
            logger.info("MySQL hit", query_id=query_id, qa_id=mysql_result.qa_id)
            # Warm Redis cache if this was a high-relevance match
            if mysql_result.relevance_score > 0.7:
                await self.redis_retriever.cache_qa_pair(
                    question=mysql_result.question,
                    answer=mysql_result.answer,
                    category=mysql_result.category or "general",
                )

            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="mysql",
                found_in="mysql",
                answer=mysql_result.answer,
                confidence=classification.confidence,
                response_time_ms=timer.stop(),
            )
            return QueryResult(
                query_id=query_id,
                question=question,
                answer=mysql_result.answer,
                question_type=classification.label,
                route="mysql",
                found_in="mysql",
                sources=[],
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
            )

        # --- Step 4: Branch on question type ---
        if classification.label == "general":
            # General question → LLM direct (no vector search)
            logger.info("Routing to LLM direct", query_id=query_id, type="general")
            return await self._handle_llm_direct(
                query_id=query_id,
                session_id=session_id,
                question=question,
                classification=classification,
                timer=timer,
            )
        else:
            # Professional question → Milvus RAG pipeline
            logger.info("Routing to Milvus RAG", query_id=query_id, type="professional")
            return await self._handle_milvus_rag(
                query_id=query_id,
                session_id=session_id,
                question=question,
                classification=classification,
                max_results=max_results,
                timer=timer,
            )

    async def _handle_llm_direct(
        self,
        query_id: str,
        session_id: str | None,
        question: str,
        classification: ClassificationResult,
        timer: ResponseTimer,
    ) -> QueryResult:
        """Handle general daily questions via LLM direct (no RAG)."""
        try:
            gen_result = await self.llm_client.generate_direct_answer(question)

            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="llm_direct",
                found_in=None,
                answer=gen_result.text,
                confidence=classification.confidence,
                llm_model=gen_result.model,
                prompt_tokens=gen_result.prompt_tokens,
                completion_tokens=gen_result.completion_tokens,
                response_time_ms=timer.stop(),
            )

            return QueryResult(
                query_id=query_id,
                question=question,
                answer=gen_result.text,
                question_type=classification.label,
                route="llm_direct",
                found_in=None,
                sources=[],
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
                token_usage={
                    "prompt_tokens": gen_result.prompt_tokens,
                    "completion_tokens": gen_result.completion_tokens,
                },
            )

        except Exception as e:
            logger.error("LLM direct failed", query_id=query_id, error=str(e))
            # Graceful fallback
            fallback_msg = "抱歉，暂时无法处理您的问题，请稍后重试或联系IT支持。"
            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="llm_direct",
                found_in=None,
                answer=fallback_msg,
                confidence=classification.confidence,
                response_time_ms=timer.stop(),
            )
            return QueryResult(
                query_id=query_id,
                question=question,
                answer=fallback_msg,
                question_type=classification.label,
                route="llm_direct",
                found_in=None,
                sources=[],
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
            )

    async def _handle_milvus_rag(
        self,
        query_id: str,
        session_id: str | None,
        question: str,
        classification: ClassificationResult,
        max_results: int,
        timer: ResponseTimer,
    ) -> QueryResult:
        """Handle professional business questions via Milvus RAG pipeline."""
        try:
            # 1. Vector search in Milvus
            chunks = await self.milvus_retriever.search(
                question, top_k=20
            )

            if not chunks:
                # No relevant chunks found — fall back to LLM direct
                logger.warning(
                    "No Milvus results, falling back to LLM direct",
                    query_id=query_id,
                )
                return await self._handle_llm_direct(
                    query_id=query_id,
                    session_id=session_id,
                    question=question,
                    classification=classification,
                    timer=timer,
                )

            # 2. Re-rank chunks
            reranked_chunks = self.reranker.rerank(question, chunks)

            # 3. Build sources list
            sources = [
                {
                    "document_id": c.document_id,
                    "chunk_index": c.chunk_index,
                    "source": c.source,
                    "relevance": round(c.rerank_score or c.score, 4),
                    "preview": c.chunk_text[:200] + "..." if len(c.chunk_text) > 200 else c.chunk_text,
                }
                for c in reranked_chunks[:max_results]
            ]

            # 4. Generate answer via LLM with RAG context
            gen_result = await self.llm_client.generate_rag_answer(
                question, reranked_chunks
            )

            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="milvus",
                found_in="milvus",
                answer=gen_result.text,
                confidence=classification.confidence,
                llm_model=gen_result.model,
                prompt_tokens=gen_result.prompt_tokens,
                completion_tokens=gen_result.completion_tokens,
                response_time_ms=timer.stop(),
            )

            return QueryResult(
                query_id=query_id,
                question=question,
                answer=gen_result.text,
                question_type=classification.label,
                route="milvus",
                found_in="milvus",
                sources=sources,
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
                token_usage={
                    "prompt_tokens": gen_result.prompt_tokens,
                    "completion_tokens": gen_result.completion_tokens,
                },
            )

        except Exception as e:
            logger.error("Milvus RAG pipeline failed", query_id=query_id, error=str(e))
            fallback_msg = "抱歉，在处理您的专业问题时遇到了技术困难，请稍后重试或联系IT支持团队。"
            await self._log_query(
                query_id=query_id,
                session_id=session_id,
                question=question,
                question_type=classification.label,
                route="milvus",
                found_in=None,
                answer=fallback_msg,
                confidence=classification.confidence,
                response_time_ms=timer.stop(),
            )
            return QueryResult(
                query_id=query_id,
                question=question,
                answer=fallback_msg,
                question_type=classification.label,
                route="milvus",
                found_in=None,
                sources=[],
                confidence=classification.confidence,
                response_time_ms=timer.elapsed_ms,
            )

    async def _log_query(
        self,
        query_id: str,
        session_id: str | None,
        question: str,
        question_type: str,
        route: str,
        response_time_ms: float,
        found_in: str | None = None,
        answer: str | None = None,
        confidence: float | None = None,
        llm_model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        """Log the query trace to MySQL for analytics."""
        try:
            async with get_session_ctx() as session:
                log_entry = QueryLog(
                    session_id=session_id,
                    question=question[:2000],  # Truncate very long questions
                    question_type=question_type,
                    route=route,
                    found_in=found_in,
                    answer=answer[:5000] if answer else None,
                    confidence=confidence,
                    llm_model=llm_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    response_time_ms=int(response_time_ms),
                )
                session.add(log_entry)
                await session.commit()
                logger.debug("Query logged to MySQL", query_id=query_id, route=route)
        except Exception as e:
            logger.error("Failed to log query", query_id=query_id, error=str(e))
            # Non-fatal — don't block the response for logging failures


# --- Module-level convenience ---

_global_router: Optional[QueryRouter] = None


def get_router() -> QueryRouter:
    """Get or create the global QueryRouter instance."""
    global _global_router
    if _global_router is None:
        _global_router = QueryRouter()
    return _global_router
