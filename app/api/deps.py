"""
FastAPI dependency injection — provides shared services and DB sessions.
"""

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.mysql import get_session as get_mysql_session
from app.services.classifier.model import BertClassifier, get_classifier
from app.services.embedding.bge_m3 import BGEM3Embedding, get_embedder
from app.services.llm.client import LLMClient, get_llm_client
from app.services.reranker.bge_reranker import BGEReranker, get_reranker
from app.services.retriever.milvus_retriever import MilvusRetriever, get_milvus_retriever
from app.services.retriever.mysql_retriever import MySQLRetriever, get_mysql_retriever
from app.services.retriever.redis_retriever import RedisRetriever, get_redis_retriever
from app.services.router.query_router import QueryRouter, get_router


# --- Database ---


def get_db() -> AsyncSession:
    """FastAPI dependency: yields async MySQL session."""
    # This is an async generator — FastAPI handles it via Depends()
    # We use an async generator wrapper
    async def _get_db():
        async for session in get_mysql_session():
            yield session

    return _get_db()


# --- Services ---


def get_classifier_service() -> BertClassifier:
    """Get the BERT classifier service."""
    return get_classifier()


def get_embedder_service() -> BGEM3Embedding:
    """Get the BGE M3 embedding service."""
    return get_embedder()


def get_reranker_service() -> BGEReranker:
    """Get the BGE reranker service."""
    return get_reranker()


def get_llm_service() -> LLMClient:
    """Get the LLM client service."""
    return get_llm_client()


# --- Retrievers ---


def get_redis_retriever_service() -> RedisRetriever:
    """Get the Redis retriever service."""
    return get_redis_retriever()


def get_mysql_retriever_service() -> MySQLRetriever:
    """Get the MySQL retriever service."""
    return get_mysql_retriever()


def get_milvus_retriever_service() -> MilvusRetriever:
    """Get the Milvus retriever service."""
    return get_milvus_retriever()


# --- Router ---


def get_query_router() -> QueryRouter:
    """Get the main query router."""
    return get_router()
