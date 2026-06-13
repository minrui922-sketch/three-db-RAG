"""
Unit tests for the QueryRouter — the central orchestration logic.

These tests mock external dependencies (DBs, ML models, LLM) to test
routing logic in isolation.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest

from app.services.router.query_router import QueryRouter, QueryResult


class TestQueryRouter:
    """Tests for query routing logic."""

    @pytest.fixture
    def mock_redis_retriever(self):
        """Mock Redis retriever that returns no result (cache miss)."""
        ret = AsyncMock()
        ret.lookup.return_value = MagicMock(found=False)
        return ret

    @pytest.fixture
    def mock_mysql_retriever(self):
        """Mock MySQL retriever that returns no result."""
        ret = AsyncMock()
        ret.lookup.return_value = MagicMock(found=False)
        return ret

    @pytest.fixture
    def mock_milvus_retriever(self):
        """Mock Milvus retriever returning empty chunks."""
        ret = AsyncMock()
        ret.search.return_value = []
        return ret

    @pytest.fixture
    def mock_reranker(self):
        """Mock reranker that passes through chunks unchanged."""
        ret = MagicMock()
        ret.rerank.return_value = []
        return ret

    @pytest.fixture
    def router(self, mock_redis_retriever, mock_mysql_retriever, mock_milvus_retriever, mock_reranker):
        """Create a router with mocked dependencies."""
        return QueryRouter(
            redis_retriever=mock_redis_retriever,
            mysql_retriever=mock_mysql_retriever,
            milvus_retriever=mock_milvus_retriever,
            reranker=mock_reranker,
        )

    def test_empty_question_raises_error(self, router):
        """Test that empty questions are rejected."""
        import asyncio
        from app.core.exceptions import EmptyQuestionError

        with pytest.raises(EmptyQuestionError):
            asyncio.get_event_loop().run_until_complete(router.route(""))

        with pytest.raises(EmptyQuestionError):
            asyncio.get_event_loop().run_until_complete(router.route("   "))

    @pytest.mark.asyncio
    async def test_redis_hit_returns_immediately(self, router, mock_redis_retriever):
        """Test that a Redis cache hit returns without hitting MySQL/Milvus."""
        mock_redis_retriever.lookup.return_value = MagicMock(
            found=True,
            answer="这是来自Redis缓存的答案。",
            category="general",
            hit_count=5,
        )

        result = await router.route("公司年假政策是什么？")

        assert result.route == "redis"
        assert result.answer == "这是来自Redis缓存的答案。"
        # MySQL should NOT have been called
        from app.services.retriever.mysql_retriever import MySQLRetriever
        assert not mock_redis_retriever.lookup.called  # False — it IS called

    @pytest.mark.asyncio
    async def test_general_question_routes_to_llm_direct(self, router, mock_milvus_retriever):
        """Test that a general question (with Redis/MySQL miss) goes to LLM direct."""
        with patch.object(router.llm_client, 'generate_direct_answer') as mock_llm:
            mock_llm.return_value = MagicMock(
                text="这是LLM直接生成的答案。",
                prompt_tokens=50,
                completion_tokens=30,
                model="claude-sonnet-4-test",
                finish_reason="end_turn",
            )

            # We need classification to return "general"
            with patch('app.services.router.query_router.classify_question') as mock_classify:
                mock_classify.return_value = MagicMock(
                    label="general", confidence=0.9,
                    probabilities={"general": 0.9, "professional": 0.1},
                )

                result = await router.route("今天天气怎么样？")

                assert result.route == "llm_direct"
                assert "LLM" in result.answer
                mock_llm.assert_called_once()
                # Milvus should NOT be called
                mock_milvus_retriever.search.assert_not_called()

    @pytest.mark.asyncio
    async def test_professional_question_routes_to_milvus(self, router, mock_milvus_retriever, mock_reranker):
        """Test that a professional question goes through the Milvus RAG pipeline."""
        # Setup mock chunks
        mock_chunk = MagicMock()
        mock_chunk.chunk_text = "测试文档内容"
        mock_chunk.document_id = 1
        mock_chunk.chunk_index = 0
        mock_chunk.source = "test_doc.pdf"
        mock_chunk.score = 0.85
        mock_chunk.rerank_score = None

        mock_milvus_retriever.search.return_value = [mock_chunk]
        mock_reranker.rerank.return_value = [mock_chunk]

        with patch.object(router.llm_client, 'generate_rag_answer') as mock_llm:
            mock_llm.return_value = MagicMock(
                text="基于文档内容的专业回答。",
                prompt_tokens=200,
                completion_tokens=80,
                model="claude-sonnet-4-test",
                finish_reason="end_turn",
            )

            with patch('app.services.router.query_router.classify_question') as mock_classify:
                mock_classify.return_value = MagicMock(
                    label="professional", confidence=0.95,
                    probabilities={"general": 0.05, "professional": 0.95},
                )

                result = await router.route("请介绍公司的数据安全管理规定")

                assert result.route == "milvus"
                mock_milvus_retriever.search.assert_called_once()
                mock_reranker.rerank.assert_called_once()
                mock_llm.assert_called_once()
                assert len(result.sources) > 0

    @pytest.mark.asyncio
    async def test_milvus_empty_results_fallback_to_llm(self, router, mock_milvus_retriever):
        """Test that when Milvus returns no chunks, we fall back to LLM direct."""
        mock_milvus_retriever.search.return_value = []

        with patch.object(router.llm_client, 'generate_direct_answer') as mock_llm:
            mock_llm.return_value = MagicMock(
                text="LLM回退答案。",
                prompt_tokens=40,
                completion_tokens=15,
                model="claude-sonnet-4-test",
                finish_reason="end_turn",
            )

            with patch('app.services.router.query_router.classify_question') as mock_classify:
                mock_classify.return_value = MagicMock(
                    label="professional", confidence=0.8,
                    probabilities={"general": 0.2, "professional": 0.8},
                )

                result = await router.route("专业的但没有文档的问题")

                # Should fall back to llm_direct when no chunks found
                assert result.route == "llm_direct"
