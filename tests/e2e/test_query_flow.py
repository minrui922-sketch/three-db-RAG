"""
End-to-end tests for the full query flow.

Tests the complete pipeline from API request to response.
These tests require the app server to be running (or use TestClient).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class TestQueryFlowE2E:
    """End-to-end query flow tests using FastAPI TestClient."""

    def test_health_endpoint(self):
        """Test that health endpoint returns successfully.

        Note: This test requires the app to be importable but the
        lifespan events (DB connections) will fail without real services.
        Use mock or skip in CI.
        """
        import pytest

        pytest.skip("E2E tests require running services — run manually with Docker Compose")

    def test_query_endpoint_structure(self):
        """Verify the expected query request/response structure."""
        from app.models.pydantic.query import QueryRequest, QueryResponse

        # Test request validation
        req = QueryRequest(question="测试问题？")
        assert req.question == "测试问题？"
        assert req.max_results == 5
        assert req.stream is False

        # Test response structure
        resp = QueryResponse(
            query_id="test-id",
            question="测试问题？",
            answer="测试答案",
            question_type="general",
            route="redis",
            sources=[],
            confidence=0.95,
            response_time_ms=12.5,
        )
        assert resp.route == "redis"
        assert resp.answer == "测试答案"

    def test_empty_question_rejected(self):
        """Test that empty questions are rejected at the schema level."""
        from app.models.pydantic.query import QueryRequest
        import pytest
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            QueryRequest(question="")
