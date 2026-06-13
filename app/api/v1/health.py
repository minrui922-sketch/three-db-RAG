"""
Health check endpoint — verifies all services are connected.
"""

import time

from fastapi import APIRouter

from app.core.exceptions import ServiceUnavailableError
from app.db.milvus import get_collection
from app.db.mysql import _async_session_factory as mysql_ready
from app.db.redis import get_redis
from app.models.pydantic.common import HealthResponse

router = APIRouter(tags=["health"])

# Track app start time for uptime
_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check health of all backend services.

    Returns status of each service and overall system health.
    """
    services = {}

    # Check MySQL
    try:
        if mysql_ready is not None:
            async with mysql_ready() as session:
                await session.execute(
                    __import__("sqlalchemy").text("SELECT 1")
                )
            services["mysql"] = "connected"
        else:
            services["mysql"] = "not_initialized"
    except Exception:
        services["mysql"] = "disconnected"

    # Check Redis
    try:
        redis = await get_redis()
        await redis.ping()
        services["redis"] = "connected"
    except Exception:
        services["redis"] = "disconnected"

    # Check Milvus
    try:
        collection = get_collection()
        collection.num_entities
        services["milvus"] = "connected"
    except Exception:
        services["milvus"] = "disconnected"

    # Check LLM
    from app.services.llm.client import get_llm_client
    try:
        llm = get_llm_client()
        if llm.api_key:
            services["llm"] = "configured"
        else:
            services["llm"] = "no_api_key"
    except Exception:
        services["llm"] = "disconnected"

    # Check classifier
    try:
        from app.services.classifier.model import get_classifier
        get_classifier()
        services["classifier"] = "loaded"
    except Exception:
        services["classifier"] = "not_loaded"

    # Determine overall status
    critical_services = ["mysql", "redis", "milvus"]
    degraded = any(
        services.get(s, "disconnected") == "disconnected"
        for s in critical_services
    )

    overall = "degraded" if degraded else "healthy"

    uptime = time.time() - _start_time

    return HealthResponse(
        status=overall,
        services=services,
        version="1.0.0",
        uptime_seconds=round(uptime, 2),
    )
