"""
Redis async connection pool setup.

Provides client factory and key-pattern helpers.
"""

import json
from typing import Any, Optional

import redis.asyncio as aioredis
from redis.asyncio import Redis

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Key pattern constants
KEY_QA_HIGHFREQ = "qa:highfreq:{hash}"
KEY_QA_ALIAS = "qa:alias:{normalized}"
KEY_QA_HITCOUNTS = "qa:hitcounts"
KEY_SESSION = "session:{session_id}"
KEY_RATE_LIMIT = "ratelimit:{ip}"

# Global pool
_pool: Optional[aioredis.ConnectionPool] = None
_client: Optional[Redis] = None


def _build_redis_url() -> str:
    """Build Redis connection URL from settings."""
    settings = get_settings()
    redis_config = settings.redis

    password_part = f":{redis_config.password}@" if redis_config.password else ""
    return (
        f"redis://{password_part}{redis_config.host}:{redis_config.port}/{redis_config.db}"
    )


async def init_redis() -> None:
    """Initialize Redis connection pool.

    Call once at application startup.
    """
    global _pool, _client

    settings = get_settings()
    redis_config = settings.redis

    url = _build_redis_url()

    _pool = aioredis.ConnectionPool.from_url(
        url,
        max_connections=redis_config.pool_max_connections,
        socket_timeout=redis_config.socket_timeout,
        decode_responses=True,
    )
    _client = Redis(connection_pool=_pool)

    # Verify connection
    await _client.ping()
    logger.info(
        "Redis pool initialized",
        host=redis_config.host,
        port=redis_config.port,
    )


async def close_redis() -> None:
    """Close Redis connection pool.

    Call at application shutdown.
    """
    global _pool, _client
    if _client:
        await _client.close()
        _client = None
        _pool = None
        logger.info("Redis pool closed")


async def get_redis() -> Redis:
    """Get the Redis client instance.

    Returns:
        Async Redis client.

    Raises:
        RuntimeError: If Redis not initialized.
    """
    if _client is None:
        raise RuntimeError("Redis not initialized. Call init_redis() first.")
    return _client


# --- Key helper functions ---


def make_highfreq_key(question_hash: str) -> str:
    """Build Redis key for a high-frequency QA entry."""
    return KEY_QA_HIGHFREQ.format(hash=question_hash)


def make_alias_key(normalized_question: str) -> str:
    """Build Redis key for a question alias."""
    return KEY_QA_ALIAS.format(normalized=normalized_question)


def make_session_key(session_id: str) -> str:
    """Build Redis key for a user session."""
    return KEY_SESSION.format(session_id=session_id)


def make_ratelimit_key(client_ip: str) -> str:
    """Build Redis key for rate limiting."""
    return KEY_RATE_LIMIT.format(ip=client_ip)


# --- Convenience functions ---


async def cache_json(
    key: str, data: dict, ttl: Optional[int] = None
) -> None:
    """Cache a JSON-serializable dict in Redis.

    Args:
        key: Redis key.
        data: Dict to JSON-serialize.
        ttl: Optional TTL in seconds. If None, no expiry.
    """
    client = await get_redis()
    value = json.dumps(data, ensure_ascii=False)
    if ttl:
        await client.setex(key, ttl, value)
    else:
        await client.set(key, value)


async def get_cached_json(key: str) -> Optional[dict]:
    """Retrieve and deserialize a cached JSON dict.

    Returns:
        Dict if found and valid JSON, None otherwise.
    """
    client = await get_redis()
    value = await client.get(key)
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        logger.warning("Corrupted JSON in Redis", key=key)
        return None
