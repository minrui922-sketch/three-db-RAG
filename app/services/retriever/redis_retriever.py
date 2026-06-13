"""
Redis Retriever — fastest lookup layer for high-frequency Q&A.

Lookup strategy:
  1. Exact match: SHA-256 hash of normalized question
  2. Alias match: lowercase normalized question (handles slight phrasing variants)
  3. Increment hit counter for analytics
"""

import hashlib
from dataclasses import dataclass
from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.redis import (
    KEY_QA_HIGHFREQ,
    KEY_QA_ALIAS,
    KEY_QA_HITCOUNTS,
    cache_json,
    get_cached_json,
    get_redis,
    make_alias_key,
    make_highfreq_key,
)
from app.utils.text import normalize_lowercase, normalize_question, sha256_hash

logger = get_logger(__name__)


@dataclass
class RedisLookupResult:
    """Result of a Redis Q&A lookup."""
    found: bool
    question: str
    answer: Optional[str]
    category: Optional[str]
    hit_count: int
    route: str = "redis"


class RedisRetriever:
    """Redis high-frequency Q&A cache retriever."""

    def __init__(self):
        settings = get_settings()
        self._highfreq_ttl = settings.redis.highfreq_ttl_seconds

    async def lookup(self, question: str) -> RedisLookupResult:
        """Look up a question in Redis cache.

        Tries exact match first, then alias (fuzzy) match.

        Args:
            question: The normalized user question.

        Returns:
            RedisLookupResult with answer if found.
        """
        redis = await get_redis()
        normalized = normalize_question(question)
        question_hash = sha256_hash(normalized)

        # Step 1: Exact match via SHA-256 key
        exact_key = make_highfreq_key(question_hash)
        result = await get_cached_json(exact_key)

        if result:
            # Increment hit counter
            await redis.zincrby(KEY_QA_HITCOUNTS, 1, question_hash)
            await redis.expire(exact_key, self._highfreq_ttl)

            # Update hit_count in the cached data
            new_count = result.get("hit_count", 0) + 1
            result["hit_count"] = new_count
            await cache_json(exact_key, result, ttl=self._highfreq_ttl)

            logger.debug("Redis exact match hit", hash=question_hash[:16])
            return RedisLookupResult(
                found=True,
                question=result.get("question", question),
                answer=result.get("answer"),
                category=result.get("category"),
                hit_count=new_count,
            )

        # Step 2: Alias / fuzzy match
        normalized_lower = normalize_lowercase(question)
        alias_key = make_alias_key(normalized_lower)
        alias_target = await redis.get(alias_key)

        if alias_target:
            # Alias points to a canonical question hash
            canonical_key = make_highfreq_key(alias_target)
            result = await get_cached_json(canonical_key)

            if result:
                await redis.zincrby(KEY_QA_HITCOUNTS, 1, alias_target)
                await redis.expire(canonical_key, self._highfreq_ttl)

                logger.debug("Redis alias match hit", alias=normalized_lower[:32])
                return RedisLookupResult(
                    found=True,
                    question=result.get("question", question),
                    answer=result.get("answer"),
                    category=result.get("category"),
                    hit_count=result.get("hit_count", 0) + 1,
                )

        logger.debug("Redis miss", question_hash=question_hash[:16])
        return RedisLookupResult(
            found=False,
            question=question,
            answer=None,
            category=None,
            hit_count=0,
        )

    async def cache_qa_pair(
        self,
        question: str,
        answer: str,
        category: str = "general",
        ttl: Optional[int] = None,
    ) -> None:
        """Cache a Q&A pair in Redis.

        Args:
            question: The question text.
            answer: The answer text.
            category: Question category.
            ttl: TTL in seconds. Uses configured default if not specified.
        """
        if ttl is None:
            ttl = self._highfreq_ttl

        normalized = normalize_question(question)
        question_hash = sha256_hash(normalized)

        data = {
            "question": normalized,
            "answer": answer,
            "category": category,
            "hit_count": 0,
        }

        exact_key = make_highfreq_key(question_hash)
        await cache_json(exact_key, data, ttl=ttl)

        # Also create alias for lowercase variant
        normalized_lower = normalize_lowercase(question)
        alias_key = make_alias_key(normalized_lower)
        redis = await get_redis()
        await redis.setex(alias_key, ttl, question_hash)

        logger.debug("Cached QA pair in Redis", hash=question_hash[:16])

    async def invalidate(self, question: str) -> None:
        """Remove a cached Q&A pair from Redis.

        Args:
            question: The question text to invalidate.
        """
        redis = await get_redis()
        normalized = normalize_question(question)
        question_hash = sha256_hash(normalized)

        exact_key = make_highfreq_key(question_hash)
        await redis.delete(exact_key)

        normalized_lower = normalize_lowercase(question)
        alias_key = make_alias_key(normalized_lower)
        await redis.delete(alias_key)

        await redis.zrem(KEY_QA_HITCOUNTS, question_hash)
        logger.debug("Invalidated Redis cache", question_hash=question_hash[:16])

    async def get_top_questions(self, n: int = 20) -> list[tuple[str, float]]:
        """Get the top-N most-hit questions from Redis.

        Args:
            n: Number of top questions to return.

        Returns:
            List of (question_hash, hit_count) tuples sorted by count descending.
        """
        redis = await get_redis()
        results = await redis.zrevrange(KEY_QA_HITCOUNTS, 0, n - 1, withscores=True)
        return results  # type: ignore[return-value]


# --- Module-level convenience ---

_global_redis_retriever: Optional[RedisRetriever] = None


def get_redis_retriever() -> RedisRetriever:
    """Get or create the global Redis retriever instance."""
    global _global_redis_retriever
    if _global_redis_retriever is None:
        _global_redis_retriever = RedisRetriever()
    return _global_redis_retriever
