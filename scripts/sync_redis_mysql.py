#!/usr/bin/env python3
"""
Synchronize Redis high-frequency cache with MySQL Q&A pairs.

This script should be run periodically (via cron) to:
  1. Pull all priority=1 (high-frequency) active Q&A pairs from MySQL
  2. Update/create corresponding entries in Redis
  3. Evict stale Redis entries not in the current high-frequency set
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import reload_settings
from app.db.mysql import init_mysql, close_mysql, get_session_ctx
from app.db.redis import init_redis, close_redis, get_redis, KEY_QA_HITCOUNTS
from app.models.sql.qa_pair import QAPair
from app.services.retriever.redis_retriever import RedisRetriever, get_redis_retriever
from app.utils.text import sha256_hash, normalize_question

from sqlalchemy import select


async def sync_redis_from_mysql():
    """Sync Redis cache with MySQL high-frequency Q&A pairs."""
    retriever = get_redis_retriever()
    redis = await get_redis()

    # Step 1: Get all active high-frequency Q&A pairs from MySQL
    async with get_session_ctx() as session:
        result = await session.execute(
            select(QAPair).where(
                QAPair.is_active == True,
                QAPair.priority == 1,
            )
        )
        highfreq_pairs = result.scalars().all()

    print(f"Found {len(highfreq_pairs)} high-frequency Q&A pairs in MySQL")

    # Step 2: Sync each to Redis
    current_hashes = set()
    synced = 0

    for qa in highfreq_pairs:
        question_hash = sha256_hash(normalize_question(qa.question))
        current_hashes.add(question_hash)

        await retriever.cache_qa_pair(
            question=qa.question,
            answer=qa.answer,
            category=qa.category,
        )
        synced += 1

    print(f"Synced {synced} Q&A pairs to Redis cache")

    # Step 3: Identify and remove stale entries
    # Get all current highfreq keys from Redis
    stale_count = 0
    cursor = 0

    # Scan for highfreq keys
    prefix = "qa:highfreq:"
    while True:
        cursor, keys = await redis.scan(cursor, match=f"{prefix}*", count=100)
        for key in keys:
            # Extract hash from key
            key_hash = key.replace(prefix, "")
            if key_hash not in current_hashes:
                await redis.delete(key)
                # Also remove from hitcounts sorted set
                await redis.zrem(KEY_QA_HITCOUNTS, key_hash)
                stale_count += 1

        if cursor == 0:
            break

    if stale_count > 0:
        print(f"Evicted {stale_count} stale entries from Redis")

    print("Sync complete!")


async def main():
    print("Redis-MySQL sync started...\n")

    reload_settings("dev")
    await init_mysql()
    await init_redis()

    try:
        await sync_redis_from_mysql()
    finally:
        await close_redis()
        await close_mysql()


if __name__ == "__main__":
    asyncio.run(main())
