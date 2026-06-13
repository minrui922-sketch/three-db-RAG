#!/usr/bin/env python3
"""
Latency and performance benchmark for the RAG Q&A pipeline.

Tests each retrieval route and reports p50/p95/p99 latency.
"""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import reload_settings
from app.db.mysql import init_mysql, close_mysql
from app.db.redis import init_redis, close_redis
from app.db.milvus import init_milvus, close_milvus
from app.services.router.query_router import QueryRouter


# Test questions covering different routes
BENCHMARK_QUESTIONS = [
    # Expected Redis hits (high-frequency general)
    "公司年假政策是什么？",
    # Expected MySQL hits (standard Q&A)
    "公司食堂的开放时间是什么？",
    # Expected LLM direct (general but not in DB)
    "公司附近有什么好吃的餐厅推荐吗？",
    # Expected Milvus RAG (professional, needs docs indexed)
    "请介绍一下公司的数据安全管理规定",
]


async def run_benchmarks(router: QueryRouter, iterations: int = 5):
    """Run benchmark iterations for each test question."""
    results = {}

    for question in BENCHMARK_QUESTIONS:
        latencies = []
        routes = []

        print(f"\nBenchmarking: '{question[:50]}...'")
        for i in range(iterations):
            start = time.perf_counter()
            result = await router.route(question)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)
            routes.append(result.route)
            print(f"  Run {i+1}: {elapsed_ms:.0f}ms [{result.route}]")

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95_idx = int(len(latencies) * 0.95)
        p99_idx = int(len(latencies) * 0.99)
        p95 = latencies[min(p95_idx, len(latencies) - 1)]
        p99 = latencies[min(p99_idx, len(latencies) - 1)]

        # Most common route
        route_counts = {}
        for r in routes:
            route_counts[r] = route_counts.get(r, 0) + 1
        most_common_route = max(route_counts, key=route_counts.get)

        results[question] = {
            "p50_ms": round(p50, 1),
            "p95_ms": round(p95, 1),
            "p99_ms": round(p99, 1),
            "avg_ms": round(statistics.mean(latencies), 1),
            "min_ms": round(min(latencies), 1),
            "max_ms": round(max(latencies), 1),
            "route": most_common_route,
            "iterations": iterations,
        }

    return results


async def main():
    parser = argparse.ArgumentParser(description="RAG pipeline benchmark")
    parser.add_argument("--iterations", type=int, default=3, help="Iterations per question")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file")
    args = parser.parse_args()

    print("=" * 60)
    print("Enterprise RAG Q&A System — Benchmark")
    print("=" * 60)

    # Init services
    reload_settings("dev")
    await init_mysql()
    await init_redis()
    await init_milvus()

    try:
        router = QueryRouter()
        results = await run_benchmarks(router, iterations=args.iterations)

        # Summary
        print("\n" + "=" * 60)
        print("Summary")
        print("=" * 60)

        all_latencies = []
        for q, r in results.items():
            print(f"\n{q[:60]}")
            print(f"  Route:  {r['route']}")
            print(f"  Avg:    {r['avg_ms']:.0f}ms")
            print(f"  P50:    {r['p50_ms']:.0f}ms")
            print(f"  P95:    {r['p95_ms']:.0f}ms")
            print(f"  P99:    {r['p99_ms']:.0f}ms")
            all_latencies.append(r["avg_ms"])

        print(f"\nOverall avg latency: {statistics.mean(all_latencies):.0f}ms")

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\nResults saved to {args.output}")

    finally:
        await close_milvus()
        await close_redis()
        await close_mysql()


if __name__ == "__main__":
    import argparse
    asyncio.run(main())
