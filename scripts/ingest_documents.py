#!/usr/bin/env python3
"""
Bulk document ingestion script.

Usage:
  python scripts/ingest_documents.py --dir ./sample_docs/
  python scripts/ingest_documents.py --file document.pdf
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import reload_settings
from app.db.mysql import init_mysql, close_mysql
from app.db.redis import init_redis, close_redis
from app.db.milvus import init_milvus, close_milvus
from app.services.ingestion.pipeline import IngestionPipeline


async def ingest_directory(dir_path: Path):
    """Ingest all supported documents in a directory."""
    pipeline = IngestionPipeline()

    supported = {"pdf", "docx", "txt", "md"}
    files = [f for f in dir_path.iterdir() if f.suffix.lower().lstrip(".") in supported]

    if not files:
        print(f"No supported documents found in {dir_path}")
        return

    print(f"Found {len(files)} document(s) to ingest\n")

    results = {"processed": 0, "failed": 0, "details": []}

    for fp in sorted(files):
        print(f"  Ingesting: {fp.name} ... ", end="", flush=True)
        try:
            doc_id = await pipeline.ingest_from_file(str(fp))
            print(f"OK (id={doc_id})")
            results["processed"] += 1
            results["details"].append({"file": fp.name, "doc_id": doc_id, "status": "ok"})
        except Exception as e:
            print(f"FAILED: {e}")
            results["failed"] += 1
            results["details"].append({"file": fp.name, "status": "failed", "error": str(e)})

    print(f"\nDone! Processed: {results['processed']}, Failed: {results['failed']}")


async def ingest_file(file_path: Path):
    """Ingest a single document."""
    pipeline = IngestionPipeline()
    print(f"Ingesting: {file_path.name} ...")
    doc_id = await pipeline.ingest_from_file(str(file_path))
    print(f"Done! Document ID: {doc_id}")


async def main():
    parser = argparse.ArgumentParser(description="Bulk document ingestion")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", type=str, help="Directory containing documents")
    group.add_argument("--file", type=str, help="Single document file to ingest")
    args = parser.parse_args()

    # Load config and init services
    reload_settings("dev")
    await init_mysql()
    await init_redis()
    await init_milvus()

    try:
        if args.dir:
            await ingest_directory(Path(args.dir))
        elif args.file:
            await ingest_file(Path(args.file))
    finally:
        await close_milvus()
        await close_redis()
        await close_mysql()


if __name__ == "__main__":
    asyncio.run(main())
