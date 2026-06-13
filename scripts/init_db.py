#!/usr/bin/env python3
"""
Initialize MySQL database schema.

Creates all tables defined in scripts/init_db.sql.
Can also be used to create tables from SQLAlchemy models.
"""

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy import text

from app.core.config import reload_settings
from app.db.mysql import init_mysql, close_mysql, get_session_ctx
from app.models.sql.base import Base
from app.models.sql.qa_pair import QAPair  # noqa: F401 — ensure model is registered
from app.models.sql.document import Document, DocumentChunk  # noqa: F401
from app.models.sql.query_log import QueryLog  # noqa: F401
from app.models.sql.feedback import Feedback  # noqa: F401


async def create_tables_from_sql():
    """Create tables from the init_db.sql file."""
    sql_path = Path(__file__).parent / "init_db.sql"

    if not sql_path.exists():
        print(f"SQL file not found: {sql_path}")
        return False

    sql_content = sql_path.read_text(encoding="utf-8")

    # Split by semicolons and execute each statement
    # Filter out comments and empty statements
    statements = []
    for stmt in sql_content.split(";"):
        stmt = stmt.strip()
        if stmt and not stmt.startswith("--") and not stmt.startswith("#"):
            # Skip USE statements and CREATE DATABASE
            if stmt.upper().startswith("USE ") or stmt.upper().startswith("CREATE DATABASE"):
                continue
            statements.append(stmt)

    async with get_session_ctx() as session:
        for stmt in statements:
            try:
                await session.execute(text(stmt))
            except Exception as e:
                print(f"  Warning (statement skipped): {e}")
        await session.commit()

    return True


async def create_tables_from_models():
    """Create all tables from SQLAlchemy ORM models."""
    from app.db.mysql import _engine
    if _engine is None:
        raise RuntimeError("MySQL engine not initialized")

    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Tables created from ORM models")


async def main():
    print("Initializing MySQL database...")

    # Load dev config
    reload_settings("dev")

    # Initialize MySQL connection
    await init_mysql()

    try:
        # Try SQL file first, then ORM models as fallback
        sql_ok = await create_tables_from_sql()
        if not sql_ok:
            print("SQL file not available, using ORM models...")
            await create_tables_from_models()
        else:
            print("Tables created from init_db.sql")

        # Verify tables
        async with get_session_ctx() as session:
            result = await session.execute(text("SHOW TABLES"))
            tables = [row[0] for row in result.all()]
            print(f"\nCreated tables: {', '.join(tables)}")

    finally:
        await close_mysql()

    print("\nDatabase initialization complete!")


if __name__ == "__main__":
    asyncio.run(main())
