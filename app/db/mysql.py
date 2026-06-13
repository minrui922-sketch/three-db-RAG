"""
MySQL async connection setup using SQLAlchemy async engine.

Provides session factory and dependency injection helper.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Global engine and session factory
_engine = None
_async_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all ORM models."""
    pass


async def init_mysql() -> None:
    """Initialize MySQL async engine and session factory.

    Call once at application startup.
    """
    global _engine, _async_session_factory

    settings = get_settings()
    mysql_config = settings.mysql

    dsn = (
        f"mysql+asyncmy://{mysql_config.user}:{mysql_config.password}"
        f"@{mysql_config.host}:{mysql_config.port}/{mysql_config.database}"
        f"?charset=utf8mb4"
    )

    _engine = create_async_engine(
        dsn,
        pool_size=mysql_config.pool_size,
        max_overflow=mysql_config.max_overflow,
        pool_recycle=mysql_config.pool_recycle,
        echo=mysql_config.echo,
        pool_pre_ping=True,
    )

    _async_session_factory = async_sessionmaker(
        _engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    logger.info(
        "MySQL engine initialized",
        host=mysql_config.host,
        port=mysql_config.port,
        database=mysql_config.database,
    )


async def close_mysql() -> None:
    """Close MySQL engine connection pool.

    Call at application shutdown.
    """
    global _engine
    if _engine:
        await _engine.dispose()
        _engine = None
        logger.info("MySQL engine disposed")


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: yields an async MySQL session.

    Usage:
        @app.get("/")
        async def endpoint(session: AsyncSession = Depends(get_session)):
            ...
    """
    if _async_session_factory is None:
        raise RuntimeError("MySQL not initialized. Call init_mysql() first.")

    async with _async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()


@asynccontextmanager
async def get_session_ctx() -> AsyncGenerator[AsyncSession, None]:
    """Context manager version for use outside FastAPI dependency injection.

    Usage:
        async with get_session_ctx() as session:
            result = await session.execute(...)
    """
    if _async_session_factory is None:
        raise RuntimeError("MySQL not initialized. Call init_mysql() first.")

    async with _async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()
