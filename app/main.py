"""
Enterprise RAG Q&A System — FastAPI application entry point.

Lifespan events handle:
  - Startup: Initialize DB connections, load ML models, create Milvus collection
  - Shutdown: Close DB connections, release resources

Auto-detects service availability and falls back to Demo mode if any service
(MySQL/Redis/Milvus/Claude API key) is unavailable.
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import router as v1_router
from app.core.config import Settings, get_settings, reload_settings
from app.core.exceptions import RAGAppException
from app.core.logging import get_logger, setup_logging
from app.db.mysql import close_mysql, init_mysql
from app.db.redis import close_redis, init_redis
from app.db.milvus import close_milvus, init_milvus

logger = get_logger(__name__)

# Global flag: True if full production services are available
SERVICES_READY = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan — handles startup and shutdown events."""
    global SERVICES_READY

    logger.info("=" * 60)
    logger.info("Enterprise RAG Q&A System starting up...")
    logger.info("=" * 60)

    # Load configuration
    settings = reload_settings()
    logger.info("Configuration loaded", name=settings.app.name, version=settings.app.version)

    # Setup structured logging
    setup_logging()

    # Initialize databases
    startup_errors = []

    try:
        await init_mysql()
        logger.info("MySQL ✓")
    except Exception as e:
        startup_errors.append(("mysql", str(e)))
        logger.warning(f"MySQL ✗ — {e}")

    try:
        await init_redis()
        logger.info("Redis ✓")
    except Exception as e:
        startup_errors.append(("redis", str(e)))
        logger.warning(f"Redis ✗ — {e}")

    try:
        await init_milvus()
        logger.info("Milvus ✓")
    except Exception as e:
        startup_errors.append(("milvus", str(e)))
        logger.warning(f"Milvus ✗ — {e}")

    # Check API key
    if not settings.llm.api_key:
        startup_errors.append(("llm_api_key", "LLM_API_KEY not configured"))
        logger.warning("LLM API key ✗ — LLM calls will fail")

    if startup_errors:
        SERVICES_READY = False
        logger.warning(
            f"⚠ {len(startup_errors)} service(s) unavailable — running in DEMO MODE",
            errors=dict(startup_errors),
        )
        logger.info("Demo mode: all answers simulated, no external deps required")
    else:
        SERVICES_READY = True
        logger.info("✓ All services ready — production mode")

    logger.info("Application ready — accepting requests")
    yield

    # Shutdown
    logger.info("Shutting down...")
    try: await close_mysql()
    except Exception: pass
    try: await close_redis()
    except Exception: pass
    try: await close_milvus()
    except Exception: pass
    logger.info("Shutdown complete")


# --- Create FastAPI app ---

app = FastAPI(
    title="Enterprise RAG Q&A System",
    description="企业内部RAG问答系统 — 双知识库分级匹配 + RAG增强检索",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# --- Middleware ---

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Exception handlers ---

@app.exception_handler(RAGAppException)
async def rag_app_exception_handler(request: Request, exc: RAGAppException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": type(exc).__name__, "message": exc.message, "detail": exc.detail},
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", error=str(exc), path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": "An unexpected error occurred"},
    )

# --- Static files (frontend) ---

frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

# --- API Routes ---

app.include_router(v1_router)

# --- Root ---

@app.get("/")
async def root():
    settings = get_settings()
    return {
        "name": settings.app.name,
        "version": settings.app.version,
        "mode": "demo" if not SERVICES_READY else "production",
        "docs": "/docs",
        "frontend": "/app",
        "endpoints": {
            "query": "/api/v1/query",
            "health": "/api/v1/health",
            "admin_stats": "/api/v1/admin/stats",
        },
    }

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return JSONResponse(content=None, status_code=204)
