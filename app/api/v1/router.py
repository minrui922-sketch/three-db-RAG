"""
API v1 router — aggregates all v1 endpoint modules.
"""

from fastapi import APIRouter

from app.api.v1 import admin, documents, health, query

router = APIRouter(prefix="/api/v1")

router.include_router(health.router)
router.include_router(query.router)
router.include_router(documents.router)
router.include_router(admin.router)
