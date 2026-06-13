"""
Document management API endpoints — upload, ingest, list, delete.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import DocumentNotFoundError, RAGAppException
from app.core.logging import get_logger
from app.db.mysql import get_session
from app.models.pydantic.common import ErrorResponse
from app.models.pydantic.document import (
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
    IngestionRequest,
    IngestionResponse,
)
from app.models.sql.document import Document, DocumentChunk

logger = get_logger(__name__)

router = APIRouter(tags=["documents"])


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(..., description="Document files to upload"),
    metadata: Optional[str] = Form(default=None, description="JSON metadata string"),
    session: AsyncSession = Depends(get_session),
):
    """Upload one or more documents for ingestion.

    Supported formats: PDF, DOCX, TXT, MD.
    Files are saved and queued for ingestion.
    """
    import json
    import os
    from pathlib import Path

    upload_dir = Path("uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    docs_created = []

    for file in files:
        # Validate file type
        filename = file.filename or "unknown"
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ("pdf", "docx", "txt", "md"):
            raise HTTPException(
                status_code=422,
                detail={"error": "unsupported_format", "message": f"Unsupported file type: .{ext}"},
            )

        # Save file
        file_path = upload_dir / filename
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        # Parse metadata
        meta_dict = None
        if metadata:
            try:
                meta_dict = json.loads(metadata)
            except json.JSONDecodeError:
                pass

        # Create document record
        doc = Document(
            title=filename,
            source=str(file_path.resolve()),
            file_type=ext,
            status="pending",
            metadata_=meta_dict,
        )
        session.add(doc)
        await session.flush()

        docs_created.append(
            DocumentResponse(
                id=doc.id,
                title=doc.title,
                source=doc.source,
                file_type=doc.file_type,
                chunk_count=0,
                status=doc.status,
                metadata=meta_dict,
            )
        )

    await session.commit()

    return DocumentUploadResponse(
        documents=docs_created,
        message=f"{len(docs_created)} document(s) queued for ingestion",
    )


@router.post("/documents/ingest", response_model=IngestionResponse)
async def ingest_documents(
    body: IngestionRequest,
    session: AsyncSession = Depends(get_session),
):
    """Trigger the ingestion pipeline for pending documents."""
    from app.services.ingestion.pipeline import IngestionPipeline

    # Query documents to ingest
    conditions = [Document.status.in_(["pending", "parsed"])]
    if body.document_ids:
        conditions.append(Document.id.in_(body.document_ids))

    result = await session.execute(
        select(Document).where(*conditions)
    )
    docs = result.scalars().all()

    if not docs:
        return IngestionResponse(
            processed=0, failed=0, message="No pending documents to ingest"
        )

    pipeline = IngestionPipeline()
    results = await pipeline.run(docs, async_mode=body.async_mode)

    return IngestionResponse(
        processed=results["processed"],
        failed=results["failed"],
        details=results["details"],
        message=f"Processed {results['processed']} document(s), {results['failed']} failed",
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    page: int = 1,
    page_size: int = 20,
    status: Optional[str] = None,
    search: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """List documents with pagination and optional filtering."""
    conditions = []
    if status:
        conditions.append(Document.status == status)
    if search:
        conditions.append(Document.title.ilike(f"%{search}%"))

    # Count total
    count_query = select(func.count(Document.id)).where(*conditions)
    total_result = await session.execute(count_query)
    total = total_result.scalar() or 0

    # Fetch page
    docs_query = (
        select(Document)
        .where(*conditions)
        .order_by(Document.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    docs_result = await session.execute(docs_query)
    docs = docs_result.scalars().all()

    items = [
        DocumentResponse(
            id=d.id,
            title=d.title,
            source=d.source,
            file_type=d.file_type,
            chunk_count=d.chunk_count,
            status=d.status,
            metadata=d.metadata_,
            created_at=d.created_at.isoformat() if d.created_at else None,
            updated_at=d.updated_at.isoformat() if d.updated_at else None,
        )
        for d in docs
    ]

    return DocumentListResponse(items=items, total=total, page=page, page_size=page_size)


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get a document's details including its chunks."""
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "not_found", "message": f"Document {document_id} not found"},
        )

    chunks = [
        {
            "id": c.id,
            "chunk_index": c.chunk_index,
            "content": c.content,
            "token_count": c.token_count,
            "created_at": c.created_at.isoformat() if c.created_at else None,
        }
        for c in (doc.chunks or [])
    ]

    return DocumentDetailResponse(
        id=doc.id,
        title=doc.title,
        source=doc.source,
        file_type=doc.file_type,
        chunk_count=doc.chunk_count,
        status=doc.status,
        metadata=doc.metadata_,
        created_at=doc.created_at.isoformat() if doc.created_at else None,
        updated_at=doc.updated_at.isoformat() if doc.updated_at else None,
        chunks=chunks,
    )


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Remove a document and its chunks from MySQL and Milvus."""
    result = await session.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "not_found", "message": f"Document {document_id} not found"},
        )

    # Delete from Milvus
    try:
        from app.db.milvus import delete_by_document_ids
        delete_by_document_ids([document_id])
    except Exception as e:
        logger.warning("Failed to delete from Milvus", document_id=document_id, error=str(e))

    # Delete from MySQL (cascades to chunks)
    await session.delete(doc)
    await session.commit()

    return {"message": f"Document {document_id} deleted"}
