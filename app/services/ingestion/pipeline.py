"""
Document Ingestion Pipeline — orchestrates the full ingestion flow:

  Parse → Chunk → Embed → Store (MySQL + Milvus)

Handles:
  - Multi-format document parsing
  - Hybrid chunking (sliding window + recursive split)
  - BGE-M3 embedding generation
  - Storage in both MySQL (metadata + chunks) and Milvus (vectors)
  - Status tracking throughout the pipeline
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.db.milvus import insert_chunks as insert_milvus_chunks
from app.db.mysql import get_session_ctx
from app.models.sql.document import Document, DocumentChunk
from app.services.embedding.bge_m3 import embed_documents
from app.services.ingestion.chunker import Chunk, DocumentChunker
from app.services.ingestion.parser import DocumentParser

logger = get_logger(__name__)


@dataclass
class IngestionStats:
    """Statistics from an ingestion run."""
    processed: int = 0
    failed: int = 0
    details: List[Dict[str, Any]] = field(default_factory=list)


class IngestionPipeline:
    """End-to-end document ingestion orchestrator.

    Flows:
      1. Parse document → extract raw text
      2. Chunk text → split into semantic segments
      3. Embed chunks → generate BGE-M3 vectors
      4. Store → MySQL (document + chunks) + Milvus (vectors)
    """

    def __init__(
        self,
        chunker: DocumentChunker | None = None,
        parser: DocumentParser | None = None,
    ):
        self.parser = parser or DocumentParser()
        self.chunker = chunker or DocumentChunker()

    async def run(
        self,
        documents: List[Document],
        async_mode: bool = True,
    ) -> Dict[str, Any]:
        """Run the ingestion pipeline for a list of documents.

        Args:
            documents: List of Document ORM objects to process.
            async_mode: If True, runs each step without blocking.

        Returns:
            Dict with keys: processed, failed, details.
        """
        stats = IngestionStats()

        for doc in documents:
            try:
                await self._process_document(doc)
                stats.processed += 1
                stats.details.append({
                    "document_id": doc.id,
                    "title": doc.title,
                    "status": "indexed",
                    "chunks": doc.chunk_count,
                })
                logger.info("Document ingested successfully", doc_id=doc.id, title=doc.title)
            except Exception as e:
                stats.failed += 1
                stats.details.append({
                    "document_id": doc.id,
                    "title": doc.title,
                    "status": "failed",
                    "error": str(e),
                })
                logger.error("Document ingestion failed", doc_id=doc.id, title=doc.title, error=str(e))

                # Mark document as failed
                async with get_session_ctx() as session:
                    db_doc = await session.get(Document, doc.id)
                    if db_doc:
                        db_doc.status = "failed"
                        await session.commit()

        return {
            "processed": stats.processed,
            "failed": stats.failed,
            "details": stats.details,
        }

    async def _process_document(self, doc: Document) -> None:
        """Process a single document through the full pipeline.

        Steps: parse → chunk → store chunks in MySQL → embed → store vectors in Milvus
        """
        # Step 1: Update status → parsing
        await self._update_status(doc.id, "parsing")

        # Step 2: Parse the document
        if not doc.source:
            raise ValueError(f"Document {doc.id} has no source file path")

        parsed = self.parser.parse(doc.source)
        raw_content = parsed["content"]

        if not raw_content or not raw_content.strip():
            raise ValueError(f"Document {doc.id} has no extractable text content")

        # Save raw content
        await self._update_document(doc.id, {
            "raw_content": raw_content,
            "title": parsed.get("title") or doc.title,
            "status": "parsed",
        })

        # Step 3: Chunk the text
        await self._update_status(doc.id, "chunking")
        chunks = self.chunker.chunk(raw_content)

        if not chunks:
            raise ValueError(f"Document {doc.id} produced no chunks")

        # Step 4: Store chunks in MySQL
        await self._update_status(doc.id, "embedding")
        await self._store_chunks_mysql(doc.id, chunks)

        # Step 5: Generate embeddings
        chunk_texts = [c.content for c in chunks]
        embeddings = embed_documents(chunk_texts)

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Embedding count mismatch: {embeddings.shape[0]} vs chunks {len(chunks)}"
            )

        # Step 6: Store embeddings in Milvus
        await self._store_chunks_milvus(
            doc.id, doc.title, chunks, embeddings
        )

        # Step 7: Update document status to indexed
        await self._update_document(doc.id, {
            "status": "indexed",
            "chunk_count": len(chunks),
        })

    async def _store_chunks_mysql(self, document_id: int, chunks: List[Chunk]) -> None:
        """Store chunk metadata in MySQL document_chunks table."""
        async with get_session_ctx() as session:
            for chunk in chunks:
                db_chunk = DocumentChunk(
                    document_id=document_id,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    chunk_hash=chunk.chunk_hash,
                )
                session.add(db_chunk)
            await session.commit()

        logger.debug("Chunks stored in MySQL", doc_id=document_id, count=len(chunks))

    async def _store_chunks_milvus(
        self,
        document_id: int,
        source: str,
        chunks: List[Chunk],
        embeddings,
    ) -> None:
        """Store chunk vectors in Milvus."""
        import numpy as np

        milvus_data = []
        now_ts = int(time.time())

        for i, chunk in enumerate(chunks):
            embedding_vec = embeddings[i]

            # Ensure it's a list of floats
            if isinstance(embedding_vec, np.ndarray):
                embedding_vec = embedding_vec.tolist()
            elif hasattr(embedding_vec, "tolist"):
                embedding_vec = embedding_vec.tolist()

            milvus_data.append({
                "chunk_text": chunk.content[:8192],  # Truncate to max VARCHAR length
                "embedding": embedding_vec,
                "document_id": document_id,
                "chunk_index": chunk.index,
                "source": source[:512],
                "category": "",
                "created_at": now_ts,
            })

        insert_milvus_chunks(milvus_data)
        logger.debug("Chunks stored in Milvus", doc_id=document_id, count=len(milvus_data))

    async def _update_status(self, document_id: int, status: str) -> None:
        """Update only the status field of a document."""
        await self._update_document(document_id, {"status": status})

    async def _update_document(self, document_id: int, fields: Dict[str, Any]) -> None:
        """Update document fields in MySQL."""
        async with get_session_ctx() as session:
            doc = await session.get(Document, document_id)
            if doc:
                for key, value in fields.items():
                    setattr(doc, key, value)
                await session.commit()

    async def ingest_from_file(
        self,
        file_path: str,
        title: str | None = None,
    ) -> int:
        """Convenience method: ingest a single file directly.

        Creates a Document record, then processes it.

        Args:
            file_path: Path to the document file.
            title: Optional document title. Uses filename if not provided.

        Returns:
            The document ID.
        """
        import os
        from pathlib import Path

        fp = Path(file_path)
        title = title or fp.name

        async with get_session_ctx() as session:
            doc = Document(
                title=title,
                source=str(fp.resolve()),
                file_type=fp.suffix.lower().lstrip("."),
                status="pending",
            )
            session.add(doc)
            await session.commit()
            await session.refresh(doc)
            doc_id = doc.id

        await self._process_document(doc)
        return doc_id
