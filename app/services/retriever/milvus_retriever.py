"""
Milvus Retriever — vector similarity search against the document chunk collection.

Flow:
  1. Accept user question
  2. Generate BGE-M3 embedding
  3. Search Milvus collection for top_k most similar chunks
  4. Return ranked ChunkResult list
"""

from dataclasses import dataclass
from typing import List

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.milvus import get_collection, get_search_params
from app.services.embedding.bge_m3 import embed_query
from app.services.reranker.bge_reranker import ChunkResult

logger = get_logger(__name__)


class MilvusRetriever:
    """Milvus vector database retriever for RAG."""

    def __init__(self, top_k: int | None = None):
        settings = get_settings()
        milvus_config = settings.milvus
        self.top_k = top_k if top_k is not None else milvus_config.search_params.get("top_k", 20)
        self._search_params = get_search_params()

    async def search(self, question: str, top_k: int | None = None) -> List[ChunkResult]:
        """Search Milvus for chunks semantically similar to the question.

        Args:
            question: The user's question text.
            top_k: Number of top results to return. Overrides default if provided.

        Returns:
            List of ChunkResult sorted by similarity score descending.
        """
        k = top_k if top_k is not None else self.top_k

        # Step 1: Generate embedding for the query
        logger.debug("Generating embedding for Milvus search")
        query_embedding = embed_query(question)

        # Step 2: Search Milvus
        collection = get_collection()

        try:
            search_results = collection.search(
                data=[query_embedding.tolist()],
                anns_field="embedding",
                param=self._search_params,
                limit=k,
                output_fields=[
                    "chunk_text",
                    "document_id",
                    "chunk_index",
                    "source",
                ],
            )

            # Step 3: Format results
            chunks: List[ChunkResult] = []
            if search_results and search_results[0]:
                for hit in search_results[0]:
                    entity = hit.entity
                    chunks.append(
                        ChunkResult(
                            chunk_text=entity.get("chunk_text", ""),
                            document_id=entity.get("document_id", 0),
                            chunk_index=entity.get("chunk_index", 0),
                            source=entity.get("source", ""),
                            score=float(hit.distance),
                        )
                    )

            logger.debug(
                "Milvus search complete",
                question_preview=question[:50],
                top_k=k,
                found=len(chunks),
            )
            return chunks

        except Exception as e:
            logger.error("Milvus search failed", error=str(e))
            # Return empty results on failure — caller should handle gracefully
            return []


# --- Module-level convenience ---

_global_milvus_retriever: MilvusRetriever | None = None


def get_milvus_retriever(top_k: int | None = None) -> MilvusRetriever:
    """Get or create the global Milvus retriever instance."""
    global _global_milvus_retriever
    if _global_milvus_retriever is None:
        _global_milvus_retriever = MilvusRetriever(top_k=top_k)
    return _global_milvus_retriever
