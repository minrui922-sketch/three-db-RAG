"""
BGE Reranker Service — cross-encoder re-ranking for retrieved chunks.

BGE-Reranker-v2-M3 is a cross-encoder model that scores (query, document) pairs,
producing more accurate relevance scores than bi-encoder similarity.

Reference: https://huggingface.co/BAAI/bge-reranker-v2-m3

The reranker takes top_k=20 chunks from Milvus and re-ranks them to top_k=5,
significantly improving answer quality by filtering out superficially similar
but semantically irrelevant chunks.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ChunkResult:
    """A single chunk result from retrieval."""
    chunk_text: str
    document_id: int
    chunk_index: int
    source: str
    score: float  # Initial similarity score
    rerank_score: Optional[float] = None  # Score after re-ranking


class BGEReranker:
    """BGE-Reranker-v2-M3 cross-encoder for re-ranking retrieved chunks."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        top_k: int | None = None,
    ):
        settings = get_settings()
        rerank_config = settings.reranker

        self.model_name = model_name or rerank_config.model_name
        self.device = device or rerank_config.device
        self.top_k = top_k if top_k is not None else rerank_config.top_k

        self._model = None
        self._tokenizer = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Lazy-load the reranker model."""
        if self._loaded:
            return

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            logger.info("Loading BGE reranker model", model=self.model_name, device=self.device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._loaded = True
            logger.info("BGE reranker model loaded")
        except Exception as e:
            logger.error("Failed to load reranker model", error=str(e))
            # Reranker is optional — system can function without it
            logger.warning("Reranker unavailable — will skip re-ranking step")
            self._model = None
            self._tokenizer = None
            self._loaded = True  # Mark as loaded to avoid repeated attempts

    @torch.inference_mode()
    def rerank(self, query: str, chunks: List[ChunkResult]) -> List[ChunkResult]:
        """Re-rank chunks using cross-encoder scoring.

        Args:
            query: The user's question.
            chunks: Retrieved chunks sorted by initial similarity score.

        Returns:
            Chunks re-sorted by cross-encoder relevance scores (descending).
            Only returns top_k results.
        """
        self._ensure_loaded()

        if not chunks:
            return []

        if len(chunks) == 1:
            chunks[0].rerank_score = chunks[0].score
            return chunks

        # If reranker failed to load, return original order
        if self._model is None or self._tokenizer is None:
            logger.warning("Skipping rerank — model not available")
            for c in chunks[:self.top_k]:
                c.rerank_score = c.score
            return chunks[:self.top_k]

        try:
            # Build (query, chunk) pairs
            pairs = [(query, c.chunk_text) for c in chunks]

            # Tokenize
            inputs = self._tokenizer(
                pairs,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            # Score
            outputs = self._model(**inputs)
            scores = outputs.logits.squeeze(-1).cpu().numpy()

            # Handle single-score case
            if scores.ndim == 0:
                scores = scores.reshape(1)

            # Assign rerank scores
            for chunk, score in zip(chunks, scores):
                chunk.rerank_score = float(score)

            # Sort by score descending
            chunks.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)

            result = chunks[:self.top_k]
            logger.debug(
                "Reranked chunks",
                before_count=len(chunks),
                after_count=len(result),
                top_score=result[0].rerank_score if result else 0,
            )
            return result

        except Exception as e:
            logger.error("Reranking failed, returning original order", error=str(e))
            for c in chunks[:self.top_k]:
                c.rerank_score = c.score
            return chunks[:self.top_k]


# --- Module-level convenience ---

_global_reranker: Optional[BGEReranker] = None


def get_reranker() -> BGEReranker:
    """Get or create the global BGE reranker instance."""
    global _global_reranker
    if _global_reranker is None:
        _global_reranker = BGEReranker()
    return _global_reranker


def rerank_chunks(query: str, chunks: List[ChunkResult]) -> List[ChunkResult]:
    """Convenience function: rerank retrieved chunks."""
    return get_reranker().rerank(query, chunks)
