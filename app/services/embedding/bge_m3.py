"""
BGE M3 Embedding Service.

BGE-M3 is a multilingual, multi-functional embedding model from BAAI.
It produces 1024-dimension dense vectors suitable for semantic similarity search.

Reference: https://huggingface.co/BAAI/bge-m3

The model supports:
  - Dense embeddings (1024-dim) — used for Milvus vector search
  - Sparse embeddings (lexical) — optional, not used in current pipeline
  - ColBERT-style multi-vector — optional, not used in current pipeline

For queries, BGE-M3 requires the instruction prefix:
  "Represent this sentence for searching relevant passages: "
"""

import numpy as np
from typing import List, Optional

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger

logger = get_logger(__name__)

# BGE-M3 query instruction (from model documentation)
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Global model singleton
_model = None


class BGEM3Embedding:
    """BGE-M3 embedding service wrapping sentence-transformers."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        normalize: bool = True,
    ):
        settings = get_settings()
        embed_config = settings.embedding

        self.model_name = model_name or embed_config.model_name
        self.device = device or embed_config.device
        self.normalize = normalize if normalize is not None else embed_config.normalize
        self._model = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Lazy-load the model on first use."""
        if self._loaded:
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading BGE-M3 embedding model", model=self.model_name, device=self.device)
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            # Warm up the model with a dummy embedding
            _ = self._model.encode(
                "Warm up",
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
            )
            self._loaded = True
            logger.info("BGE-M3 embedding model loaded successfully")
        except Exception as e:
            logger.error("Failed to load BGE-M3 model", error=str(e))
            raise EmbeddingError(f"Failed to load BGE-M3 model: {e}") from e

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query with the BGE-M3 query instruction.

        Args:
            query: The user's question text.

        Returns:
            np.ndarray of shape (1024,) — the normalized embedding vector.
        """
        self._ensure_loaded()

        # Apply query instruction prefix
        instructed_query = f"{QUERY_INSTRUCTION}{query}"

        try:
            embedding = self._model.encode(
                instructed_query,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embedding.astype(np.float32)
        except Exception as e:
            logger.error("Failed to embed query", error=str(e))
            raise EmbeddingError(f"Failed to embed query: {e}") from e

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed multiple document chunks (no query instruction).

        Note: Document chunks do NOT get the query instruction prefix.

        Args:
            texts: List of document chunk texts.
            batch_size: Batch size for encoding.

        Returns:
            np.ndarray of shape (N, 1024) — normalized embedding vectors.
        """
        self._ensure_loaded()

        if not texts:
            return np.array([], dtype=np.float32).reshape(0, 1024)

        try:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
                batch_size=batch_size,
            )
            return embeddings.astype(np.float32)
        except Exception as e:
            logger.error("Failed to embed documents", error=str(e), count=len(texts))
            raise EmbeddingError(f"Failed to embed documents: {e}") from e

    @property
    def dim(self) -> int:
        """Embedding dimension (1024 for BGE-M3)."""
        return 1024


# --- Module-level convenience functions ---

_global_embedder: Optional[BGEM3Embedding] = None


def get_embedder() -> BGEM3Embedding:
    """Get or create the global BGE-M3 embedder instance."""
    global _global_embedder
    if _global_embedder is None:
        _global_embedder = BGEM3Embedding()
    return _global_embedder


def embed_query(query: str) -> np.ndarray:
    """Convenience function: embed a single query."""
    return get_embedder().embed_query(query)


def embed_documents(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Convenience function: embed multiple documents."""
    return get_embedder().embed_documents(texts, batch_size=batch_size)
