"""
Document Chunker — Sliding Window + Recursive Character Splitting.

Implements a two-strategy chunking approach:

1. Recursive Character Splitting (for documents < threshold):
   - Splits by semantic boundaries: paragraphs → sentences → words → characters
   - Maintains chunk_overlap for context continuity
   - Optimized for Chinese text with Chinese-aware separators

2. Sliding Window Splitting (for long documents >= threshold):
   - Uses a sliding window with configurable window_size and stride
   - Ensures no context boundary loss in very long documents
   - Produces overlapping windows for comprehensive coverage

Post-processing:
  - Merges chunks shorter than min_chunk_length into neighbors
  - Computes SHA-256 hash for deduplication
  - Estimates token counts
"""

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A single document chunk."""
    index: int
    content: str
    token_count: int
    chunk_hash: str
    metadata: Dict[str, str] | None = None


class DocumentChunker:
    """Hybrid chunker: recursive split for normal docs, sliding window for long docs."""

    # Chinese-aware separators (in order of priority)
    SEPARATORS = [
        "\n\n",     # Paragraphs
        "\n",       # Line breaks
        "。",       # Chinese period
        "；",       # Chinese semicolon
        "！",       # Chinese exclamation
        "？",       # Chinese question mark
        "，",       # Chinese comma
        ".",        # English period
        ";",        # English semicolon
        "!",        # English exclamation
        "?",        # English question mark
        ",",        # English comma
        " ",        # Space
        "",         # Character-level
    ]

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        sliding_window_size: int | None = None,
        sliding_stride: int | None = None,
        min_chunk_length: int | None = None,
        long_doc_threshold: int | None = None,
    ):
        settings = get_settings()
        chunk_config = settings.chunking

        self.chunk_size = chunk_size or chunk_config.chunk_size
        self.chunk_overlap = chunk_overlap or chunk_config.chunk_overlap
        self.sliding_window_size = sliding_window_size or chunk_config.sliding_window_size
        self.sliding_stride = sliding_stride or chunk_config.sliding_stride
        self.min_chunk_length = min_chunk_length or chunk_config.min_chunk_length
        self.long_doc_threshold = long_doc_threshold or chunk_config.long_doc_threshold

    def chunk(self, text: str, strategy: str | None = None) -> List[Chunk]:
        """Chunk text into segments based on strategy.

        Args:
            text: The document text to chunk.
            strategy: 'recursive_character' or 'sliding_window'.
                      Auto-selects based on text length if None.

        Returns:
            List of Chunk objects with index, content, hash, and token count.
        """
        if not text or not text.strip():
            return []

        text_length = len(text)

        # Auto-select strategy based on document length
        if strategy is None:
            strategy = (
                "sliding_window"
                if text_length >= self.long_doc_threshold
                else "recursive_character"
            )

        logger.info(
            "Chunking document",
            text_length=text_length,
            strategy=strategy,
            chunk_size=self.chunk_size,
        )

        if strategy == "sliding_window":
            raw_chunks = self._sliding_window_split(text)
        else:
            raw_chunks = self._recursive_character_split(text)

        # Post-process: merge short chunks, compute hashes, estimate tokens
        processed_chunks = self._post_process(raw_chunks)

        logger.info(
            "Chunking complete",
            num_chunks=len(processed_chunks),
            avg_length=sum(len(c.content) for c in processed_chunks) / max(len(processed_chunks), 1),
        )

        return processed_chunks

    def _recursive_character_split(self, text: str) -> List[str]:
        """Recursively split text by the most appropriate separator.

        Implements the standard recursive character text splitting algorithm
        with Chinese-language-aware separators.

        Args:
            text: Text to split.

        Returns:
            List of chunk text strings.
        """
        return self._split_text(text, self.SEPARATORS)

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the provided separators hierarchy.

        Args:
            text: Text to split.
            separators: Remaining separators to try (from most to least specific).

        Returns:
            List of chunk text strings.
        """
        # Get the next separator to try
        separator = separators[0] if separators else ""
        remaining_seps = separators[1:] if len(separators) > 1 else []

        chunks = []

        if separator:
            # Split by the current separator
            splits = text.split(separator) if separator else list(text)

            current_chunk = ""
            for split in splits:
                # If adding this split would exceed chunk_size, finalize current chunk
                if current_chunk and len(current_chunk) + len(separator) + len(split) > self.chunk_size:
                    chunks.append(current_chunk.strip())

                    # Keep overlap portion
                    if self.chunk_overlap > 0 and len(current_chunk) > self.chunk_overlap:
                        current_chunk = current_chunk[-self.chunk_overlap:] + separator + split
                    else:
                        current_chunk = split
                else:
                    if current_chunk:
                        current_chunk += separator + split
                    else:
                        current_chunk = split

                # If the current chunk itself is too large, recurse
                if len(current_chunk) > self.chunk_size:
                    if remaining_seps:
                        sub_chunks = self._split_text(current_chunk, remaining_seps)
                        chunks.extend(sub_chunks[:-1])
                        current_chunk = sub_chunks[-1]
                    else:
                        # No more separators — force split by character
                        while len(current_chunk) > self.chunk_size:
                            chunks.append(current_chunk[:self.chunk_size].strip())
                            current_chunk = current_chunk[self.chunk_size - self.chunk_overlap:]

            if current_chunk.strip():
                chunks.append(current_chunk.strip())
        else:
            # No separators — character-level split
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunk = text[i:i + self.chunk_size]
                if chunk.strip():
                    chunks.append(chunk.strip())

        return chunks

    def _sliding_window_split(self, text: str) -> List[str]:
        """Split long text using a sliding window approach.

        For very long documents (>50K chars), recursive splitting can produce
        poor chunk boundaries. The sliding window ensures even coverage with
        predictable overlap.

        Args:
            text: Long document text.

        Returns:
            List of chunk text strings.
        """
        chunks = []
        window_size = self.sliding_window_size
        stride = self.sliding_stride

        text_length = len(text)

        for start in range(0, text_length, stride):
            end = min(start + window_size, text_length)
            chunk_text = text[start:end].strip()

            # Try to find a better boundary near the end
            if end < text_length:
                # Look for a natural boundary (paragraph or sentence end)
                search_start = max(start, end - 100)
                for sep in ["\n\n", "\n", "。", ". ", "；", "！", "？"]:
                    last_sep = chunk_text.rfind(sep)
                    if last_sep > len(chunk_text) * 0.7:  # Only use if reasonable
                        chunk_text = chunk_text[:last_sep + len(sep)]
                        break

            if chunk_text:
                chunks.append(chunk_text)

            if end >= text_length:
                break

        return chunks

    def _post_process(self, raw_chunks: List[str]) -> List[Chunk]:
        """Post-process raw chunks: merge small ones, compute hashes, estimate tokens.

        Args:
            raw_chunks: Raw text chunks from splitting.

        Returns:
            List of processed Chunk objects.
        """
        # Step 1: Merge chunks shorter than min_chunk_length
        merged = self._merge_short_chunks(raw_chunks)

        # Step 2: Create Chunk objects with hashes and token estimates
        chunks = []
        for i, text in enumerate(merged):
            chunk_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            token_count = self._estimate_tokens(text)

            chunks.append(
                Chunk(
                    index=i,
                    content=text,
                    token_count=token_count,
                    chunk_hash=chunk_hash,
                )
            )

        return chunks

    def _merge_short_chunks(self, chunks: List[str]) -> List[str]:
        """Merge chunks that are too short into their neighbors.

        Args:
            chunks: Raw text chunks.

        Returns:
            Merged chunks list.
        """
        if len(chunks) <= 1:
            return chunks

        merged = []
        i = 0

        while i < len(chunks):
            current = chunks[i]

            # If current is too short, try to merge with next
            if len(current) < self.min_chunk_length and i + 1 < len(chunks):
                # Merge with next chunk
                combined = current + "\n\n" + chunks[i + 1]
                merged.append(combined)
                i += 2
            # If current is too short and it's the last chunk, merge with previous
            elif len(current) < self.min_chunk_length and i == len(chunks) - 1 and merged:
                merged[-1] = merged[-1] + "\n\n" + current
                i += 1
            else:
                merged.append(current)
                i += 1

        return merged

    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for a text string.

        Uses a simple heuristic: ~1.3 tokens per character for Chinese text
        (which is denser than English), ~0.75 tokens per word for English.

        Args:
            text: Text to estimate tokens for.

        Returns:
            Estimated token count.
        """
        # Count Chinese characters (each is ~1.3 tokens)
        chinese_chars = len(re.findall(r"[一-鿿]", text))
        # Count other characters
        other_chars = len(text) - chinese_chars

        # Rough token estimation
        tokens = int(chinese_chars * 1.3 + other_chars * 0.3)
        return max(1, tokens)
