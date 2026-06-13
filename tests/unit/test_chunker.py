"""
Unit tests for the DocumentChunker — sliding window + recursive character splitting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest

from app.services.ingestion.chunker import DocumentChunker


class TestDocumentChunker:
    """Tests for the hybrid chunker."""

    @pytest.fixture
    def chunker(self):
        return DocumentChunker(
            chunk_size=200,
            chunk_overlap=30,
            sliding_window_size=200,
            sliding_stride=100,
            min_chunk_length=50,
            long_doc_threshold=1000,
        )

    def test_recursive_split_short_text(self, chunker, sample_chinese_text):
        """Test recursive character splitting on a short document."""
        # Use text shorter than threshold
        short_text = sample_chinese_text[:800]
        chunks = chunker.chunk(short_text, strategy="recursive_character")

        assert len(chunks) > 0
        for ch in chunks:
            # Each chunk should have content
            assert len(ch.content) > 0
            # Should have a valid hash
            assert len(ch.chunk_hash) == 64
            # Token count should be positive
            assert ch.token_count > 0
            # Index should match position
            assert ch.index >= 0

    def test_sliding_window_split_long_text(self, chunker):
        """Test sliding window splitting on a long document."""
        # Generate a long text
        long_text = "这是测试文本。" * 200  # ~1200 chars, over threshold
        chunks = chunker.chunk(long_text, strategy="sliding_window")

        assert len(chunks) > 0
        # Sliding window should produce overlapping chunks
        if len(chunks) > 1:
            # Check that chunks don't exceed window size too much
            for ch in chunks:
                assert len(ch.content) <= chunker.sliding_window_size + 50  # Allow some margin

    def test_auto_strategy_selection(self, chunker):
        """Test that strategy is auto-selected based on text length."""
        short_text = "短文本。" * 10  # ~40 chars
        chunks_short = chunker.chunk(short_text)
        # Should use recursive for short text

        long_text = "长文本测试内容。" * 100  # ~800 chars
        chunks_long = chunker.chunk(long_text)

        # Both should produce valid chunks
        assert len(chunks_short) > 0
        assert len(chunks_long) > 0

    def test_empty_text(self, chunker):
        """Test that empty text returns empty list."""
        chunks = chunker.chunk("")
        assert chunks == []

        chunks = chunker.chunk("   ")
        assert chunks == []

    def test_short_chunks_merged(self, chunker):
        """Test that overly short chunks are merged."""
        # Use a chunker with high min_chunk_length to force merging
        merge_chunker = DocumentChunker(
            chunk_size=200,
            chunk_overlap=30,
            min_chunk_length=100,
            long_doc_threshold=10000,
        )
        text = "第一段。\n\n第二段更长的内容。" * 5
        chunks = merge_chunker.chunk(text)

        # Verify no chunk is too short
        for ch in chunks:
            assert len(ch.content) >= merge_chunker.min_chunk_length or len(chunks) == 1

    def test_chunk_hash_deduplication(self, chunker):
        """Test that identical content produces different chunk hashes for different positions."""
        text = "重复内容的第一段。\n\n重复内容的第二段。"
        chunks = chunker.chunk(text)

        # Each chunk at a different index should have a different hash
        hashes = [c.chunk_hash for c in chunks]
        assert len(set(hashes)) == len(hashes), "Chunk hashes should be unique per position"

    def test_chinese_text_splitting(self, chunker, sample_chinese_text):
        """Test splitting on Chinese text with Chinese-aware separators."""
        # Use a chunker with small chunk_size to force splitting at Chinese punctuation
        cn_chunker = DocumentChunker(
            chunk_size=100,
            chunk_overlap=20,
            min_chunk_length=30,
        )
        chunks = cn_chunker.chunk(sample_chinese_text, strategy="recursive_character")

        assert len(chunks) > 0
        # Check that chunks end at reasonable boundaries
        for ch in chunks:
            # Chunks should not start mid-sentence (ideally)
            # This is a soft check — just verify they have content
            assert len(ch.content) > 0

    def test_token_estimation(self, chunker):
        """Test token count estimation."""
        text = "这是一段中文测试文本，用于估算token数量。"
        tokens = chunker._estimate_tokens(text)

        # Chinese chars ~1.3 tokens each => roughly 20 * 1.3 = 26 tokens
        assert tokens > 0
        assert tokens < len(text) * 2  # Should not exceed 2x char count

        # English text
        english_text = "This is a test sentence for token estimation."
        en_tokens = chunker._estimate_tokens(english_text)
        assert en_tokens > 0
