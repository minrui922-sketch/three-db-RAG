"""
Integration tests for the document ingestion pipeline.

Tests parser and chunker with real file I/O (creates temp files).
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest


class TestDocumentParser:
    """Integration tests for the multi-format document parser."""

    @pytest.fixture
    def parser(self):
        from app.services.ingestion.parser import DocumentParser
        return DocumentParser()

    @pytest.fixture
    def sample_txt_file(self):
        """Create a temporary TXT file with Chinese content."""
        content = """
公司内部管理制度

第一章 总则

第一条 为规范公司内部管理，提高工作效率，特制定本制度。
第二条 本制度适用于公司全体员工。

第二章 考勤管理

第三条 公司实行弹性工作制。
第四条 员工每日工作时间不少于8小时。
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        ) as f:
            f.write(content)
            path = f.name

        yield path
        Path(path).unlink(missing_ok=True)

    def test_parse_txt_file(self, parser, sample_txt_file):
        """Test parsing a TXT file."""
        result = parser.parse(sample_txt_file)

        assert result["title"].endswith(".txt")
        assert result["file_type"] == "txt"
        assert len(result["content"]) > 0
        assert "公司内部管理制度" in result["content"]
        assert "考勤" in result["content"]

    def test_parse_file_not_found(self, parser):
        """Test that nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            parser.parse("/nonexistent/file.pdf")

    def test_unsupported_format(self, parser):
        """Test that unsupported formats raise ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            path = f.name

        try:
            with pytest.raises(ValueError, match="Unsupported"):
                parser.parse(path)
        finally:
            Path(path).unlink()


class TestChunkerIntegration:
    """Integration tests for the chunker with realistic text."""

    @pytest.fixture
    def chunker(self):
        from app.services.ingestion.chunker import DocumentChunker
        return DocumentChunker(
            chunk_size=300,
            chunk_overlap=50,
            min_chunk_length=60,
            long_doc_threshold=2000,
        )

    def test_chunk_realistic_document(self, chunker, sample_chinese_text):
        """Test chunking on a realistic Chinese document."""
        chunks = chunker.chunk(sample_chinese_text)

        assert len(chunks) > 1, "Should produce multiple chunks"

        # Verify chunk order by index
        for i, ch in enumerate(chunks):
            assert ch.index == i

        # Verify hashes are unique
        hashes = [c.chunk_hash for c in chunks]
        assert len(hashes) == len(set(hashes))

    def test_chunk_preserves_semantic_units(self, chunker, sample_chinese_text):
        """Test that chunks try to preserve paragraphs/sentences."""
        chunks = chunker.chunk(sample_chinese_text, strategy="recursive_character")

        # Check that chunks don't break in the middle of "第X条" patterns too often
        broken_count = 0
        for ch in chunks:
            # "第" without matching "条" in the same chunk suggests a broken sentence
            content = ch.content
            if "第" in content and "条" not in content and "章" not in content:
                broken_count += 1

        # Allow some breaks, but not all chunks
        assert broken_count < len(chunks), "All chunks should not break mid-sentence"
