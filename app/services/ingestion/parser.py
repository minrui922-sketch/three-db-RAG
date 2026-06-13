"""
Document Parser — extracts raw text from multiple file formats.

Supported formats:
  - PDF: Uses PyMuPDF (fitz) for text extraction
  - DOCX: Uses python-docx for paragraph extraction
  - TXT: Direct UTF-8 read
  - MD: Direct read (preserves markdown structure)
"""

from pathlib import Path
from typing import Dict, Any, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


class DocumentParser:
    """Multi-format document text extractor."""

    # Supported file extensions
    SUPPORTED_EXTENSIONS = {"pdf", "docx", "txt", "md"}

    def parse(self, file_path: str | Path) -> Dict[str, Any]:
        """Parse a document file and return its content and metadata.

        Args:
            file_path: Path to the document file.

        Returns:
            Dict with keys:
                - title: Document title/filename
                - content: Extracted raw text
                - file_type: File extension
                - metadata: Additional metadata dict

        Raises:
            ValueError: If file format is not supported.
            FileNotFoundError: If file doesn't exist.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower().lstrip(".")
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format: .{ext}")

        parser_method = getattr(self, f"_parse_{ext}", None)
        if parser_method is None:
            raise ValueError(f"No parser for format: .{ext}")

        logger.info("Parsing document", path=str(file_path), format=ext)

        content, metadata = parser_method(file_path)

        return {
            "title": file_path.name,
            "content": content,
            "file_type": ext,
            "source": str(file_path.resolve()),
            "metadata": metadata,
        }

    def _parse_pdf(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Extract text from PDF using PyMuPDF."""
        import fitz  # PyMuPDF

        doc = fitz.open(str(file_path))
        pages_text = []
        metadata = {
            "page_count": doc.page_count,
        }

        try:
            metadata["title"] = doc.metadata.get("title", "")
            metadata["author"] = doc.metadata.get("author", "")
        except Exception:
            pass

        for page_num in range(doc.page_count):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text)

        doc.close()

        content = "\n\n".join(pages_text)
        logger.debug(
            "PDF parsed", path=file_path.name, pages=len(pages_text), chars=len(content)
        )
        return content, metadata

    def _parse_docx(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Extract text from DOCX using python-docx."""
        from docx import Document

        doc = Document(str(file_path))
        paragraphs = []

        metadata = {
            "paragraph_count": len(doc.paragraphs),
        }

        # Extract from paragraphs
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                paragraphs.append(text)

        # Also extract from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)

        content = "\n\n".join(paragraphs)
        logger.debug(
            "DOCX parsed", path=file_path.name, paragraphs=len(paragraphs), chars=len(content)
        )
        return content, metadata

    def _parse_txt(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Read plain text file with encoding detection."""
        # Try UTF-8 first, then common Chinese encodings
        encodings = ["utf-8", "gbk", "gb2312", "gb18030"]

        for enc in encodings:
            try:
                content = file_path.read_text(encoding=enc)
                logger.debug("TXT parsed", path=file_path.name, encoding=enc, chars=len(content))
                return content, {"encoding": enc}
            except UnicodeDecodeError:
                continue

        # Last resort: read with errors='ignore'
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        logger.warning("TXT parsed with errors ignored", path=file_path.name)
        return content, {"encoding": "utf-8-ignore-errors"}

    def _parse_md(self, file_path: Path) -> tuple[str, Dict[str, Any]]:
        """Read markdown file preserving structure."""
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="gbk", errors="ignore")

        # Extract YAML frontmatter if present
        metadata = {}
        if content.startswith("---"):
            parts = content.split("---", 2)
            if len(parts) >= 3:
                frontmatter_text = parts[1].strip()
                content = parts[2].strip()
                # Simple YAML frontmatter parsing (avoid dependency)
                for line in frontmatter_text.split("\n"):
                    if ":" in line:
                        key, _, value = line.partition(":")
                        metadata[key.strip()] = value.strip()

        logger.debug("MD parsed", path=file_path.name, chars=len(content))
        return content, metadata
