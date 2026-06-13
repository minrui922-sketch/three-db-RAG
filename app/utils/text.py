"""
Text normalization and hashing utilities.
"""

import hashlib
import re
from typing import List


def normalize_question(text: str) -> str:
    """Normalize question text for consistent lookup.

    - Trim whitespace
    - Collapse multiple spaces/newlines
    - Remove punctuation-only special chars that don't change meaning
    - Convert to consistent form
    """
    # Trim
    text = text.strip()
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text


def sha256_hash(text: str) -> str:
    """Compute SHA-256 hash of normalized text.

    Used for Redis keys and chunk deduplication.
    """
    normalized = normalize_question(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_lowercase(text: str) -> str:
    """Lowercase and normalize for alias/fuzzy matching."""
    return normalize_question(text).lower()


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text to max_length characters, adding ellipsis if truncated."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def extract_keywords(text: str, min_length: int = 2) -> List[str]:
    """Extract basic keywords from question text.

    Simple implementation: split by whitespace, filter short tokens.
    For production, consider using jieba for Chinese text segmentation.
    """
    tokens = re.split(r"[\s,，。！？、；：""''（）【】《》\?\!\.;:]+", text)
    return [t for t in tokens if len(t) >= min_length and t.strip()]
