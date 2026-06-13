"""
Unit tests for the BERT Question Classifier.

Tests the classification logic without requiring the actual model to be loaded.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest


class TestClassifierLogic:
    """Tests for classifier data structures and routing logic."""

    def test_classification_result_dataclass(self):
        """Test that ClassificationResult can be created correctly."""
        from app.services.classifier.model import ClassificationResult

        result = ClassificationResult(
            label="general",
            confidence=0.92,
            probabilities={"general": 0.92, "professional": 0.08},
        )

        assert result.label == "general"
        assert result.confidence == 0.92
        assert result.probabilities["general"] > result.probabilities["professional"]

    def test_label_constants(self):
        """Test that label constants are consistent."""
        from app.services.classifier.model import LABEL_GENERAL, LABEL_PROFESSIONAL, LABELS

        assert LABEL_GENERAL == "general"
        assert LABEL_PROFESSIONAL == "professional"
        assert len(LABELS) == 2
        assert LABEL_GENERAL in LABELS
        assert LABEL_PROFESSIONAL in LABELS

    def test_zero_shot_hypotheses_exist(self):
        """Test that zero-shot label descriptions are defined."""
        from app.services.classifier.model import ZERO_SHOT_HYPOTHESES, LABEL_GENERAL, LABEL_PROFESSIONAL

        assert LABEL_GENERAL in ZERO_SHOT_HYPOTHESES
        assert LABEL_PROFESSIONAL in ZERO_SHOT_HYPOTHESES
        assert len(ZERO_SHOT_HYPOTHESES[LABEL_GENERAL]) > 0
        assert len(ZERO_SHOT_HYPOTHESES[LABEL_PROFESSIONAL]) > 0

    def test_classifier_threshold_default(self):
        """Test that default threshold is in valid range."""
        from app.services.classifier.model import BertClassifier

        classifier = BertClassifier()
        assert 0.0 <= classifier.threshold <= 1.0

    def test_classifier_uses_configured_device(self):
        """Test that classifier respects device configuration."""
        from app.services.classifier.model import BertClassifier

        classifier = BertClassifier(device="cpu")
        assert classifier.device == "cpu"

        # CUDA fallback handled gracefully
        classifier2 = BertClassifier(device="cuda:999")  # Invalid device
        assert classifier2.device == "cuda:999"  # Stored as-is, model loading handles errors
