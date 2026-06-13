"""
BERT Question Classifier — binary classification of user questions.

Routes questions into:
  - "general": Everyday office questions (HR, facilities, basic IT)
    → handled by Redis/MySQL or LLM direct, NO vector search
  - "professional": Domain-specific business questions (policies, procedures, technical)
    → full Milvus RAG pipeline with vector search

When a fine-tuned model is not available, falls back to zero-shot classification
using the base BERT model with label descriptions.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from app.core.config import get_settings
from app.core.exceptions import ClassificationError
from app.core.logging import get_logger

logger = get_logger(__name__)

# Label definitions
LABEL_GENERAL = "general"
LABEL_PROFESSIONAL = "professional"
LABELS = [LABEL_GENERAL, LABEL_PROFESSIONAL]

# Zero-shot label descriptions (used when no fine-tuned model exists)
ZERO_SHOT_HYPOTHESES = {
    LABEL_GENERAL: "这是一个日常办公问题，关于公司设施、行政、基础IT等方面。",
    LABEL_PROFESSIONAL: "这是一个专业业务问题，涉及公司政策、业务流程、技术规范等专业领域。",
}


@dataclass
class ClassificationResult:
    """Result of question classification."""
    label: str
    confidence: float
    probabilities: dict[str, float]


class BertClassifier:
    """BERT-based binary classifier for question routing.

    Supports two modes:
      1. Fine-tuned mode: Loads a fine-tuned BertForSequenceClassification model
      2. Zero-shot mode: Uses MNLI model for zero-shot classification (fallback)
    """

    def __init__(
        self,
        model_path: str | None = None,
        model_name: str | None = None,
        device: str | None = None,
        threshold: float = 0.5,
    ):
        settings = get_settings()
        cls_config = settings.classifier

        self.model_path = Path(model_path or cls_config.model_path)
        self.model_name = model_name or cls_config.model_name
        self.device = device or cls_config.device
        self.threshold = threshold

        self._model = None
        self._tokenizer = None
        self._use_finetuned = False
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Load the model (fine-tuned if available, zero-shot fallback otherwise)."""
        if self._loaded:
            return

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # Check if fine-tuned model exists
        config_path = self.model_path / "config.json"
        if config_path.exists():
            try:
                logger.info("Loading fine-tuned BERT classifier", path=str(self.model_path))
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_path),
                )
                self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
                self._model.to(self.device)
                self._model.eval()
                self._use_finetuned = True
                self._loaded = True
                logger.info("Fine-tuned BERT classifier loaded")
                return
            except Exception as e:
                logger.warning(
                    "Failed to load fine-tuned model, falling back to zero-shot",
                    error=str(e),
                )

        # Fallback: load base BERT for zero-shot classification using MNLI
        logger.info(
            "Loading zero-shot BERT classifier",
            model=self.model_name,
            device=self.device,
        )
        try:
            # Use a multilingual NLI model for Chinese+English support
            nli_model = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
            self._model = AutoModelForSequenceClassification.from_pretrained(nli_model)
            self._tokenizer = AutoTokenizer.from_pretrained(nli_model)
            self._model.to(self.device)
            self._model.eval()
            self._use_finetuned = False
            self._loaded = True
            logger.info("Zero-shot BERT classifier loaded")
        except Exception as e:
            # Last resort: use bert-base-chinese with simple embeddings
            try:
                logger.info("Falling back to bert-base-chinese", model=self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, num_labels=2
                )
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model.to(self.device)
                self._model.eval()
                self._use_finetuned = False
                self._loaded = True
            except Exception as e2:
                logger.error("All model loading attempts failed", error=str(e2))
                raise ClassificationError(
                    "Failed to load any BERT classifier model"
                ) from e2

    def classify(self, question: str) -> ClassificationResult:
        """Classify a single question.

        Args:
            question: The user's question text.

        Returns:
            ClassificationResult with label and confidence.
        """
        self._ensure_loaded()

        if self._use_finetuned:
            return self._classify_finetuned(question)
        else:
            return self._classify_zeroshot(question)

    def classify_batch(self, questions: List[str]) -> List[ClassificationResult]:
        """Classify a batch of questions.

        Args:
            questions: List of question texts.

        Returns:
            List of ClassificationResult, one per question.
        """
        self._ensure_loaded()
        return [self.classify(q) for q in questions]

    @torch.inference_mode()
    def _classify_finetuned(self, question: str) -> ClassificationResult:
        """Fine-tuned model inference."""
        inputs = self._tokenizer(
            question,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        ).to(self.device)

        outputs = self._model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        # Map model label indices to our labels
        # Assumes label order: [general, professional]
        prob_dict = {
            LABEL_GENERAL: float(probs[0]),
            LABEL_PROFESSIONAL: float(probs[1]),
        }

        label = LABEL_PROFESSIONAL if prob_dict[LABEL_PROFESSIONAL] >= self.threshold else LABEL_GENERAL
        confidence = max(prob_dict.values())

        return ClassificationResult(
            label=label,
            confidence=confidence,
            probabilities=prob_dict,
        )

    @torch.inference_mode()
    def _classify_zeroshot(self, question: str) -> ClassificationResult:
        """Zero-shot classification using NLI model.

        Compares the question against each label's hypothesis to find the best match.
        """
        probs = {}
        for label in LABELS:
            hypothesis = ZERO_SHOT_HYPOTHESES[label]
            inputs = self._tokenizer(
                question,
                hypothesis,
                truncation=True,
                padding=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)

            outputs = self._model(**inputs)
            # NLI models output: [contradiction, neutral, entailment]
            # Use entailment score as proxy for "question matches this label"
            entailment_score = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0][2]
            probs[label] = float(entailment_score)

        # Normalize to sum to 1
        total = sum(probs.values()) or 1.0
        prob_dict = {k: v / total for k, v in probs.items()}

        label = LABEL_PROFESSIONAL if prob_dict[LABEL_PROFESSIONAL] >= self.threshold else LABEL_GENERAL
        confidence = prob_dict[label]

        return ClassificationResult(
            label=label,
            confidence=confidence,
            probabilities=prob_dict,
        )


# --- Module-level convenience ---

_global_classifier: Optional[BertClassifier] = None


def get_classifier() -> BertClassifier:
    """Get or create the global BERT classifier instance."""
    global _global_classifier
    if _global_classifier is None:
        _global_classifier = BertClassifier()
    return _global_classifier


def classify_question(question: str) -> ClassificationResult:
    """Convenience function: classify a question."""
    return get_classifier().classify(question)
