#!/usr/bin/env python3
"""
Fine-tune BERT classifier for question type classification.

Trains a binary classifier to distinguish:
  - "general": Everyday office questions (cafeteria, VPN, meeting rooms)
  - "professional": Domain business questions (policies, contracts, compliance)

Training data format: JSON file with list of {"text": "...", "label": "general|professional"}

Usage:
  python scripts/train_bert_classifier.py --data training_data.json --output models/bert_classifier/
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

# Label mapping
LABEL2ID = {"general": 0, "professional": 1}
ID2LABEL = {0: "general", 1: "professional"}


class QuestionDataset(Dataset):
    """PyTorch dataset for question classification."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_training_data(data_path: str) -> tuple[list, list]:
    """Load training data from JSON file.

    Expected format:
    [
        {"text": "公司年假政策是什么？", "label": "general"},
        {"text": "项目合同审批流程是怎样的？", "label": "professional"},
        ...
    ]
    """
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)

    texts = [item["text"] for item in data]
    labels = [LABEL2ID[item["label"]] for item in data]

    return texts, labels


def compute_metrics(eval_pred):
    """Compute evaluation metrics for the trainer."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
        "f1_general": f1_score(labels, predictions, pos_label=0),
        "f1_professional": f1_score(labels, predictions, pos_label=1),
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT question classifier")
    parser.add_argument("--data", type=str, required=True, help="Path to training data JSON")
    parser.add_argument("--output", type=str, default="models/bert_classifier/", help="Output directory")
    parser.add_argument("--model", type=str, default="bert-base-chinese", help="Base model name")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--test_size", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()

    # Device
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {args.device}")

    # Load data
    print(f"Loading training data from {args.data}...")
    texts, labels = load_training_data(args.data)
    print(f"Loaded {len(texts)} samples")

    # Split
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=args.test_size, random_state=42, stratify=labels
    )
    print(f"Train: {len(train_texts)}, Validation: {len(val_texts)}")

    # Label distribution
    train_dist = {ID2LABEL[i]: train_labels.count(i) for i in range(2)}
    val_dist = {ID2LABEL[i]: val_labels.count(i) for i in range(2)}
    print(f"Train distribution: {train_dist}")
    print(f"Val distribution: {val_dist}")

    # Load tokenizer and model
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = BertForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(args.device)

    # Create datasets
    train_dataset = QuestionDataset(train_texts, train_labels, tokenizer)
    val_dataset = QuestionDataset(val_texts, val_labels, tokenizer)

    # Training arguments
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_dir=str(output_dir / "logs"),
        logging_steps=10,
        fp16=(args.device == "cuda"),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Evaluate
    print("\nEvaluating...")
    eval_results = trainer.evaluate()
    print(f"Evaluation results: {eval_results}")

    # Save final model
    print(f"\nSaving model to {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print("Model saved!")

    # Print classification report
    val_preds = trainer.predict(val_dataset)
    predictions = np.argmax(val_preds.predictions, axis=-1)

    print("\nClassification Report:")
    print(classification_report(val_labels, predictions, target_names=["general", "professional"]))

    print("\nConfusion Matrix:")
    print(confusion_matrix(val_labels, predictions))


if __name__ == "__main__":
    main()
