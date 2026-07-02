#!/usr/bin/env python3
"""
Fine-tune PolyGuard RoBERTa binary classifier on data/processed/train.json.

Requires:
    pip install torch transformers datasets scikit-learn
    python scripts/build_training_corpus.py
    python -m src.data_pipeline.dataset_builder

Saves to models_saved/polyguard-model-finetuned/
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
except ImportError as exc:
    raise SystemExit(
        "Install training deps: pip install torch transformers datasets scikit-learn"
    ) from exc


class BinaryCodeDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int = 256):
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        label = 1 if row.get("labels") else 0
        enc = self.tokenizer(
            row["code"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def main() -> None:
    train_path = ROOT / "data" / "processed" / "train.json"
    val_path = ROOT / "data" / "processed" / "val.json"
    if not train_path.exists():
        raise SystemExit(
            "Missing training data. Run:\n"
            "  python scripts/build_training_corpus.py\n"
            "  python -m src.data_pipeline.dataset_builder"
        )

    base_local = ROOT / "models_saved" / "polyguard-model"
    model_id = os.getenv("POLYGUARD_BASE_MODEL", "MUHAMMADSAADAMIN/polyguard-model")
    if base_local.exists():
        model_id = str(base_local)
    elif not os.getenv("POLYGUARD_BASE_MODEL"):
        print(f"Local base model not found; using HuggingFace: {model_id}")

    out_dir = ROOT / "models_saved" / "polyguard-model-finetuned"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)

    train_ds = BinaryCodeDataset(str(train_path), tokenizer)
    val_ds = BinaryCodeDataset(str(val_path), tokenizer) if val_path.exists() else None

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch" if val_ds else "no",
        save_strategy="epoch",
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=20,
        report_to=[],
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        load_best_model_at_end=bool(val_ds),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    print(f"Training on {len(train_ds)} samples from {train_path} ...")
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Fine-tuned model saved to {out_dir}")


if __name__ == "__main__":
    main()
