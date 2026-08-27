"""
model_training.py — Baseline BERT Model Training
==================================================
Thesis: "A Bilingual Fine-Tuned BERT Model for SMS Scam Detection
         in English-Filipino Texts"

Architecture (Baseline):
    Raw SMS Text
      → bert-base-uncased (standard English WordPiece tokenizer)
      → 12-layer pretrained transformer encoder
      → [CLS] token's final hidden state (raw, no pooler)
      → Dropout(0.1)
      → nn.Linear(768, 2)
      → CrossEntropyLoss (training) / Softmax (inference)
      → Scam (1) / Ham (0)

Training Data : data/preprocessed/train_70.csv  (unbalanced)
Validation    : data/preprocessed/val_15.csv
"""

import os
import csv
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# =============================================================
# HYPERPARAMETERS (per thesis specification — do not change)
# =============================================================
PRETRAINED_MODEL = "bert-base-uncased"
MAX_SEQ_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
DROPOUT_RATE = 0.1
NUM_LABELS = 2

# =============================================================
# PATHS
# =============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV = os.path.join(PROJECT_ROOT, "data", "preprocessed", "train_70.csv")
VAL_CSV = os.path.join(PROJECT_ROOT, "data", "preprocessed", "val_15.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "baseline_model")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pt")
TRAINING_LOG_PATH = os.path.join(MODEL_DIR, "training_log.csv")


# =============================================================
# DEVICE DETECTION
# =============================================================
def get_device():
    """Auto-detect best available device: CUDA → MPS (Apple Silicon) → CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA ({torch.cuda.get_device_name(0)})")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using device: MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("Using device: CPU")
    return device


# =============================================================
# DATASET
# =============================================================
class SMSDataset(Dataset):
    """
    PyTorch Dataset for SMS scam detection.

    Reads only the 'Text' and 'Label' columns from the CSV.
    The scam-feature columns (has_urgency, has_sus_keyword, etc.)
    are intentionally ignored — those are reserved for the enhanced model.
    """

    def __init__(self, csv_path, tokenizer, max_length=MAX_SEQ_LENGTH):
        self.data = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = self.data["Text"].astype(str).tolist()
        self.labels = self.data["Label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# =============================================================
# MODEL
# =============================================================
class BaselineBERTClassifier(nn.Module):
    """
    Baseline BERT classifier for binary SMS scam detection.

    Architecture:
        bert-base-uncased encoder
          → [CLS] token's last hidden state (raw — bypasses BERT pooler)
          → Dropout(0.1)
          → nn.Linear(768, 2)

    Returns raw logits (no softmax). Use CrossEntropyLoss for training,
    apply softmax at inference time for probabilities.
    """

    def __init__(self, num_labels=NUM_LABELS, dropout_rate=DROPOUT_RATE):
        super().__init__()
        self.bert = BertModel.from_pretrained(PRETRAINED_MODEL)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Use the raw [CLS] hidden state — NOT the pooler output
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


# =============================================================
# VALIDATION
# =============================================================
def validate(model, dataloader, device):
    """
    Run validation and compute metrics.

    Returns dict with:
        accuracy, precision_scam, recall_scam, f1_scam,
        precision_weighted, recall_weighted, f1_weighted
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        # Primary metrics: Scam-class-specific (pos_label=1)
        "precision_scam": precision_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "recall_scam": recall_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "f1_scam": f1_score(all_labels, all_preds, pos_label=1, zero_division=0),
        # Secondary metrics: weighted average
        "precision_weighted": precision_score(all_labels, all_preds, average="weighted", zero_division=0),
        "recall_weighted": recall_score(all_labels, all_preds, average="weighted", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
    }
    return metrics


# =============================================================
# TRAINING
# =============================================================
def train():
    """Main training loop."""
    print("=" * 60)
    print("  BASELINE BERT MODEL — TRAINING")
    print("=" * 60)

    # --- Device ---
    device = get_device()

    # --- Tokenizer ---
    print(f"\nLoading tokenizer: {PRETRAINED_MODEL}")
    tokenizer = BertTokenizer.from_pretrained(PRETRAINED_MODEL)

    # --- Data ---
    print(f"Loading training data:   {TRAIN_CSV}")
    print(f"Loading validation data: {VAL_CSV}")
    train_dataset = SMSDataset(TRAIN_CSV, tokenizer)
    val_dataset = SMSDataset(VAL_CSV, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"  Training samples:   {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")

    # --- Model ---
    print(f"\nInitializing BaselineBERTClassifier...")
    model = BaselineBERTClassifier()
    model.to(device)

    # --- Optimizer & Loss ---
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # --- Training log ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    log_columns = [
        "epoch", "train_loss",
        "val_accuracy", "val_precision_scam", "val_recall_scam", "val_f1_scam",
        "val_precision_weighted", "val_recall_weighted", "val_f1_weighted",
    ]
    training_log = []

    best_f1_scam = -1.0

    # --- Epoch loop ---
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'—' * 60}")
        print(f"  Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'—' * 60}")

        # ---- TRAIN PHASE ----
        model.train()
        total_loss = 0.0
        num_batches = 0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            # Progress update every 50 batches
            if batch_idx % 50 == 0:
                print(f"    Batch {batch_idx}/{len(train_loader)} — "
                      f"Loss: {loss.item():.4f}")

        avg_train_loss = total_loss / num_batches
        epoch_time = time.time() - epoch_start

        print(f"\n  Train Loss:  {avg_train_loss:.4f}  "
              f"({epoch_time:.1f}s)")

        # ---- VALIDATION PHASE ----
        val_metrics = validate(model, val_loader, device)

        print(f"  Val Accuracy:         {val_metrics['accuracy']:.4f}")
        print(f"  Val Precision (Scam): {val_metrics['precision_scam']:.4f}")
        print(f"  Val Recall (Scam):    {val_metrics['recall_scam']:.4f}")
        print(f"  Val F1 (Scam):        {val_metrics['f1_scam']:.4f}")
        print(f"  Val Precision (Wtd):  {val_metrics['precision_weighted']:.4f}")
        print(f"  Val Recall (Wtd):     {val_metrics['recall_weighted']:.4f}")
        print(f"  Val F1 (Wtd):         {val_metrics['f1_weighted']:.4f}")

        # ---- LOG ----
        log_row = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_precision_scam": round(val_metrics["precision_scam"], 6),
            "val_recall_scam": round(val_metrics["recall_scam"], 6),
            "val_f1_scam": round(val_metrics["f1_scam"], 6),
            "val_precision_weighted": round(val_metrics["precision_weighted"], 6),
            "val_recall_weighted": round(val_metrics["recall_weighted"], 6),
            "val_f1_weighted": round(val_metrics["f1_weighted"], 6),
        }
        training_log.append(log_row)

        # ---- CHECKPOINT (best Scam-class F1) ----
        if val_metrics["f1_scam"] > best_f1_scam:
            best_f1_scam = val_metrics["f1_scam"]
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  ★ New best Scam F1! Model saved → {BEST_MODEL_PATH}")
        else:
            print(f"  (No improvement over best Scam F1: {best_f1_scam:.4f})")

    # --- Save training log ---
    with open(TRAINING_LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_columns)
        writer.writeheader()
        writer.writerows(training_log)
    print(f"\nTraining log saved → {TRAINING_LOG_PATH}")

    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETE — Best Scam F1: {best_f1_scam:.4f}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    train()
