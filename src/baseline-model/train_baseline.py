"""
Baseline BERT Model Training Script
====================================
Architecture (per thesis Methods section):
  Raw SMS text
    -> bert-base-uncased, standard English WordPiece tokenizer
    -> pretrained 12-layer transformer encoder
    -> [CLS] token's raw last_hidden_state (bypass BERT's pooler Dense+Tanh)
    -> Dropout(0.1)
    -> nn.Linear(768, 2)
    -> CrossEntropyLoss during training; softmax only at inference

This is the unmodified comparison point — trains on the raw (unbalanced)
train_70.csv, NOT train_70_balanced.csv. Balancing/augmentation is reserved
for the enhanced model only.
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data", "preprocessed")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models", "baseline_model")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------
# HYPERPARAMETERS
# ---------------------------------------------------------
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# DATASET
# ---------------------------------------------------------
class SMSDataset(Dataset):
    """Simple SMS dataset — tokenizes raw text, no language-ID tricks."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "label": torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------
# MODEL
# ---------------------------------------------------------
class BaselineBERT(nn.Module):
    """
    Baseline classifier: bert-base-uncased with [CLS] raw hidden state.

    IMPORTANT: Uses last_hidden_state[:, 0, :] — the raw [CLS] vector from
    the final encoder layer — NOT outputs.pooler_output (which applies an
    extra Dense + Tanh on top). This is intentional per the thesis spec.
    """

    def __init__(self, model_name: str = MODEL_NAME, num_classes: int = 2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Raw [CLS] token hidden state — bypasses pooler Dense+Tanh
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


# ---------------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------------
def train_baseline():
    print("=" * 60)
    print(" BASELINE BERT MODEL TRAINING")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Model:  {MODEL_NAME}")
    print(f"Hyperparameters: lr={LEARNING_RATE}, batch_size={BATCH_SIZE}, "
          f"max_seq_len={MAX_LEN}, epochs={EPOCHS}")
    print()

    # Load data
    train_path = os.path.join(PREPROCESSED_DIR, "train_70.csv")
    val_path = os.path.join(PREPROCESSED_DIR, "val_15.csv")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print(f"Error: Missing split files in {PREPROCESSED_DIR}.")
        print("Run merge_datasets.py -> data_split.py first.")
        sys.exit(1)

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    print(f"Train set: {len(train_df)} rows")
    print(f"  Label distribution: {dict(train_df['Label'].value_counts())}")
    print(f"Val set:   {len(val_df)} rows")
    print(f"  Label distribution: {dict(val_df['Label'].value_counts())}")
    print()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Datasets & loaders
    train_dataset = SMSDataset(
        train_df["Text"].values, train_df["Label"].values, tokenizer, MAX_LEN
    )
    val_dataset = SMSDataset(
        val_df["Text"].values, val_df["Label"].values, tokenizer, MAX_LEN
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )

    # Model, optimizer, loss
    model = BaselineBERT(MODEL_NAME).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    # Training log
    log_rows = []
    best_val_f1_scam = 0.0
    checkpoint_path = os.path.join(MODEL_SAVE_DIR, "best_model.pt")

    for epoch in range(1, EPOCHS + 1):
        # --- Train ---
        model.train()
        total_train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # --- Validate ---
        model.eval()
        val_preds, val_true = [], []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]"):
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)

                logits = model(input_ids, attention_mask)
                preds = torch.argmax(logits, dim=1)

                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_true, val_preds)

        # Scam-class metrics (binary, pos_label=1)
        p_scam, r_scam, f1_scam, _ = precision_recall_fscore_support(
            val_true, val_preds, average="binary", pos_label=1, zero_division=0
        )

        # Weighted metrics
        p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
            val_true, val_preds, average="weighted", zero_division=0
        )

        print(f"\n  Epoch {epoch}/{EPOCHS}")
        print(f"    Train Loss:          {avg_train_loss:.4f}")
        print(f"    Val Accuracy:        {val_acc:.4f}")
        print(f"    Val Scam P/R/F1:     {p_scam:.4f} / {r_scam:.4f} / {f1_scam:.4f}")
        print(f"    Val Weighted P/R/F1: {p_wt:.4f} / {r_wt:.4f} / {f1_wt:.4f}")

        # Log
        log_rows.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "val_precision_scam": round(p_scam, 6),
            "val_recall_scam": round(r_scam, 6),
            "val_f1_scam": round(f1_scam, 6),
            "val_precision_weighted": round(p_wt, 6),
            "val_recall_weighted": round(r_wt, 6),
            "val_f1_weighted": round(f1_wt, 6),
        })

        # Checkpoint on best Scam-class F1
        if f1_scam > best_val_f1_scam:
            best_val_f1_scam = f1_scam
            torch.save(model.state_dict(), checkpoint_path)
            print(f"    --> [CHECKPOINT] New best Scam F1 = {f1_scam:.4f}, saved to {checkpoint_path}")

    # Save training log
    log_path = os.path.join(MODEL_SAVE_DIR, "training_log.csv")
    pd.DataFrame(log_rows).to_csv(log_path, index=False)

    print("\n" + "=" * 60)
    print(" BASELINE TRAINING COMPLETE")
    print(f"  Best Val Scam F1: {best_val_f1_scam:.4f}")
    print(f"  Checkpoint:       {checkpoint_path}")
    print(f"  Training Log:     {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    train_baseline()
