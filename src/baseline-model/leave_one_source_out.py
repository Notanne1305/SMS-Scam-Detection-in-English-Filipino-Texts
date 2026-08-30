"""
Leave-One-Source-Out Diagnostic
================================
Trains the same baseline architecture (bert-base-uncased, [CLS] raw hidden
state, Dropout(0.1), Linear(768,2)) on THREE of the four CLEANED source files,
holding out CLEANED_Philippine_Spam_Scam_SMS.csv (the bwandowando source,
which is 100% Scam-labeled) entirely from training.

Evaluates the trained model ONLY on the held-out bwandowando source.

Purpose: check whether baseline performance holds up on a source the model
never saw during training — a guard against the model learning source-identity
shortcuts rather than genuine scam-language patterns.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from tqdm import tqdm

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data", "preprocessed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "baseline_model")
os.makedirs(MODEL_DIR, exist_ok=True)

# Training sources (everything EXCEPT bwandowando)
TRAIN_SOURCES = [
    "CLEANED_SMSSpamCollection.csv",
    "CLEANED PH Spam + Marketing SMS.csv",
    "CLEANED_tagalog_sms.csv",
]

# Held-out source
HOLDOUT_SOURCE = "CLEANED_Philippine_Spam_Scam_SMS.csv"

# ---------------------------------------------------------
# HYPERPARAMETERS  (same as main baseline)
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
# MODEL  (identical to baseline)
# ---------------------------------------------------------
class BaselineBERT(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, num_classes: int = 2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def run_leave_one_out():
    print("=" * 60)
    print(" LEAVE-ONE-SOURCE-OUT DIAGNOSTIC")
    print(" Held out: CLEANED_Philippine_Spam_Scam_SMS.csv (bwandowando)")
    print("=" * 60)
    print(f"Device: {DEVICE}\n")

    # ---- Load training sources ----
    train_dfs = []
    for src in TRAIN_SOURCES:
        path = os.path.join(PREPROCESSED_DIR, src)
        if not os.path.exists(path):
            print(f"Error: Source not found: {path}")
            sys.exit(1)
        df = pd.read_csv(path)
        print(f"  Loaded {src}: {len(df)} rows "
              f"(Ham={len(df[df['Label']==0])}, Scam={len(df[df['Label']==1])})")
        train_dfs.append(df)

    train_df = pd.concat(train_dfs, ignore_index=True)
    # Dedupe and shuffle (same logic as merge_datasets.py)
    train_df.drop_duplicates(subset=["Text"], inplace=True)
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\nCombined training set: {len(train_df)} rows")
    print(f"  Ham:  {len(train_df[train_df['Label']==0])}")
    print(f"  Scam: {len(train_df[train_df['Label']==1])}")

    # ---- Load held-out source ----
    holdout_path = os.path.join(PREPROCESSED_DIR, HOLDOUT_SOURCE)
    if not os.path.exists(holdout_path):
        print(f"Error: Holdout source not found: {holdout_path}")
        sys.exit(1)

    holdout_df = pd.read_csv(holdout_path)
    print(f"\nHeld-out set ({HOLDOUT_SOURCE}): {len(holdout_df)} rows")
    print(f"  Ham:  {len(holdout_df[holdout_df['Label']==0])}")
    print(f"  Scam: {len(holdout_df[holdout_df['Label']==1])}")
    print()

    # ---- Tokenizer & datasets ----
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = SMSDataset(
        train_df["Text"].values, train_df["Label"].values, tokenizer, MAX_LEN
    )
    holdout_dataset = SMSDataset(
        holdout_df["Text"].values, holdout_df["Label"].values, tokenizer, MAX_LEN
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True
    )
    holdout_loader = DataLoader(
        holdout_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )

    # ---- Train ----
    model = BaselineBERT(MODEL_NAME).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    print("--- Training (3 epochs, no validation split) ---")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch} — avg train loss: {avg_loss:.4f}")

    # ---- Evaluate on held-out set ----
    print("\n--- Evaluating on held-out bwandowando source ---")
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for batch in tqdm(holdout_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_true = np.array(all_true)

    acc = accuracy_score(all_true, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_true, all_preds, average="binary", pos_label=1, zero_division=0
    )

    print("\n" + "=" * 60)
    print(" LEAVE-ONE-SOURCE-OUT RESULTS")
    print(f" Held-out: {HOLDOUT_SOURCE}")
    print("=" * 60)
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print()

    # Note on interpretation
    print("NOTE: The held-out bwandowando source is 100% Scam-labeled.")
    print("  - Accuracy = Recall here (all ground-truth labels are Scam).")
    print("  - If this score is notably lower than the main test-set Scam")
    print("    recall, it may indicate the model learned source-identity")
    print("    shortcuts rather than genuine scam-language patterns.")
    print("  - Compare with val_recall_scam / test recall_scam from the")
    print("    main baseline run after it completes.")

    # Save results
    results_df = pd.DataFrame([{
        "held_out_source": HOLDOUT_SOURCE,
        "held_out_rows": len(holdout_df),
        "accuracy": round(acc, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }])
    out_path = os.path.join(MODEL_DIR, "leave_one_out_bwandowando.csv")
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    run_leave_one_out()
