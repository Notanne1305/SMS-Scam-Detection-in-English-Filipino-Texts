"""
Baseline BERT Model Evaluation Script
=======================================
Loads the best checkpoint from training, evaluates on the corrected test_15.csv,
and generates:
  - models/baseline_model/test_metrics.csv  (one row, all metrics)
  - models/baseline_model/confusion_matrix.png  (Seaborn heatmap, Blues)
  - models/baseline_model/training_curves.png  (train_loss + val_f1_scam)
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data", "preprocessed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "baseline_model")

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# DATASET  (same as train_baseline.py)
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
# MODEL  (same architecture as train_baseline.py)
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
# EVALUATION
# ---------------------------------------------------------
def evaluate_baseline():
    print("=" * 60)
    print(" BASELINE BERT MODEL EVALUATION")
    print("=" * 60)
    print(f"Device: {DEVICE}\n")

    # Paths
    checkpoint_path = os.path.join(MODEL_DIR, "best_model.pt")
    test_path = os.path.join(PREPROCESSED_DIR, "test_15.csv")
    log_path = os.path.join(MODEL_DIR, "training_log.csv")

    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Run train_baseline.py first.")
        sys.exit(1)

    if not os.path.exists(test_path):
        print(f"Error: Test data not found at {test_path}")
        sys.exit(1)

    # Load test data
    test_df = pd.read_csv(test_path)
    print(f"Test set: {len(test_df)} rows")
    print(f"  Label distribution: {dict(test_df['Label'].value_counts())}\n")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BaselineBERT(MODEL_NAME).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}\n")

    # Dataset & loader
    test_dataset = SMSDataset(
        test_df["Text"].values, test_df["Label"].values, tokenizer, MAX_LEN
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )

    # Inference
    all_preds = []
    all_probs = []
    all_true = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            logits = model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # P(Scam)
            all_true.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_true = np.array(all_true)

    # Compute metrics
    acc = accuracy_score(all_true, all_preds)
    p_scam, r_scam, f1_scam, _ = precision_recall_fscore_support(
        all_true, all_preds, average="binary", pos_label=1, zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        all_true, all_preds, average="weighted", zero_division=0
    )
    roc_auc = roc_auc_score(all_true, all_probs)

    print("=" * 60)
    print(" TEST SET RESULTS")
    print("=" * 60)
    print(f"  Accuracy:              {acc:.4f}")
    print(f"  Scam Precision:        {p_scam:.4f}")
    print(f"  Scam Recall:           {r_scam:.4f}")
    print(f"  Scam F1:               {f1_scam:.4f}")
    print(f"  Weighted Precision:    {p_wt:.4f}")
    print(f"  Weighted Recall:       {r_wt:.4f}")
    print(f"  Weighted F1:           {f1_wt:.4f}")
    print(f"  ROC-AUC:               {roc_auc:.4f}")
    print()

    # Save test_metrics.csv
    metrics_df = pd.DataFrame([{
        "accuracy": round(acc, 6),
        "precision_scam": round(p_scam, 6),
        "recall_scam": round(r_scam, 6),
        "f1_scam": round(f1_scam, 6),
        "precision_weighted": round(p_wt, 6),
        "recall_weighted": round(r_wt, 6),
        "f1_weighted": round(f1_wt, 6),
        "roc_auc": round(roc_auc, 6),
    }])
    metrics_path = os.path.join(MODEL_DIR, "test_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved test metrics to {metrics_path}")

    # ---- Confusion Matrix Heatmap ----
    cm = confusion_matrix(all_true, all_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham (0)", "Scam (1)"],
        yticklabels=["Ham (0)", "Scam (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Baseline Model — Confusion Matrix (Test Set)")
    plt.tight_layout()
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {cm_path}")

    # ---- Training Curves ----
    if os.path.exists(log_path):
        log_df = pd.read_csv(log_path)
        fig, ax1 = plt.subplots(figsize=(8, 5))

        color_loss = "tab:red"
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Train Loss", color=color_loss)
        ax1.plot(
            log_df["epoch"], log_df["train_loss"],
            color=color_loss, marker="o", label="Train Loss"
        )
        ax1.tick_params(axis="y", labelcolor=color_loss)

        ax2 = ax1.twinx()
        color_f1 = "tab:blue"
        ax2.set_ylabel("Val Scam F1", color=color_f1)
        ax2.plot(
            log_df["epoch"], log_df["val_f1_scam"],
            color=color_f1, marker="s", label="Val Scam F1"
        )
        ax2.tick_params(axis="y", labelcolor=color_f1)

        fig.suptitle("Baseline Model — Training Curves", fontweight="bold")
        fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        plt.tight_layout()
        curves_path = os.path.join(MODEL_DIR, "training_curves.png")
        fig.savefig(curves_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved training curves to {curves_path}")
    else:
        print(f"Warning: training_log.csv not found at {log_path}, skipping curves.")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    evaluate_baseline()
