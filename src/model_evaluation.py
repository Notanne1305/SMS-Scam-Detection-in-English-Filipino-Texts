"""
model_evaluation.py — Baseline BERT Model Evaluation
=====================================================
Thesis: "A Bilingual Fine-Tuned BERT Model for SMS Scam Detection
         in English-Filipino Texts"

Loads the best-checkpoint baseline model and evaluates it on the
held-out test set (test_15.csv). Generates:
  - test_metrics.csv   (one-row summary of all metrics)
  - confusion_matrix.png  (seaborn heatmap)
  - training_curves.png   (loss + F1 across epochs)
"""

import os
import sys

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import seaborn as sns

# Import model and dataset classes from model_training
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_training import (
    BaselineBERTClassifier,
    SMSDataset,
    PRETRAINED_MODEL,
    MAX_SEQ_LENGTH,
    BATCH_SIZE,
    get_device,
)

# =============================================================
# PATHS
# =============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CSV = os.path.join(PROJECT_ROOT, "data", "preprocessed", "test_15.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "baseline_model")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pt")
TRAINING_LOG_PATH = os.path.join(MODEL_DIR, "training_log.csv")
TEST_METRICS_PATH = os.path.join(MODEL_DIR, "test_metrics.csv")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")
TRAINING_CURVES_PATH = os.path.join(MODEL_DIR, "training_curves.png")


# =============================================================
# TEST EVALUATION
# =============================================================
def evaluate_on_test():
    """
    Load the best checkpoint and evaluate on the test set.

    Computes: accuracy, precision/recall/F1 (Scam-class and weighted),
    and ROC-AUC.
    """
    print("=" * 60)
    print("  BASELINE BERT MODEL — TEST EVALUATION")
    print("=" * 60)

    # --- Device ---
    device = get_device()

    # --- Load model ---
    print(f"\nLoading model from: {BEST_MODEL_PATH}")
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"Best model checkpoint not found at {BEST_MODEL_PATH}. "
            "Run model_training.py first."
        )

    model = BaselineBERTClassifier()
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("  Model loaded successfully.")

    # --- Load test data ---
    print(f"Loading test data: {TEST_CSV}")
    tokenizer = BertTokenizer.from_pretrained(PRETRAINED_MODEL)
    test_dataset = SMSDataset(TEST_CSV, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Test samples: {len(test_dataset)}")

    # --- Inference ---
    all_preds = []
    all_labels = []
    all_probs = []  # Scam-class probabilities for ROC-AUC

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=1)  # Apply softmax at inference
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # P(Scam)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # --- Compute metrics ---
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        # Primary: Scam-class-specific (pos_label=1)
        "precision_scam": precision_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "recall_scam": recall_score(all_labels, all_preds, pos_label=1, zero_division=0),
        "f1_scam": f1_score(all_labels, all_preds, pos_label=1, zero_division=0),
        # Secondary: weighted average
        "precision_weighted": precision_score(all_labels, all_preds, average="weighted", zero_division=0),
        "recall_weighted": recall_score(all_labels, all_preds, average="weighted", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        # ROC-AUC
        "roc_auc": roc_auc_score(all_labels, all_probs),
    }

    # --- Print results ---
    print(f"\n{'—' * 60}")
    print("  TEST SET RESULTS")
    print(f"{'—' * 60}")
    print(f"  Accuracy:           {metrics['accuracy']:.4f}")
    print(f"  Precision (Scam):   {metrics['precision_scam']:.4f}")
    print(f"  Recall (Scam):      {metrics['recall_scam']:.4f}")
    print(f"  F1 (Scam):          {metrics['f1_scam']:.4f}")
    print(f"  Precision (Wtd):    {metrics['precision_weighted']:.4f}")
    print(f"  Recall (Wtd):       {metrics['recall_weighted']:.4f}")
    print(f"  F1 (Wtd):           {metrics['f1_weighted']:.4f}")
    print(f"  ROC-AUC:            {metrics['roc_auc']:.4f}")

    # --- Save metrics CSV ---
    metrics_df = pd.DataFrame([{k: round(v, 6) for k, v in metrics.items()}])
    metrics_df.to_csv(TEST_METRICS_PATH, index=False)
    print(f"\n  Metrics saved → {TEST_METRICS_PATH}")

    # --- Confusion matrix ---
    plot_confusion_matrix(all_labels, all_preds)

    # --- Training curves ---
    plot_training_curves()

    print(f"\n{'=' * 60}")
    print("  EVALUATION COMPLETE")
    print(f"{'=' * 60}")

    return metrics


# =============================================================
# CONFUSION MATRIX
# =============================================================
def plot_confusion_matrix(y_true, y_pred):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Ham (0)", "Scam (1)"]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="gray",
    )
    plt.title("Baseline BERT — Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved → {CONFUSION_MATRIX_PATH}")


# =============================================================
# TRAINING CURVES
# =============================================================
def plot_training_curves():
    """
    Plot training loss and validation Scam F1 across epochs.

    Reads from training_log.csv generated by model_training.py.
    """
    if not os.path.exists(TRAINING_LOG_PATH):
        print(f"  WARNING: Training log not found at {TRAINING_LOG_PATH}, skipping curves.")
        return

    log_df = pd.read_csv(TRAINING_LOG_PATH)
    epochs = log_df["epoch"]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # --- Training loss (left y-axis) ---
    color_loss = "#d62728"  # Red
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Training Loss", fontsize=12, color=color_loss)
    line1 = ax1.plot(
        epochs, log_df["train_loss"],
        color=color_loss, marker="o", linewidth=2, markersize=8,
        label="Training Loss",
    )
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.set_xticks(epochs)

    # --- Validation Scam F1 (right y-axis) ---
    ax2 = ax1.twinx()
    color_f1 = "#1f77b4"  # Blue
    ax2.set_ylabel("Validation F1 (Scam)", fontsize=12, color=color_f1)
    line2 = ax2.plot(
        epochs, log_df["val_f1_scam"],
        color=color_f1, marker="s", linewidth=2, markersize=8,
        label="Val F1 (Scam)",
    )
    ax2.tick_params(axis="y", labelcolor=color_f1)

    # --- Combined legend ---
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", fontsize=11)

    plt.title("Baseline BERT — Training Curves", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.savefig(TRAINING_CURVES_PATH, dpi=150)
    plt.close()
    print(f"  Training curves saved → {TRAINING_CURVES_PATH}")


if __name__ == "__main__":
    evaluate_on_test()
