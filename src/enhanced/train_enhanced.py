import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
from tqdm import tqdm 

# ---------------------------------------------------------
# DYNAMIC PATH ROUTING (Project Root Firewall)
# ---------------------------------------------------------
# Anchors paths relative to project root regardless of execution directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) if "preprocessing" in __file__ or "src" in __file__ else os.getcwd()

PREPROCESSED_DIR = os.path.join(BASE_DIR, "data", "preprocessed")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models", "enhanced")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------
# BLOCK 1: HYPERPARAMETERS & TRAINING CONFIGURATION
# Diagram: AdamW | lr={1e-5, 2e-5, 3e-5} | Grad clipping = 1.0
# ---------------------------------------------------------
MODEL_NAME = "bert-base-multilingual-cased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3

# FIX (item #3): lr is now a list so the diagram's full search range
# {1e-5, 2e-5, 3e-5} is actually tried, not just one hardcoded value.
# train_enhanced_model() loops over this and reports the best-performing LR.
LEARNING_RATES_TO_TRY = [1e-5, 2e-5, 3e-5]
GRAD_CLIP_VALUE = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# BLOCK 2: MULTILINGUAL TOKENIZER & DATASET
# Diagram: 104-lang WordPiece + [CLS] tok1..tokN [SEP] + LangID
# ---------------------------------------------------------
class SMSBilingualDataset(Dataset):
    def __init__(self, texts, labels, languages, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.languages = languages
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]
        lang = str(self.languages[item]).lower() if item < len(self.languages) else 'english'

        # Map Language ID as specified in diagram (EN=0 / FIL=1)
        lang_id = 1 if ('fil' in lang or 'tag' in lang) else 0

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors='pt',
)

        # Explicitly assign Language ID to token_type_ids vector
        # (repurposes BERT's segment-embedding slot as the Language ID embedding —
        # documented in the write-up as an intentional reuse, not a missing embedding table)
        token_type_ids = encoding['token_type_ids'].flatten()
        token_type_ids[encoding['attention_mask'].flatten() == 1] = lang_id

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'token_type_ids': token_type_ids,
            'label': torch.tensor(label, dtype=torch.long)
        }

# ---------------------------------------------------------
# BLOCK 3 & 4: EMBEDDING LAYER, 12 ENCODER LAYERS,
# GLOBAL MAX POOLING & CUSTOM CLASSIFICATION HEAD
# ---------------------------------------------------------
class EnhancedSMSBERT(nn.Module):
    def __init__(self, model_name, num_classes=2):
        super(EnhancedSMSBERT, self).__init__()

        # 12 Transformer Encoder Layers (fine-tuned on EN-FIL data)
        # Includes Embedding Layer: Token + Segment + Positional + Language ID
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768-dim vector per token

        # Custom Classification Head
        # Linear(768 -> 256) -> PReLU -> Dropout(0.3) -> Linear(256 -> 64) -> PReLU -> Linear(64 -> 2)
        # FIX (item #2): 84 -> 64 to match the diagram's Dense layer 2 spec.
        # The final Linear(64 -> num_classes) is the necessary projection to logit
        # space before the loss function's internal softmax — the diagram's "Softmax(2)"
        # box corresponds to this projection + the softmax applied inside CrossEntropyLoss
        # during training (see inference note in train loop below).
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.PReLU(),  # f(x) = max(ax, x), a learnable
            nn.Dropout(0.3),  # 30% neurons zeroed
            nn.Linear(256, 64),   # was 84 — now matches diagram
            nn.PReLU(),  # learnable activation
            nn.Linear(64, num_classes)  # raw logits -> [p_scam, p_ham] via softmax at inference
        )

    def forward(self, input_ids, attention_mask, token_type_ids):
        # Pass through Embedding + 12 Transformer Encoder Layers
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )

        # Last hidden state sequence: (batch_size, seq_len, 768)
        sequence_output = outputs.last_hidden_state

        # --- GLOBAL MAX POOLING (replaces [CLS]-only) ---
        # All token hidden states h_1, h_2 ... h_n (768-dim each) -> max(h_1..h_n) per dimension
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()

        # FIX (item #1 — critical bug): the original in-place assignment
        #   sequence_output[input_mask_expanded == 0] = -1e9
        # mutates a tensor that autograd still needs for backprop through BERT's
        # last encoder layer, and will raise:
        #   RuntimeError: one of the variables needed for gradient computation
        #   has been modified by an inplace operation
        # masked_fill returns a NEW tensor instead of mutating sequence_output in place.
        sequence_output = sequence_output.masked_fill(input_mask_expanded == 0, -1e9)

        # Max pooling across sequence dimension -> 768-dim vector
        pooled_output, _ = torch.max(sequence_output, dim=1)

        # Pass through Custom Classification Head
        logits = self.classifier(pooled_output)
        return logits

# ---------------------------------------------------------
# BLOCK 5: TRAINING CONFIGURATION & CHECKPOINTING ROUTINE
# ---------------------------------------------------------
def train_one_config(train_loader, val_loader, learning_rate, class_weights_tensor):
    """Trains one full run at a given learning rate. Returns best val F1 and checkpoint path."""
    model = EnhancedSMSBERT(MODEL_NAME).to(DEVICE)

    # FIX (item #4): weighted loss function added, using inverse class frequency.
    # SMOTE (applied upstream when building train_70_balanced.csv) rebalances the
    # dataset by oversampling; the weighted loss is an additional safeguard directly
    # matching the proposal's "SMOTE oversampling AND a weighted loss function" plan.
    # If train_70_balanced.csv is already perfectly balanced, these weights will end
    # up ~ [1.0, 1.0] and this becomes a no-op — safe either way.
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    best_val_f1 = 0.0
    checkpoint_path = os.path.join(MODEL_SAVE_DIR, f"best_enhanced_model_lr{learning_rate}.pth")

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (lr={learning_rate})"):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            token_type_ids = batch['token_type_ids'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            logits = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(logits, labels)

            total_train_loss += loss.item()
            loss.backward()

            # Grad clipping: clip value = 1.0 (as specified in diagram)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_VALUE)
            optimizer.step()

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation Loop
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                token_type_ids = batch['token_type_ids'].to(DEVICE)
                labels = batch['label'].to(DEVICE)

                logits = model(input_ids, attention_mask, token_type_ids)
                preds = torch.argmax(logits, dim=1)

                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_true, val_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(val_true, val_preds, average='binary')

        print(f"  [lr={learning_rate}] Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} "
              f"| Val Acc: {val_acc:.4f} | Val Precision: {precision:.4f} | Val Recall: {recall:.4f} | Val F1: {f1:.4f}")

        # Checkpointing: saves best weights for this learning rate
        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> [CHECKPOINT] Saved new best model weights for lr={learning_rate}!")

    return best_val_f1, checkpoint_path


def train_enhanced_model():
    print("========================================")
    print(" TRAINING ENHANCED BILINGUAL BERT MODEL")
    print("========================================\n")
    print(f"Device: {DEVICE}")

    train_path = os.path.join(PREPROCESSED_DIR, "train_70_balanced.csv")
    val_path = os.path.join(PREPROCESSED_DIR, "val_15.csv")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print(f"Error: Missing split files in {PREPROCESSED_DIR}. Run preprocessing scripts first.")
        return

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    print(f"Loaded Balanced Train Set: {len(train_df)} rows")
    print(f"Loaded Validation Set:     {len(val_df)} rows\n")

    # Compute class weights from the actual training labels (see FIX item #4 above).
    class_weights_np = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_df['Label'].values),
        y=train_df['Label'].values
    )
    class_weights_tensor = torch.tensor(class_weights_np, dtype=torch.float32).to(DEVICE)
    print(f"Computed class weights [Ham, Scam]: {class_weights_np}\n")

    # Initialize Multilingual Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Safely extract Language column if available, else default
    train_langs = train_df['Language'].values if 'Language' in train_df.columns else ['English']*len(train_df)
    val_langs = val_df['Language'].values if 'Language' in val_df.columns else ['English']*len(val_df)

    train_dataset = SMSBilingualDataset(train_df['Text'].values, train_df['Label'].values, train_langs, tokenizer, MAX_LEN)
    val_dataset = SMSBilingualDataset(val_df['Text'].values, val_df['Label'].values, val_langs, tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # FIX (item #3): actually loop over the diagram's learning-rate search range
    # instead of training once at a hardcoded value. Each run gets its own checkpoint;
    # the best-performing LR overall is reported at the end.
    print("--- Learning Rate Search Started ---")
    results = {}
    for lr in LEARNING_RATES_TO_TRY:
        print(f"\n>>> Training with learning_rate = {lr}")
        best_f1, ckpt_path = train_one_config(train_loader, val_loader, lr, class_weights_tensor)
        results[lr] = (best_f1, ckpt_path)

    best_lr = max(results, key=lambda k: results[k][0])
    best_f1_overall, best_ckpt_overall = results[best_lr]

    print("\n========================================")
    print(" LEARNING RATE SEARCH COMPLETE")
    for lr, (f1, ckpt) in results.items():
        marker = "  <-- BEST" if lr == best_lr else ""
        print(f"  lr={lr}: best Val F1 = {f1:.4f}{marker}")
    print(f"\n Overall Best Val F1: {best_f1_overall:.4f} (lr={best_lr})")
    print(f" Best Weights Checkpointed at: {best_ckpt_overall}")
    print("========================================")

if __name__ == "__main__":
    train_enhanced_model()