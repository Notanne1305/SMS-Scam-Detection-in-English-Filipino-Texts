"""
SMS Inference Module
Make predictions on new SMS messages using trained classifiers.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import Dict, List, Tuple, Union
import numpy as np


# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================
class EnhancedSMSClassifier(nn.Module):
    """
    Enhanced SMS Classifier using Multilingual BERT.
    Combines global max pooling with a custom classification head.
    """
    def __init__(self, model_name: str = "bert-base-multilingual-cased", num_classes: int = 2):
        super(EnhancedSMSClassifier, self).__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768-dim vector per token

        # Custom Classification Head
        # Linear(768 -> 256) -> PReLU -> Dropout(0.3) -> Linear(256 -> 64) -> PReLU -> Linear(64 -> 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.PReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.PReLU(),
            nn.Linear(64, num_classes)
        )

        self.num_classes = num_classes

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            token_type_ids: Token type IDs / Language IDs [batch_size, seq_len]
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=True
        )

        sequence_output = outputs.last_hidden_state

        # --- GLOBAL MAX POOLING (replaces [CLS]-only) ---
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(sequence_output.size()).float()
        sequence_output = sequence_output.masked_fill(input_mask_expanded == 0, -1e9)
        pooled_output, _ = torch.max(sequence_output, dim=1)

        logits = self.classifier(pooled_output)
        return logits


class BaselineClassifier(nn.Module):
    """
    Baseline SMS Classifier using Multilingual BERT with simple [CLS] token pooling.
    Used for comparison with enhanced model.
    """
    def __init__(self, model_name: str = "bert-base-multilingual-cased", num_classes: int = 2):
        super(BaselineClassifier, self).__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        # Simple classification head: Linear(768 -> 2)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.num_classes = num_classes

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model using [CLS] token pooling.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            token_type_ids: Token type IDs [batch_size, seq_len]
            
        Returns:
            logits: Classification logits [batch_size, num_classes]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # Use [CLS] token (first token) representation
        pooled_output = outputs.pooler_output

        logits = self.classifier(pooled_output)
        return logits


def load_classifier(checkpoint_path: str, device: torch.device, classifier_type: str = "enhanced") -> Tuple[nn.Module, AutoTokenizer]:
    """
    Load a trained classifier from checkpoint.
    
    Args:
        checkpoint_path: Path to the saved model weights
        device: Device to load model onto
        classifier_type: Either "enhanced" or "baseline"
        
    Returns:
        Tuple of (model, tokenizer)
    """
    if classifier_type.lower() == "enhanced":
        model = EnhancedSMSClassifier().to(device)
    elif classifier_type.lower() == "baseline":
        model = BaselineClassifier().to(device)
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"✓ Loaded {classifier_type} model from {checkpoint_path}")
    else:
        print(f"✗ Checkpoint not found: {checkpoint_path}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    return model, tokenizer


# ============================================================================
# INFERENCE ENGINE
# ============================================================================


class SMSInferencer:
    """
    Inference engine for SMS scam/spam detection.
    Handles preprocessing, prediction, and result interpretation.
    """

    # Label mapping
    LABELS = {0: "Ham", 1: "Scam"}
    LABEL_TO_ID = {"Ham": 0, "Scam": 1}

    def __init__(self, 
                 checkpoint_path: str, 
                 classifier_type: str = "enhanced",
                 device: str = None,
                 max_len: int = 128):
        """
        Initialize the inferencer.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            classifier_type: "enhanced" or "baseline"
            device: "cuda" or "cpu" (auto-detect if None)
            max_len: Maximum sequence length for tokenization
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)
        self.classifier_type = classifier_type
        self.max_len = max_len

        # Load model and tokenizer
        self.model, self.tokenizer = load_classifier(checkpoint_path, self.device, classifier_type)
        self.model.eval()

        print(f"✓ Inferencer initialized | Type: {classifier_type} | Device: {self.device}")

    def _get_language_id(self, text: str) -> int:
        """
        Detect language and return Language ID.
        EN=0 / FIL (Filipino/Tagalog)=1
        
        Args:
            text: SMS text
            
        Returns:
            Language ID (0 or 1)
        """
        # Simple heuristic: check for Filipino/Tagalog keywords
        tagalog_keywords = ["ang", "sa", "ng", "ay", "para", "kung", "po", "ba", "na", "ka"]
        text_lower = text.lower()
        tagalog_count = sum(1 for kw in tagalog_keywords if f" {kw} " in f" {text_lower} ")
        
        return 1 if tagalog_count >= 2 else 0

    def preprocess_text(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Preprocess a single SMS for inference.
        
        Args:
            text: Raw SMS text
            
        Returns:
            Dictionary of tokenized inputs
        """
        lang_id = self._get_language_id(text)

        encoding = self.tokenizer(
            str(text),
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors='pt'
        )

        # Assign Language ID to token_type_ids
        token_type_ids = encoding['token_type_ids'].flatten()
        token_type_ids[encoding['attention_mask'].flatten() == 1] = lang_id

        return {
            'input_ids': encoding['input_ids'].to(self.device),
            'attention_mask': encoding['attention_mask'].to(self.device),
            'token_type_ids': token_type_ids.unsqueeze(0).to(self.device)
        }

    @torch.no_grad()
    def predict_single(self, text: str) -> Dict:
        """
        Predict on a single SMS message.
        
        Args:
            text: SMS text
            
        Returns:
            Dictionary with prediction, confidence, and probabilities
        """
        inputs = self.preprocess_text(text)

        logits = self.model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            token_type_ids=inputs['token_type_ids']
        )

        # Get probabilities
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_id = np.argmax(probs)
        pred_label = self.LABELS[pred_id]
        confidence = float(probs[pred_id])

        return {
            "text": text,
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": {
                "Ham": float(probs[0]),
                "Scam": float(probs[1])
            }
        }

    @torch.no_grad()
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict on multiple SMS messages.
        
        Args:
            texts: List of SMS texts
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for text in texts:
            results.append(self.predict_single(text))
        return results

    @torch.no_grad()
    def predict_with_explanation(self, text: str, top_k_tokens: int = 5) -> Dict:
        """
        Predict and return top attention-weighted tokens for explainability.
        
        Args:
            text: SMS text
            top_k_tokens: Number of top tokens to return
            
        Returns:
            Dictionary with prediction and token contributions
        """
        inputs = self.preprocess_text(text)

        logits = self.model(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            token_type_ids=inputs['token_type_ids']
        )

        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_id = np.argmax(probs)
        pred_label = self.LABELS[pred_id]
        confidence = float(probs[pred_id])

        # Decode tokens for explanation
        input_ids = inputs['input_ids'].cpu().numpy()[0]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        
        # Filter out special tokens
        filtered_tokens = [
            t for t in tokens 
            if t not in ['[CLS]', '[SEP]', '[PAD]']
        ][:top_k_tokens]

        return {
            "text": text,
            "prediction": pred_label,
            "confidence": confidence,
            "probabilities": {
                "Ham": float(probs[0]),
                "Scam": float(probs[1])
            },
            "top_tokens": filtered_tokens
        }


def batch_inference(checkpoint_path: str, 
                   texts: List[str],
                   classifier_type: str = "enhanced",
                   device: str = None) -> List[Dict]:
    """
    Convenience function for batch inference without manual inferencer creation.
    
    Args:
        checkpoint_path: Path to trained model checkpoint
        texts: List of SMS texts to classify
        classifier_type: "enhanced" or "baseline"
        device: Device to use
        
    Returns:
        List of prediction dictionaries
    """
    inferencer = SMSInferencer(checkpoint_path, classifier_type, device)
    return inferencer.predict_batch(texts)
