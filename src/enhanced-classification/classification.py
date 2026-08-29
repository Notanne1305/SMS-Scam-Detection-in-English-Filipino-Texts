"""
SMS Scam Classification Pipeline
High-level API for inference and evaluation.
"""

import os
import torch
from typing import Dict, List, Optional, Union
import pandas as pd

from inference import SMSInferencer
from evaluation import SMSClassificationEvaluator


class SMSScamClassifier:
    """
    Complete SMS Scam Detection Pipeline.
    Combines inference and evaluation into a single easy-to-use interface.
    """

    def __init__(
        self,
        enhanced_checkpoint: str,
        baseline_checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        max_len: int = 128
    ):
        """
        Initialize the SMS Scam Classifier.
        
        Args:
            enhanced_checkpoint: Path to enhanced model weights
            baseline_checkpoint: Path to baseline model weights (optional)
            device: "cuda" or "cpu" (auto-detect if None)
            max_len: Maximum sequence length for tokenization
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len

        # Initialize enhanced model
        if not os.path.exists(enhanced_checkpoint):
            raise FileNotFoundError(f"Enhanced checkpoint not found: {enhanced_checkpoint}")
        
        self.enhanced_inferencer = SMSInferencer(
            enhanced_checkpoint,
            classifier_type="enhanced",
            device=self.device,
            max_len=max_len
        )

        # Initialize baseline model (if provided)
        self.baseline_inferencer = None
        if baseline_checkpoint and os.path.exists(baseline_checkpoint):
            self.baseline_inferencer = SMSInferencer(
                baseline_checkpoint,
                classifier_type="baseline",
                device=self.device,
                max_len=max_len
            )
            print(f"✓ Baseline model loaded")

    def predict_single(self, text: str, use_baseline: bool = False) -> Dict:
        """
        Predict on a single SMS message.
        
        Args:
            text: SMS text
            use_baseline: Use baseline model instead of enhanced
            
        Returns:
            Prediction dictionary with label, confidence, and probabilities
        """
        inferencer = self.baseline_inferencer if use_baseline else self.enhanced_inferencer
        if inferencer is None:
            raise ValueError("Requested model not loaded")
        
        return inferencer.predict_single(text)

    def predict_batch(self, texts: List[str], use_baseline: bool = False) -> List[Dict]:
        """
        Predict on multiple SMS messages.
        
        Args:
            texts: List of SMS texts
            use_baseline: Use baseline model instead of enhanced
            
        Returns:
            List of prediction dictionaries
        """
        inferencer = self.baseline_inferencer if use_baseline else self.enhanced_inferencer
        if inferencer is None:
            raise ValueError("Requested model not loaded")
        
        return inferencer.predict_batch(texts)

    def predict_from_csv(
        self,
        csv_path: str,
        text_column: str = 'Text',
        output_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Predict on all SMS in a CSV file.
        
        Args:
            csv_path: Path to CSV file
            text_column: Name of column containing SMS text
            output_path: Where to save predictions (optional)
            
        Returns:
            DataFrame with predictions
        """
        df = pd.read_csv(csv_path)
        texts = df[text_column].values

        print(f"Predicting on {len(texts)} samples...")
        predictions = self.predict_batch(list(texts))

        # Add predictions to dataframe
        df['predicted_label'] = [p['prediction'] for p in predictions]
        df['confidence'] = [p['confidence'] for p in predictions]
        df['prob_ham'] = [p['probabilities']['Ham'] for p in predictions]
        df['prob_scam'] = [p['probabilities']['Scam'] for p in predictions]

        # Save if output path provided
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"✓ Predictions saved to {output_path}")

        return df

    def evaluate_on_test_set(
        self,
        test_data_path: str,
        results_dir: Optional[str] = None,
        generate_plots: bool = True
    ) -> Dict:
        """
        Evaluate models on test dataset.
        
        Args:
            test_data_path: Path to test CSV
            results_dir: Directory to save evaluation results
            generate_plots: Generate visualizations
            
        Returns:
            Evaluation results
        """
        evaluator = SMSClassificationEvaluator(test_data_path, results_dir)
        
        # Get checkpoint paths
        enhanced_ckpt = self.enhanced_inferencer.checkpoint_path if hasattr(
            self.enhanced_inferencer, 'checkpoint_path'
        ) else None
        baseline_ckpt = self.baseline_inferencer.checkpoint_path if (
            self.baseline_inferencer and hasattr(self.baseline_inferencer, 'checkpoint_path')
        ) else None

        comparison = evaluator.run_full_evaluation(
            enhanced_checkpoint=enhanced_ckpt,
            baseline_checkpoint=baseline_ckpt,
            device=self.device,
            generate_plots=generate_plots
        )

        return comparison

    def compare_models(
        self,
        test_data_path: str,
        results_dir: Optional[str] = None,
        generate_plots: bool = True
    ) -> Dict:
        """
        Compare enhanced vs baseline on test set.
        
        Args:
            test_data_path: Path to test CSV
            results_dir: Directory to save results
            generate_plots: Generate visualizations
            
        Returns:
            Comparison results
        """
        if not self.baseline_inferencer:
            raise ValueError("Baseline model not loaded. Cannot compare.")

        evaluator = SMSClassificationEvaluator(test_data_path, results_dir)
        
        # Get checkpoint paths (stored during loading)
        enhanced_ckpt = getattr(
            self.enhanced_inferencer.model, 'checkpoint_path',
            None
        )
        baseline_ckpt = getattr(
            self.baseline_inferencer.model, 'checkpoint_path',
            None
        )

        comparison = evaluator.run_full_evaluation(
            enhanced_checkpoint=enhanced_ckpt,
            baseline_checkpoint=baseline_ckpt,
            device=self.device,
            generate_plots=generate_plots
        )

        return comparison

    def print_model_info(self):
        """Print information about loaded models."""
        print("\n" + "="*60)
        print("SMS SCAM CLASSIFIER - MODEL INFORMATION")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Max Sequence Length: {self.max_len}")
        print(f"\nEnhanced Model: LOADED")
        print(f"  Architecture: Multilingual BERT + Global Max Pooling + Custom Head")
        print(f"  Parameters: 768 → 256 (PReLU) → 64 (PReLU) → 2 (output)")
        if self.baseline_inferencer:
            print(f"\nBaseline Model: LOADED")
            print(f"  Architecture: Multilingual BERT + [CLS] pooling + Linear head")
        else:
            print(f"\nBaseline Model: NOT LOADED")
        print("="*60 + "\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # Paths
    ENHANCED_CHECKPOINT = os.path.join(
        BASE_DIR, "models", "enhanced", "best_enhanced_model_lr2e-05.pth"
    )
    TEST_DATA_PATH = os.path.join(BASE_DIR, "data", "preprocessed", "test_15.csv")

    # Initialize classifier
    classifier = SMSScamClassifier(
        enhanced_checkpoint=ENHANCED_CHECKPOINT,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    classifier.print_model_info()

    # Example 1: Single prediction
    print("\n[Example 1] Single SMS Prediction")
    print("-" * 60)
    test_sms = "Congratulations! You won $1000! Click here to claim."
    result = classifier.predict_single(test_sms)
    print(f"SMS: {test_sms}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Probabilities: {result['probabilities']}")

    # Example 2: Batch prediction on CSV
    print("\n[Example 2] Batch Prediction from CSV")
    print("-" * 60)
    if os.path.exists(TEST_DATA_PATH):
        results_df = classifier.predict_from_csv(
            TEST_DATA_PATH,
            output_path=os.path.join(BASE_DIR, "results", "predictions_enhanced.csv")
        )
        print(f"Predicted on {len(results_df)} samples")
        print(results_df[['Text', 'predicted_label', 'confidence']].head())
