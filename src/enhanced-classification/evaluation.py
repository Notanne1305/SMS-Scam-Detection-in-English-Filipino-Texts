"""
SMS Classification Evaluation Module
Evaluate enhanced vs baseline models with comprehensive metrics and comparison.
"""

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from inference import SMSInferencer


class SMSClassificationEvaluator:
    """
    Comprehensive evaluation framework for SMS scam classification.
    Compares baseline vs enhanced models with detailed metrics and visualizations.
    """

    def __init__(self, test_data_path: str, results_dir: str = None):
        """
        Initialize evaluator.
        
        Args:
            test_data_path: Path to test CSV file (must have 'Text' and 'Label' columns)
            results_dir: Directory to save evaluation results
        """
        self.test_data_path = test_data_path
        self.results_dir = results_dir or os.path.join(
            os.path.dirname(__file__), "..", "..", "results", "metrics"
        )
        os.makedirs(self.results_dir, exist_ok=True)

        # Load test data
        if not os.path.exists(test_data_path):
            raise FileNotFoundError(f"Test data not found: {test_data_path}")
        
        self.test_df = pd.read_csv(test_data_path)
        self.texts = self.test_df['Text'].values
        self.true_labels = self.test_df['Label'].values
        
        print(f"✓ Loaded test data: {len(self.test_df)} samples")
        print(f"  Label distribution: {dict(zip(*np.unique(self.true_labels, return_counts=True)))}")

    def evaluate_model(
        self, 
        checkpoint_path: str, 
        classifier_type: str = "enhanced",
        device: str = None
    ) -> Dict:
        """
        Evaluate a single model on test data.
        
        Args:
            checkpoint_path: Path to model checkpoint
            classifier_type: "enhanced" or "baseline"
            device: "cuda" or "cpu"
            
        Returns:
            Dictionary with comprehensive metrics
        """
        print(f"\n{'='*60}")
        print(f"Evaluating {classifier_type.upper()} Model")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"{'='*60}")

        # Initialize inferencer
        inferencer = SMSInferencer(checkpoint_path, classifier_type, device)

        # Get predictions
        print("\nGenerating predictions...")
        predictions = inferencer.predict_batch(list(self.texts))
        
        # Extract predictions and probabilities
        pred_labels = np.array([p['prediction'] for p in predictions])
        pred_ids = np.array([1 if p['prediction'] == 'Scam' else 0 for p in predictions])
        confidences = np.array([p['probabilities']['Scam'] for p in predictions])

        # Compute metrics
        print("Computing metrics...")
        metrics = {
            'model_type': classifier_type,
            'checkpoint': checkpoint_path,
            'test_samples': len(self.test_df),
            'accuracy': accuracy_score(self.true_labels, pred_ids),
            'precision': precision_score(self.true_labels, pred_ids, zero_division=0),
            'recall': recall_score(self.true_labels, pred_ids, zero_division=0),
            'f1': f1_score(self.true_labels, pred_ids, zero_division=0),
            'roc_auc': roc_auc_score(self.true_labels, confidences),
            'confusion_matrix': confusion_matrix(self.true_labels, pred_ids),
            'classification_report': classification_report(
                self.true_labels, pred_ids, 
                target_names=['Ham', 'Scam'],
                digits=4
            ),
            'predictions': pred_ids,
            'confidences': confidences,
            'true_labels': self.true_labels,
        }

        # Print metrics
        print(f"\n✓ EVALUATION RESULTS ({classifier_type.upper()})")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"\n{metrics['classification_report']}")

        return metrics

    def compare_models(
        self,
        enhanced_checkpoint: str,
        baseline_checkpoint: Optional[str] = None,
        device: str = None
    ) -> Dict:
        """
        Compare enhanced model with baseline.
        
        Args:
            enhanced_checkpoint: Path to enhanced model weights
            baseline_checkpoint: Path to baseline model weights
            device: "cuda" or "cpu"
            
        Returns:
            Dictionary with comparison results
        """
        # Evaluate enhanced model
        enhanced_metrics = self.evaluate_model(enhanced_checkpoint, "enhanced", device)

        # Evaluate baseline if provided
        comparison = {
            'enhanced': enhanced_metrics,
            'baseline': None,
            'improvement': {}
        }

        if baseline_checkpoint and os.path.exists(baseline_checkpoint):
            baseline_metrics = self.evaluate_model(baseline_checkpoint, "baseline", device)
            comparison['baseline'] = baseline_metrics

            # Calculate improvements
            print(f"\n{'='*60}")
            print("IMPROVEMENT: Enhanced vs Baseline")
            print(f"{'='*60}")
            
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                enhanced_val = enhanced_metrics[metric]
                baseline_val = baseline_metrics[metric]
                improvement = enhanced_val - baseline_val
                pct_improvement = (improvement / baseline_val * 100) if baseline_val != 0 else 0
                
                comparison['improvement'][metric] = {
                    'enhanced': enhanced_val,
                    'baseline': baseline_val,
                    'delta': improvement,
                    'pct_change': pct_improvement
                }
                
                symbol = "↑" if improvement > 0 else "↓" if improvement < 0 else "="
                print(f"  {metric.upper():12} {symbol} {improvement:+.4f} ({pct_improvement:+.2f}%)")

        return comparison

    def save_comparison_report(self, comparison: Dict, output_path: Optional[str] = None) -> str:
        """
        Save comparison report to file.
        
        Args:
            comparison: Comparison dictionary from compare_models()
            output_path: Where to save report (auto-generated if None)
            
        Returns:
            Path to saved report
        """
        output_path = output_path or os.path.join(self.results_dir, "evaluation_report.txt")
        
        with open(output_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("SMS SCAM DETECTION - MODEL EVALUATION REPORT\n")
            f.write("=" * 70 + "\n\n")

            # Enhanced model metrics
            f.write("ENHANCED MODEL METRICS\n")
            f.write("-" * 70 + "\n")
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                f.write(f"  {metric.upper():12}: {comparison['enhanced'][metric]:.4f}\n")
            f.write(f"\n{comparison['enhanced']['classification_report']}\n\n")

            # Baseline model metrics (if available)
            if comparison['baseline']:
                f.write("BASELINE MODEL METRICS\n")
                f.write("-" * 70 + "\n")
                for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                    f.write(f"  {metric.upper():12}: {comparison['baseline'][metric]:.4f}\n")
                f.write(f"\n{comparison['baseline']['classification_report']}\n\n")

                # Improvements
                f.write("IMPROVEMENT (Enhanced vs Baseline)\n")
                f.write("-" * 70 + "\n")
                for metric, values in comparison['improvement'].items():
                    f.write(f"  {metric.upper():12}: {values['delta']:+.4f} ({values['pct_change']:+.2f}%)\n")

        print(f"\n✓ Report saved to {output_path}")
        return output_path

    def plot_confusion_matrices(self, comparison: Dict, output_dir: Optional[str] = None) -> List[str]:
        """
        Plot confusion matrices for both models.
        
        Args:
            comparison: Comparison dictionary from compare_models()
            output_dir: Directory to save plots
            
        Returns:
            List of saved plot paths
        """
        output_dir = output_dir or self.results_dir
        saved_paths = []

        fig, axes = plt.subplots(1, 2 if comparison['baseline'] else 1, figsize=(12, 4))
        if comparison['baseline'] is None:
            axes = [axes]

        # Enhanced model confusion matrix
        cm_enhanced = comparison['enhanced']['confusion_matrix']
        sns.heatmap(
            cm_enhanced, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Ham', 'Scam'], yticklabels=['Ham', 'Scam'],
            cbar=False
        )
        axes[0].set_title('Enhanced Model - Confusion Matrix', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')

        # Baseline model confusion matrix (if available)
        if comparison['baseline']:
            cm_baseline = comparison['baseline']['confusion_matrix']
            sns.heatmap(
                cm_baseline, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Ham', 'Scam'], yticklabels=['Ham', 'Scam'],
                cbar=False
            )
            axes[1].set_title('Baseline Model - Confusion Matrix', fontsize=12, fontweight='bold')
            axes[1].set_ylabel('True Label')
            axes[1].set_xlabel('Predicted Label')

        plt.tight_layout()
        path = os.path.join(output_dir, "confusion_matrices.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        saved_paths.append(path)
        print(f"✓ Confusion matrices saved to {path}")
        plt.close()

        return saved_paths

    def plot_metrics_comparison(self, comparison: Dict, output_dir: Optional[str] = None) -> str:
        """
        Plot side-by-side metrics comparison.
        
        Args:
            comparison: Comparison dictionary from compare_models()
            output_dir: Directory to save plot
            
        Returns:
            Path to saved plot
        """
        if not comparison['baseline']:
            print("⚠ Baseline model not available for comparison plot")
            return None

        output_dir = output_dir or self.results_dir
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        enhanced_vals = [comparison['enhanced'][m] for m in metrics]
        baseline_vals = [comparison['baseline'][m] for m in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, enhanced_vals, width, label='Enhanced', color='steelblue')
        bars2 = ax.bar(x + width/2, baseline_vals, width, label='Baseline', color='coral')

        ax.set_ylabel('Score', fontsize=11)
        ax.set_title('SMS Scam Detection: Enhanced vs Baseline Model Comparison', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in metrics])
        ax.legend()
        ax.set_ylim([0, 1.05])
        ax.grid(axis='y', alpha=0.3)

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        path = os.path.join(output_dir, "metrics_comparison.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"✓ Metrics comparison plot saved to {path}")
        plt.close()

        return path

    def plot_roc_curves(self, comparison: Dict, output_dir: Optional[str] = None) -> str:
        """
        Plot ROC curves for both models.
        
        Args:
            comparison: Comparison dictionary from compare_models()
            output_dir: Directory to save plot
            
        Returns:
            Path to saved plot
        """
        output_dir = output_dir or self.results_dir

        fig, ax = plt.subplots(figsize=(8, 6))

        # Enhanced model ROC curve
        fpr_enh, tpr_enh, _ = roc_curve(
            comparison['enhanced']['true_labels'],
            comparison['enhanced']['confidences']
        )
        auc_enh = comparison['enhanced']['roc_auc']
        ax.plot(fpr_enh, tpr_enh, label=f'Enhanced (AUC={auc_enh:.4f})', 
                linewidth=2, color='steelblue')

        # Baseline model ROC curve (if available)
        if comparison['baseline']:
            fpr_base, tpr_base, _ = roc_curve(
                comparison['baseline']['true_labels'],
                comparison['baseline']['confidences']
            )
            auc_base = comparison['baseline']['roc_auc']
            ax.plot(fpr_base, tpr_base, label=f'Baseline (AUC={auc_base:.4f})', 
                    linewidth=2, color='coral')

        # Random classifier line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')

        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate', fontsize=11)
        ax.set_title('ROC Curves - SMS Scam Detection', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(output_dir, "roc_curves.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        print(f"✓ ROC curves saved to {path}")
        plt.close()

        return path

    def save_metrics_to_csv(self, comparison: Dict, output_path: Optional[str] = None) -> str:
        """
        Save metrics to CSV for easy viewing.
        
        Args:
            comparison: Comparison dictionary from compare_models()
            output_path: Where to save CSV (auto-generated if None)
            
        Returns:
            Path to saved CSV
        """
        output_path = output_path or os.path.join(self.results_dir, "metrics_summary.csv")

        rows = []
        
        # Enhanced metrics
        rows.append({
            'Model': 'Enhanced',
            'Accuracy': comparison['enhanced']['accuracy'],
            'Precision': comparison['enhanced']['precision'],
            'Recall': comparison['enhanced']['recall'],
            'F1-Score': comparison['enhanced']['f1'],
            'ROC-AUC': comparison['enhanced']['roc_auc']
        })

        # Baseline metrics (if available)
        if comparison['baseline']:
            rows.append({
                'Model': 'Baseline',
                'Accuracy': comparison['baseline']['accuracy'],
                'Precision': comparison['baseline']['precision'],
                'Recall': comparison['baseline']['recall'],
                'F1-Score': comparison['baseline']['f1'],
                'ROC-AUC': comparison['baseline']['roc_auc']
            })

        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        print(f"✓ Metrics CSV saved to {output_path}")
        return output_path

    def run_full_evaluation(
        self,
        enhanced_checkpoint: str,
        baseline_checkpoint: Optional[str] = None,
        device: str = None,
        generate_plots: bool = True
    ) -> Dict:
        """
        Run complete evaluation pipeline.
        
        Args:
            enhanced_checkpoint: Path to enhanced model
            baseline_checkpoint: Path to baseline model (optional)
            device: "cuda" or "cpu"
            generate_plots: Whether to generate visualizations
            
        Returns:
            Complete comparison results
        """
        # Compare models
        comparison = self.compare_models(enhanced_checkpoint, baseline_checkpoint, device)

        # Save results
        self.save_comparison_report(comparison)
        self.save_metrics_to_csv(comparison)

        # Generate visualizations
        if generate_plots:
            self.plot_confusion_matrices(comparison)
            self.plot_metrics_comparison(comparison)
            self.plot_roc_curves(comparison)

        return comparison


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    # Configuration
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    TEST_DATA_PATH = os.path.join(BASE_DIR, "data", "preprocessed", "test_15.csv")
    
    ENHANCED_CHECKPOINT = os.path.join(
        BASE_DIR, "models", "enhanced", "best_enhanced_model_lr2e-05.pth"
    )
    BASELINE_CHECKPOINT = None  # Set to path if available
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Run evaluation
    evaluator = SMSClassificationEvaluator(TEST_DATA_PATH)
    comparison = evaluator.run_full_evaluation(
        enhanced_checkpoint=ENHANCED_CHECKPOINT,
        baseline_checkpoint=BASELINE_CHECKPOINT,
        device=DEVICE,
        generate_plots=True
    )

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {evaluator.results_dir}")
