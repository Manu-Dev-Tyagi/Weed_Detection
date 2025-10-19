"""
Model evaluation script for weed detection.
This module provides comprehensive evaluation metrics and visualization tools.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, accuracy_score
)

import tensorflow as tf
from tensorflow.keras.models import load_model

from preprocess import create_data_generators, check_dataset_structure

class ModelEvaluator:
    """
    Class to handle model evaluation and metrics visualization.
    """

    def __init__(self, model_path, dataset_dir):
        """
        Initialize the evaluator.

        Args:
            model_path (str): Path to the trained model file
            dataset_dir (str): Path to dataset directory
        """
        self.model_path = model_path
        self.dataset_dir = dataset_dir
        self.model = None
        self.predictions = None
        self.true_labels = None

        # Load the model
        self.load_model()

    def load_model(self):
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print(f"Loading model from: {self.model_path}")
        self.model = load_model(self.model_path)
        print("✅ Model loaded successfully!")

    def evaluate_on_validation_set(self, batch_size=32):
        """
        Evaluate model on validation dataset.

        Args:
            batch_size (int): Batch size for evaluation

        Returns:
            dict: Evaluation metrics
        """
        if not check_dataset_structure(self.dataset_dir):
            raise ValueError("Dataset structure is incorrect!")

        # Create validation data generator
        _, val_gen = create_data_generators(
            self.dataset_dir,
            self.dataset_dir,
            batch_size=batch_size
        )

        print(f"Evaluating on {val_gen.samples} validation samples...")

        # Get predictions
        predictions = self.model.predict(val_gen, verbose=1)
        predicted_classes = (predictions > 0.5).astype(int).flatten()

        # Get true labels
        true_labels = val_gen.classes

        # Store for visualization
        self.predictions = predictions.flatten()
        self.true_labels = true_labels

        # Calculate metrics
        accuracy = accuracy_score(true_labels, predicted_classes)
        loss, model_accuracy = self.model.evaluate(val_gen, verbose=0)

        print(f"Validation Loss: {loss:.4f}")
        print(f"Validation Accuracy: {model_accuracy:.4f}")

        return {
            'loss': loss,
            'accuracy': model_accuracy,
            'predictions': predictions.flatten(),
            'predicted_classes': predicted_classes,
            'true_labels': true_labels
        }

    def plot_confusion_matrix(self, save_plot=True):
        """
        Plot confusion matrix.

        Args:
            save_plot (bool): Whether to save the plot
        """
        if self.predictions is None or self.true_labels is None:
            print("No evaluation results available. Run evaluate_on_validation_set() first.")
            return

        predicted_classes = (self.predictions > 0.5).astype(int)

        # Create confusion matrix
        cm = confusion_matrix(self.true_labels, predicted_classes)

        # Plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Weed', 'Crop'],
            yticklabels=['Weed', 'Crop']
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        if save_plot:
            plt.savefig(os.path.join(os.path.dirname(self.model_path), 'confusion_matrix.png'),
                       dpi=300, bbox_inches='tight')
            print("Confusion matrix saved!")

        plt.show()

        # Print detailed metrics
        print("\nClassification Report:")
        print(classification_report(
            self.true_labels,
            predicted_classes,
            target_names=['Weed', 'Crop']
        ))

    def plot_roc_curve(self, save_plot=True):
        """
        Plot ROC curve.

        Args:
            save_plot (bool): Whether to save the plot
        """
        if self.predictions is None or self.true_labels is None:
            print("No evaluation results available. Run evaluate_on_validation_set() first.")
            return

        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(self.true_labels, self.predictions)
        roc_auc = auc(fpr, tpr)

        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)

        if save_plot:
            plt.savefig(os.path.join(os.path.dirname(self.model_path), 'roc_curve.png'),
                       dpi=300, bbox_inches='tight')
            print("ROC curve saved!")

        plt.show()

        return roc_auc

    def plot_precision_recall_curve(self, save_plot=True):
        """
        Plot Precision-Recall curve.

        Args:
            save_plot (bool): Whether to save the plot
        """
        if self.predictions is None or self.true_labels is None:
            print("No evaluation results available. Run evaluate_on_validation_set() first.")
            return

        # Calculate PR curve
        precision, recall, _ = precision_recall_curve(self.true_labels, self.predictions)
        pr_auc = auc(recall, precision)

        # Plot PR curve
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR Curve (AUC = {pr_auc:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)

        if save_plot:
            plt.savefig(os.path.join(os.path.dirname(self.model_path), 'precision_recall_curve.png'),
                       dpi=300, bbox_inches='tight')
            print("Precision-Recall curve saved!")

        plt.show()

        return pr_auc

    def plot_prediction_distribution(self, save_plot=True):
        """
        Plot distribution of prediction probabilities.

        Args:
            save_plot (bool): Whether to save the plot
        """
        if self.predictions is None or self.true_labels is None:
            print("No evaluation results available. Run evaluate_on_validation_set() first.")
            return

        plt.figure(figsize=(10, 6))

        # Plot histograms for each class
        weed_preds = self.predictions[self.true_labels == 0]
        crop_preds = self.predictions[self.true_labels == 1]

        plt.hist(weed_preds, bins=30, alpha=0.7, label='Weed (True)', color='red', density=True)
        plt.hist(crop_preds, bins=30, alpha=0.7, label='Crop (True)', color='green', density=True)

        plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold (0.5)')
        plt.xlabel('Prediction Probability')
        plt.ylabel('Density')
        plt.title('Distribution of Prediction Probabilities')
        plt.legend()
        plt.grid(True, alpha=0.3)

        if save_plot:
            plt.savefig(os.path.join(os.path.dirname(self.model_path), 'prediction_distribution.png'),
                       dpi=300, bbox_inches='tight')
            print("Prediction distribution plot saved!")

        plt.show()

    def generate_evaluation_report(self):
        """
        Generate a comprehensive evaluation report.

        Returns:
            dict: Complete evaluation metrics
        """
        print("🔍 Generating Comprehensive Evaluation Report")
        print("=" * 60)

        # Evaluate model
        metrics = self.evaluate_on_validation_set()

        # Generate visualizations
        print("\nGenerating visualizations...")
        self.plot_confusion_matrix(save_plot=True)
        roc_auc = self.plot_roc_curve(save_plot=True)
        pr_auc = self.plot_precision_recall_curve(save_plot=True)
        self.plot_prediction_distribution(save_plot=True)

        # Calculate additional metrics
        predicted_classes = (self.predictions > 0.5).astype(int)
        cm = confusion_matrix(self.true_labels, predicted_classes)

        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn)  # Recall for positive class
        specificity = tn / (tn + fp)  # Recall for negative class
        precision = tp / (tp + fp)
        f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)

        # Compile report
        report = {
            'model_path': self.model_path,
            'total_samples': len(self.true_labels),
            'accuracy': metrics['accuracy'],
            'loss': metrics['loss'],
            'precision': precision,
            'recall_sensitivity': sensitivity,
            'specificity': specificity,
            'f1_score': f1_score,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'confusion_matrix': cm.tolist()
        }

        # Print summary
        print("\n📊 Evaluation Summary:")
        print("-" * 30)
        print(f"Total samples: {report['total_samples']}")
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"Precision: {report['precision']:.4f}")
        print(f"Recall (Sensitivity): {report['recall_sensitivity']:.4f}")
        print(f"Specificity: {report['specificity']:.4f}")
        print(f"F1-Score: {report['f1_score']:.4f}")
        print(f"ROC AUC: {report['roc_auc']:.4f}")
        print(f"PR AUC: {report['pr_auc']:.4f}")

        # Performance interpretation
        print("\n🎯 Performance Interpretation:")
        if report['accuracy'] >= 0.9:
            print("✅ Excellent performance!")
        elif report['accuracy'] >= 0.8:
            print("🟢 Good performance!")
        elif report['accuracy'] >= 0.7:
            print("🟡 Moderate performance - consider improvements")
        else:
            print("🔴 Poor performance - significant improvements needed")

        return report

def main():
    """
    Main evaluation function.
    """
    # Configuration
    MODEL_PATH = "../models/weed_detector_simple.h5"  # Update this path
    DATASET_DIR = "../dataset"

    print("🔍 Weed Detection Model Evaluation")
    print("=" * 50)

    try:
        # Initialize evaluator
        evaluator = ModelEvaluator(MODEL_PATH, DATASET_DIR)

        # Generate comprehensive report
        report = evaluator.generate_evaluation_report()

        print("\n✅ Evaluation completed successfully!")

    except Exception as e:
        print(f"❌ Evaluation failed: {str(e)}")

if __name__ == "__main__":
    main()