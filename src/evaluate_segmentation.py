"""
Segmentation evaluation script for multispectral weed detection.
This module provides comprehensive evaluation metrics and visualization for semantic segmentation.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

class SegmentationEvaluator:
    """
    Class to handle comprehensive evaluation of segmentation models.
    """

    def __init__(self, model_path, stacked_dir, masks_dir):
        """
        Initialize the evaluator.

        Args:
            model_path (str): Path to the trained segmentation model
            stacked_dir (str): Directory containing stacked multispectral images
            masks_dir (str): Directory containing ground truth masks
        """
        self.model_path = Path(model_path)
        self.stacked_dir = Path(stacked_dir)
        self.masks_dir = Path(masks_dir)

        self.model = None
        self.predictions = None
        self.ground_truths = None
        self.image_names = []

        # Load the model
        self.load_model()

    def load_model(self):
        """Load the trained segmentation model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print(f"Loading model from: {self.model_path}")

        # Custom objects for loading model with custom metrics
        custom_objects = {
            'dice_coefficient': self.dice_coefficient,
            'dice_loss': self.dice_loss
        }

        self.model = load_model(str(self.model_path), custom_objects=custom_objects)
        print("✅ Model loaded successfully!")

    @staticmethod
    def dice_coefficient(y_true, y_pred, smooth=1e-6):
        """Calculate Dice coefficient."""
        y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
        y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)

        intersection = tf.reduce_sum(y_true_f * y_pred_f)
        return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

    @staticmethod
    def dice_loss(y_true, y_pred):
        """Dice loss function."""
        return 1 - SegmentationEvaluator.dice_coefficient(y_true, y_pred)

    def load_test_data(self):
        """Load test data (stacked images and masks)."""
        stacked_files = sorted(list(self.stacked_dir.glob("stacked_*.npy")))
        mask_files = sorted(list(self.masks_dir.glob("mask_*.npy")))

        if not stacked_files or not mask_files:
            raise ValueError("No test data found!")

        print(f"Found {len(stacked_files)} stacked images and {len(mask_files)} masks")

        # Load and pair files
        test_images = []
        test_masks = []

        for stacked_file in stacked_files:
            # Extract date from filename
            date_part = stacked_file.stem.replace("stacked_", "")
            corresponding_mask = self.masks_dir / f"mask_{date_part}.npy"

            if corresponding_mask.exists():
                # Load stacked image
                img = np.load(stacked_file).astype(np.float32)
                test_images.append(img)

                # Load mask
                mask = np.load(corresponding_mask).astype(np.float32)
                if mask.ndim == 2:
                    mask = np.expand_dims(mask, axis=-1)
                test_masks.append(mask)

                self.image_names.append(date_part)
                print(f"Loaded: {stacked_file.name} -> {corresponding_mask.name}")

        if not test_images:
            raise ValueError("No matching image-mask pairs found!")

        return np.array(test_images), np.array(test_masks)

    def predict_on_test_data(self):
        """Generate predictions on test data."""
        print("Loading test data...")
        test_images, test_masks = self.load_test_data()

        print(f"Test data shape: Images={test_images.shape}, Masks={test_masks.shape}")

        print("Generating predictions...")
        predictions = self.model.predict(test_images, verbose=1)

        # Convert predictions to binary masks
        binary_predictions = (predictions > 0.5).astype(np.float32)

        self.predictions = binary_predictions
        self.ground_truths = test_masks

        print(f"Predictions shape: {predictions.shape}")
        return predictions, test_masks

    def calculate_pixel_metrics(self):
        """Calculate pixel-wise evaluation metrics."""
        if self.predictions is None or self.ground_truths is None:
            raise ValueError("No predictions available. Run predict_on_test_data() first.")

        # Flatten arrays for pixel-wise evaluation
        y_true = self.ground_truths.flatten()
        y_pred = self.predictions.flatten()

        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        # Calculate metrics
        metrics = {
            'accuracy': (tp + tn) / (tp + tn + fp + fn),
            'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'iou': tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0,
            'f1_score': 0,
            'confusion_matrix': cm.tolist()
        }

        # Calculate F1 score
        if metrics['precision'] + metrics['recall'] > 0:
            metrics['f1_score'] = 2 * (metrics['precision'] * metrics['recall']) / (metrics['precision'] + metrics['recall'])

        # Calculate Dice coefficient
        dice = self.calculate_dice_coefficient(y_true, y_pred)
        metrics['dice_coefficient'] = dice

        return metrics

    def calculate_dice_coefficient(self, y_true, y_pred, smooth=1e-6):
        """Calculate Dice coefficient for numpy arrays."""
        intersection = np.sum(y_true * y_pred)
        return (2. * intersection + smooth) / (np.sum(y_true) + np.sum(y_pred) + smooth)

    def calculate_image_wise_metrics(self):
        """Calculate metrics for each individual image."""
        if self.predictions is None or self.ground_truths is None:
            raise ValueError("No predictions available. Run predict_on_test_data() first.")

        image_metrics = []

        for i in range(len(self.predictions)):
            y_true = self.ground_truths[i].flatten()
            y_pred = self.predictions[i].flatten()

            # Calculate metrics for this image
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
            else:
                # Handle case where only one class is present
                if len(np.unique(y_true)) == 1 and len(np.unique(y_pred)) == 1:
                    if y_true[0] == y_pred[0]:
                        tp, tn, fp, fn = len(y_true), 0, 0, 0
                    else:
                        tp, tn, fp, fn = 0, 0, len(y_true), 0
                else:
                    tp = fp = fn = tn = 0

            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
            dice = self.calculate_dice_coefficient(y_true, y_pred)

            image_metrics.append({
                'image_name': self.image_names[i],
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'iou': iou,
                'dice': dice,
                'weed_pixels': int(np.sum(y_true)),
                'predicted_weed_pixels': int(np.sum(y_pred))
            })

        return image_metrics

    def plot_confusion_matrix(self, save_path=None):
        """Plot confusion matrix."""
        metrics = self.calculate_pixel_metrics()
        cm = np.array(metrics['confusion_matrix'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Crop', 'Weed'],
            yticklabels=['Crop', 'Weed']
        )
        plt.title('Segmentation Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        plt.show()

    def visualize_predictions(self, num_samples=3, save_path=None):
        """Visualize predictions alongside ground truth."""
        if self.predictions is None:
            self.predict_on_test_data()

        num_samples = min(num_samples, len(self.predictions))

        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)

        for i in range(num_samples):
            # Load original stacked image for visualization
            stacked_file = self.stacked_dir / f"stacked_{self.image_names[i]}.npy"
            stacked_img = np.load(stacked_file)

            # Create RGB composite for visualization (bands 2,1,0 = R,G,B)
            if stacked_img.shape[2] >= 3:
                rgb_composite = stacked_img[:, :, [2, 1, 0]]  # Assuming RGB order
                rgb_composite = np.clip(rgb_composite, 0, 1)
            else:
                rgb_composite = np.stack([stacked_img[:, :, 0]] * 3, axis=-1)

            # Plot RGB composite
            axes[i, 0].imshow(rgb_composite)
            axes[i, 0].set_title(f'RGB Composite - {self.image_names[i]}')
            axes[i, 0].axis('off')

            # Plot NIR band if available
            if stacked_img.shape[2] >= 5:
                axes[i, 1].imshow(stacked_img[:, :, 4], cmap='gray')  # NIR is usually the 5th band
                axes[i, 1].set_title('NIR Band')
            else:
                axes[i, 1].imshow(stacked_img[:, :, 0], cmap='gray')
                axes[i, 1].set_title('Band 1')
            axes[i, 1].axis('off')

            # Plot ground truth mask
            axes[i, 2].imshow(self.ground_truths[i, :, :, 0], cmap='Reds', alpha=0.8)
            axes[i, 2].set_title('Ground Truth')
            axes[i, 2].axis('off')

            # Plot prediction
            axes[i, 3].imshow(self.predictions[i, :, :, 0], cmap='Reds', alpha=0.8)
            axes[i, 3].set_title('Prediction')
            axes[i, 3].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Predictions visualization saved to: {save_path}")

        plt.show()

    def generate_evaluation_report(self, save_dir="models"):
        """Generate comprehensive evaluation report."""
        print("🔍 Generating Comprehensive Segmentation Evaluation Report")
        print("=" * 70)

        save_dir = Path(save_dir)

        # Generate predictions
        self.predict_on_test_data()

        # Calculate metrics
        pixel_metrics = self.calculate_pixel_metrics()
        image_metrics = self.calculate_image_wise_metrics()

        # Print pixel-wise metrics
        print("\n📊 Pixel-wise Metrics:")
        print("-" * 40)
        print(f"Accuracy: {pixel_metrics['accuracy']:.4f}")
        print(f"Precision: {pixel_metrics['precision']:.4f}")
        print(f"Recall: {pixel_metrics['recall']:.4f}")
        print(f"Specificity: {pixel_metrics['specificity']:.4f}")
        print(f"F1-Score: {pixel_metrics['f1_score']:.4f}")
        print(f"IoU: {pixel_metrics['iou']:.4f}")
        print(f"Dice Coefficient: {pixel_metrics['dice_coefficient']:.4f}")

        # Print image-wise metrics
        print("\n📊 Image-wise Metrics:")
        print("-" * 40)
        for img_metric in image_metrics:
            print(f"{img_metric['image_name']}: IoU={img_metric['iou']:.3f}, "
                  f"Dice={img_metric['dice']:.3f}, Acc={img_metric['accuracy']:.3f}")

        # Calculate average metrics
        avg_metrics = {
            'avg_accuracy': np.mean([m['accuracy'] for m in image_metrics]),
            'avg_precision': np.mean([m['precision'] for m in image_metrics]),
            'avg_recall': np.mean([m['recall'] for m in image_metrics]),
            'avg_iou': np.mean([m['iou'] for m in image_metrics]),
            'avg_dice': np.mean([m['dice'] for m in image_metrics])
        }

        print(f"\n📈 Average Metrics Across Images:")
        print("-" * 40)
        for metric, value in avg_metrics.items():
            print(f"{metric}: {value:.4f}")

        # Generate visualizations
        print("\n🎨 Generating visualizations...")
        self.plot_confusion_matrix(save_dir / "segmentation_confusion_matrix.png")
        self.visualize_predictions(3, save_dir / "segmentation_predictions.png")

        # Save detailed report
        report = {
            'model_path': str(self.model_path),
            'evaluation_date': str(np.datetime64('now')),
            'pixel_metrics': pixel_metrics,
            'image_metrics': image_metrics,
            'average_metrics': avg_metrics,
            'test_images': self.image_names
        }

        report_path = save_dir / "segmentation_evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"📄 Detailed report saved to: {report_path}")

        # Performance interpretation
        print("\n🎯 Performance Interpretation:")
        if avg_metrics['avg_iou'] >= 0.7:
            print("✅ Excellent segmentation performance!")
        elif avg_metrics['avg_iou'] >= 0.5:
            print("🟢 Good segmentation performance!")
        elif avg_metrics['avg_iou'] >= 0.3:
            print("🟡 Moderate performance - consider improvements")
        else:
            print("🔴 Poor performance - significant improvements needed")

        return report

def main():
    """
    Main evaluation function.
    """
    print("🔍 Multispectral Segmentation Model Evaluation")
    print("=" * 60)

    # Configuration
    MODEL_PATH = "models/multispectral_weed_segmentation.h5"
    STACKED_DIR = "dataset/stacked_images"
    MASKS_DIR = "dataset/aligned_masks"
    SAVE_DIR = "models"

    # Check if required files exist
    if not Path(MODEL_PATH).exists():
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train the model first using train_multispectral_model.py")
        return

    if not Path(STACKED_DIR).exists() or not Path(MASKS_DIR).exists():
        print(f"❌ Test data not found!")
        print("Please run stack_and_align.py first to process the data")
        return

    try:
        # Initialize evaluator
        evaluator = SegmentationEvaluator(MODEL_PATH, STACKED_DIR, MASKS_DIR)

        # Generate comprehensive report
        report = evaluator.generate_evaluation_report(SAVE_DIR)

        print("\n✅ Evaluation completed successfully!")

    except Exception as e:
        print(f"❌ Evaluation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()