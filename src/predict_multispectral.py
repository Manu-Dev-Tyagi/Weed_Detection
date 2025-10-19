"""
Multispectral prediction script for trained U-Net weed segmentation model.
This module provides functionality to predict on multispectral images using the trained segmentation model.
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import load_model

class MultispectralWeedPredictor:
    """
    Class to handle multispectral weed detection predictions using trained U-Net model.
    """

    def __init__(self, model_path):
        """
        Initialize the multispectral predictor.

        Args:
            model_path (str): Path to the trained multispectral segmentation model
        """
        self.model_path = Path(model_path)
        self.model = None
        self.input_shape = None

        # Load the model
        self.load_model()

    def load_model(self):
        """Load the trained multispectral segmentation model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print(f"Loading multispectral segmentation model from: {self.model_path}")

        # Custom objects for loading model with custom metrics
        custom_objects = {
            'dice_coefficient': self.dice_coefficient,
            'dice_loss': self.dice_loss
        }

        self.model = load_model(str(self.model_path), custom_objects=custom_objects)
        self.input_shape = self.model.input_shape[1:]  # Remove batch dimension

        print(f"✅ Model loaded successfully!")
        print(f"Expected input shape: {self.input_shape}")
        print(f"Model output shape: {self.model.output_shape}")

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
        return 1 - MultispectralWeedPredictor.dice_coefficient(y_true, y_pred)

    def load_stacked_image(self, stacked_path):
        """
        Load a pre-processed stacked multispectral image.

        Args:
            stacked_path (str): Path to stacked numpy array

        Returns:
            np.ndarray: Preprocessed multispectral image
        """
        if not os.path.exists(stacked_path):
            raise FileNotFoundError(f"Stacked image not found: {stacked_path}")

        # Load stacked image
        stacked_img = np.load(stacked_path).astype(np.float32)

        print(f"Loaded stacked image: {stacked_img.shape}")
        print(f"Value range: [{stacked_img.min():.3f}, {stacked_img.max():.3f}]")

        # Validate shape
        if stacked_img.shape != self.input_shape:
            print(f"Warning: Image shape {stacked_img.shape} doesn't match expected {self.input_shape}")
            if len(stacked_img.shape) == 3 and stacked_img.shape[:2] == self.input_shape[:2]:
                # Handle channel mismatch - use only first 4 channels if available
                if stacked_img.shape[2] >= self.input_shape[2]:
                    stacked_img = stacked_img[:, :, :self.input_shape[2]]
                    print(f"Adjusted to use first {self.input_shape[2]} channels: {stacked_img.shape}")

        return stacked_img

    def load_raw_multispectral(self, band_paths, target_size=(512, 512)):
        """
        Load and stack raw multispectral bands.

        Args:
            band_paths (dict): Dictionary mapping band names to file paths
            target_size (tuple): Target size for resizing

        Returns:
            np.ndarray: Stacked multispectral image
        """
        required_bands = ['blue', 'green', 'red', 'red edge']  # First 4 bands that model expects
        stacked_bands = []

        for band in required_bands:
            if band not in band_paths:
                raise ValueError(f"Missing required band: {band}")

            band_path = band_paths[band]
            if not os.path.exists(band_path):
                raise FileNotFoundError(f"Band file not found: {band_path}")

            # Load band image
            if band_path.lower().endswith('.tif') or band_path.lower().endswith('.tiff'):
                # Use OpenCV for TIFF files
                img = cv2.imread(band_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    raise ValueError(f"Could not load band image: {band_path}")
            else:
                img = cv2.imread(band_path, cv2.IMREAD_GRAYSCALE)

            # Handle multi-channel images
            if len(img.shape) == 3:
                img = img[:, :, 0]  # Take first channel

            # Resize to target size
            img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)

            # Normalize to 0-1 range
            if img.dtype == np.uint16:
                img = img.astype(np.float32) / 65535.0
            elif img.dtype == np.uint8:
                img = img.astype(np.float32) / 255.0
            else:
                img = img.astype(np.float32)

            stacked_bands.append(img)
            print(f"Loaded {band} band: shape={img.shape}, range=[{img.min():.3f}, {img.max():.3f}]")

        # Stack bands along last dimension
        stacked_image = np.stack(stacked_bands, axis=-1)
        print(f"Stacked multispectral image: {stacked_image.shape}")

        return stacked_image

    def predict_segmentation(self, multispectral_image, confidence_threshold=0.5):
        """
        Predict weed segmentation on multispectral image.

        Args:
            multispectral_image (np.ndarray): Input multispectral image
            confidence_threshold (float): Threshold for binary segmentation

        Returns:
            dict: Prediction results
        """
        # Ensure image has batch dimension
        if len(multispectral_image.shape) == 3:
            input_batch = np.expand_dims(multispectral_image, axis=0)
        else:
            input_batch = multispectral_image

        print(f"Predicting on image with shape: {input_batch.shape}")

        # Generate prediction
        prediction = self.model.predict(input_batch, verbose=1)[0]  # Remove batch dimension

        # Convert to binary mask
        binary_mask = (prediction > confidence_threshold).astype(np.uint8)

        # Calculate statistics
        total_pixels = prediction.shape[0] * prediction.shape[1]
        weed_pixels = np.sum(binary_mask)
        crop_pixels = total_pixels - weed_pixels
        weed_percentage = (weed_pixels / total_pixels) * 100

        # Calculate confidence statistics
        avg_confidence = np.mean(prediction)
        max_confidence = np.max(prediction)
        min_confidence = np.min(prediction)

        result = {
            'prediction_mask': prediction[:, :, 0],  # Remove channel dimension
            'binary_mask': binary_mask[:, :, 0],     # Remove channel dimension
            'confidence_threshold': confidence_threshold,
            'statistics': {
                'total_pixels': int(total_pixels),
                'weed_pixels': int(weed_pixels),
                'crop_pixels': int(crop_pixels),
                'weed_percentage': float(weed_percentage),
                'crop_percentage': float(100 - weed_percentage)
            },
            'confidence_stats': {
                'average': float(avg_confidence),
                'maximum': float(max_confidence),
                'minimum': float(min_confidence)
            },
            'input_shape': multispectral_image.shape,
            'output_shape': prediction.shape
        }

        # Print results
        print(f"\n🌾 Segmentation Results:")
        print(f"   Weed Coverage: {weed_percentage:.2f}% ({weed_pixels:,} pixels)")
        print(f"   Crop Coverage: {100-weed_percentage:.2f}% ({crop_pixels:,} pixels)")
        print(f"   Average Confidence: {avg_confidence:.3f}")
        print(f"   Confidence Range: [{min_confidence:.3f}, {max_confidence:.3f}]")

        return result

    def visualize_prediction(self, multispectral_image, prediction_result, save_path=None):
        """
        Visualize the prediction results.

        Args:
            multispectral_image (np.ndarray): Original multispectral image
            prediction_result (dict): Result from predict_segmentation
            save_path (str): Optional path to save visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # Create RGB composite for visualization (assuming bands 2,1,0 are R,G,B)
        if multispectral_image.shape[2] >= 3:
            rgb_composite = multispectral_image[:, :, [2, 1, 0]]  # RGB order
            rgb_composite = np.clip(rgb_composite, 0, 1)
        else:
            rgb_composite = np.stack([multispectral_image[:, :, 0]] * 3, axis=-1)

        # Original RGB composite
        axes[0, 0].imshow(rgb_composite)
        axes[0, 0].set_title('RGB Composite')
        axes[0, 0].axis('off')

        # NIR band if available
        if multispectral_image.shape[2] >= 4:
            axes[0, 1].imshow(multispectral_image[:, :, 3], cmap='gray')
            axes[0, 1].set_title('Red Edge Band')
        else:
            axes[0, 1].imshow(multispectral_image[:, :, 0], cmap='gray')
            axes[0, 1].set_title('Band 1')
        axes[0, 1].axis('off')

        # Raw prediction (confidence map)
        im1 = axes[0, 2].imshow(prediction_result['prediction_mask'], cmap='viridis', vmin=0, vmax=1)
        axes[0, 2].set_title('Prediction Confidence')
        axes[0, 2].axis('off')
        plt.colorbar(im1, ax=axes[0, 2], fraction=0.046)

        # Binary segmentation mask
        axes[1, 0].imshow(prediction_result['binary_mask'], cmap='Reds', alpha=0.8)
        axes[1, 0].set_title('Binary Weed Mask')
        axes[1, 0].axis('off')

        # Overlay on RGB
        overlay = rgb_composite.copy()
        weed_mask = prediction_result['binary_mask']
        overlay[weed_mask == 1] = [1, 0, 0]  # Red for weeds
        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title('Weed Detection Overlay')
        axes[1, 1].axis('off')

        # Statistics
        stats = prediction_result['statistics']
        axes[1, 2].text(0.1, 0.9, f"Weed Coverage: {stats['weed_percentage']:.2f}%",
                       transform=axes[1, 2].transAxes, fontsize=12, weight='bold')
        axes[1, 2].text(0.1, 0.8, f"Crop Coverage: {stats['crop_percentage']:.2f}%",
                       transform=axes[1, 2].transAxes, fontsize=12, weight='bold')
        axes[1, 2].text(0.1, 0.7, f"Total Pixels: {stats['total_pixels']:,}",
                       transform=axes[1, 2].transAxes, fontsize=10)
        axes[1, 2].text(0.1, 0.6, f"Weed Pixels: {stats['weed_pixels']:,}",
                       transform=axes[1, 2].transAxes, fontsize=10)

        conf_stats = prediction_result['confidence_stats']
        axes[1, 2].text(0.1, 0.4, f"Avg Confidence: {conf_stats['average']:.3f}",
                       transform=axes[1, 2].transAxes, fontsize=10)
        axes[1, 2].text(0.1, 0.3, f"Max Confidence: {conf_stats['maximum']:.3f}",
                       transform=axes[1, 2].transAxes, fontsize=10)
        axes[1, 2].text(0.1, 0.2, f"Min Confidence: {conf_stats['minimum']:.3f}",
                       transform=axes[1, 2].transAxes, fontsize=10)

        axes[1, 2].set_title('Prediction Statistics')
        axes[1, 2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")

        plt.show()

    def predict_stacked_image(self, stacked_path, save_visualization=True, save_results=True):
        """
        Complete prediction pipeline for a stacked multispectral image.

        Args:
            stacked_path (str): Path to stacked numpy array
            save_visualization (bool): Whether to save visualization
            save_results (bool): Whether to save results to JSON

        Returns:
            dict: Complete prediction results
        """
        stacked_path = Path(stacked_path)

        print(f"🛰️ Processing multispectral image: {stacked_path.name}")
        print("=" * 60)

        # Load image
        multispectral_image = self.load_stacked_image(stacked_path)

        # Generate prediction
        prediction_result = self.predict_segmentation(multispectral_image)

        # Add metadata
        prediction_result['metadata'] = {
            'input_file': str(stacked_path),
            'prediction_timestamp': datetime.now().isoformat(),
            'model_path': str(self.model_path),
            'expected_input_shape': self.input_shape
        }

        # Save visualization
        if save_visualization:
            viz_path = stacked_path.parent / f"prediction_{stacked_path.stem}.png"
            self.visualize_prediction(multispectral_image, prediction_result, viz_path)

        # Save results
        if save_results:
            results_path = stacked_path.parent / f"results_{stacked_path.stem}.json"

            # Convert numpy arrays to lists for JSON serialization
            json_result = prediction_result.copy()
            json_result['prediction_mask'] = prediction_result['prediction_mask'].tolist()
            json_result['binary_mask'] = prediction_result['binary_mask'].tolist()

            with open(results_path, 'w') as f:
                json.dump(json_result, f, indent=2)
            print(f"Results saved to: {results_path}")

        return prediction_result

    def batch_predict(self, stacked_directory, output_directory=None):
        """
        Predict on all stacked images in a directory.

        Args:
            stacked_directory (str): Directory containing stacked images
            output_directory (str): Directory to save results (optional)
        """
        stacked_dir = Path(stacked_directory)
        if output_directory:
            output_dir = Path(output_directory)
            output_dir.mkdir(exist_ok=True)
        else:
            output_dir = stacked_dir

        stacked_files = list(stacked_dir.glob("stacked_*.npy"))

        if not stacked_files:
            print(f"No stacked files found in {stacked_dir}")
            return

        print(f"🚀 Batch processing {len(stacked_files)} multispectral images...")
        print("=" * 70)

        batch_results = []

        for i, stacked_file in enumerate(stacked_files, 1):
            print(f"\nProcessing {i}/{len(stacked_files)}: {stacked_file.name}")

            try:
                result = self.predict_stacked_image(stacked_file, save_visualization=True, save_results=True)

                # Store summary for batch report
                summary = {
                    'file': stacked_file.name,
                    'weed_percentage': result['statistics']['weed_percentage'],
                    'average_confidence': result['confidence_stats']['average'],
                    'status': 'success'
                }
                batch_results.append(summary)

            except Exception as e:
                print(f"❌ Error processing {stacked_file.name}: {str(e)}")
                batch_results.append({
                    'file': stacked_file.name,
                    'error': str(e),
                    'status': 'failed'
                })

        # Save batch summary
        summary_path = output_dir / "batch_prediction_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'batch_summary': {
                    'total_files': len(stacked_files),
                    'successful': len([r for r in batch_results if r['status'] == 'success']),
                    'failed': len([r for r in batch_results if r['status'] == 'failed']),
                    'timestamp': datetime.now().isoformat()
                },
                'results': batch_results
            }, f, indent=2)

        print(f"\n✅ Batch processing complete!")
        print(f"Summary saved to: {summary_path}")


def main():
    """
    Main function for multispectral prediction.
    """
    print("🛰️ Multispectral Weed Detection Prediction System")
    print("=" * 60)

    # Configuration
    MODEL_PATH = "models/multispectral_weed_segmentation.h5"
    STACKED_DIR = "dataset/stacked_images"

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train the model first using train_multispectral_model.py")
        return

    # Check if data exists
    if not os.path.exists(STACKED_DIR):
        print(f"❌ Stacked images directory not found: {STACKED_DIR}")
        print("Please process data first using stack_and_align.py")
        return

    try:
        # Initialize predictor
        predictor = MultispectralWeedPredictor(MODEL_PATH)

        # Example usage options
        print("\nChoose prediction mode:")
        print("1. Single image prediction")
        print("2. Batch prediction on all images")
        print("3. Test on specific sample")

        choice = input("\nEnter choice (1-3) or press Enter for batch prediction: ").strip()

        if choice == "1":
            # Single image prediction
            stacked_files = list(Path(STACKED_DIR).glob("stacked_*.npy"))
            if stacked_files:
                print(f"\nAvailable files:")
                for i, f in enumerate(stacked_files):
                    print(f"{i+1}. {f.name}")

                file_choice = input("Enter file number: ").strip()
                try:
                    file_idx = int(file_choice) - 1
                    selected_file = stacked_files[file_idx]
                    predictor.predict_stacked_image(selected_file)
                except (ValueError, IndexError):
                    print("Invalid file selection")
            else:
                print("No stacked files found")

        elif choice == "3":
            # Test on first available sample
            stacked_files = list(Path(STACKED_DIR).glob("stacked_*.npy"))
            if stacked_files:
                test_file = stacked_files[0]
                print(f"Testing on: {test_file.name}")
                predictor.predict_stacked_image(test_file)
            else:
                print("No stacked files found for testing")

        else:
            # Default: Batch prediction
            predictor.batch_predict(STACKED_DIR)

    except Exception as e:
        print(f"❌ Prediction failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()