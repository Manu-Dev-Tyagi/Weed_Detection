"""
Prediction script for weed detection.
This module provides functionality to predict on single images or batch of images.
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd

import tensorflow as tf
from tensorflow.keras.models import load_model

from preprocess import preprocess_single_image

class WeedPredictor:
    """
    Class to handle weed detection predictions on new images.
    """

    def __init__(self, model_path):
        """
        Initialize the predictor.

        Args:
            model_path (str): Path to the trained model file
        """
        self.model_path = model_path
        self.model = None
        self.class_names = {0: 'Weed', 1: 'Crop'}

        # Load the model
        self.load_model()

    def load_model(self):
        """Load the trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        print(f"Loading model from: {self.model_path}")
        self.model = load_model(self.model_path)
        print("✅ Model loaded successfully!")

    def predict_single_image(self, image_path, show_image=False, confidence_threshold=0.5):
        """
        Predict on a single image.

        Args:
            image_path (str): Path to the image file
            show_image (bool): Whether to display the image with prediction
            confidence_threshold (float): Threshold for classification

        Returns:
            dict: Prediction results
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        # Preprocess the image
        processed_img = preprocess_single_image(image_path)
        if processed_img is None:
            return None

        # Make prediction
        prediction_prob = self.model.predict(processed_img, verbose=0)[0][0]
        predicted_class = int(prediction_prob > confidence_threshold)
        class_name = self.class_names[predicted_class]
        confidence = prediction_prob if predicted_class == 1 else (1 - prediction_prob)

        result = {
            'image_path': image_path,
            'prediction_probability': float(prediction_prob),
            'predicted_class': predicted_class,
            'class_name': class_name,
            'confidence': float(confidence),
            'is_confident': confidence >= 0.7  # High confidence threshold
        }

        # Display result
        emoji = "🌾" if predicted_class == 1 else "🌿"
        confidence_indicator = "🟢" if result['is_confident'] else "🟡"

        print(f"{emoji} {class_name} detected with {confidence:.2f} confidence {confidence_indicator}")

        # Show image if requested
        if show_image:
            self.visualize_prediction(image_path, result)

        return result

    def predict_batch(self, image_directory, save_results=True, show_images=False):
        """
        Predict on a batch of images in a directory.

        Args:
            image_directory (str): Directory containing images
            save_results (bool): Whether to save results to CSV
            show_images (bool): Whether to show images with predictions

        Returns:
            list: List of prediction results
        """
        if not os.path.exists(image_directory):
            raise FileNotFoundError(f"Directory not found: {image_directory}")

        # Get all image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        image_files = [f for f in os.listdir(image_directory)
                      if f.lower().endswith(image_extensions)]

        if not image_files:
            print(f"No image files found in {image_directory}")
            return []

        print(f"Processing {len(image_files)} images...")

        results = []
        for i, image_file in enumerate(image_files, 1):
            image_path = os.path.join(image_directory, image_file)
            print(f"[{i}/{len(image_files)}] Processing: {image_file}")

            try:
                result = self.predict_single_image(image_path, show_image=show_images)
                if result:
                    results.append(result)
            except Exception as e:
                print(f"❌ Error processing {image_file}: {str(e)}")

        # Save results to CSV
        if save_results and results:
            self.save_results_to_csv(results)

        # Print summary
        self.print_batch_summary(results)

        return results

    def visualize_prediction(self, image_path, result):
        """
        Visualize image with prediction overlay.

        Args:
            image_path (str): Path to the image
            result (dict): Prediction result
        """
        # Load and display image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(8, 6))
        plt.imshow(img_rgb)
        plt.axis('off')

        # Add prediction text
        class_name = result['class_name']
        confidence = result['confidence']
        color = 'green' if result['predicted_class'] == 1 else 'red'

        plt.title(f"{class_name} (Confidence: {confidence:.2f})",
                 fontsize=16, fontweight='bold', color=color)

        plt.tight_layout()
        plt.show()

    def save_results_to_csv(self, results, filename=None):
        """
        Save prediction results to CSV file.

        Args:
            results (list): List of prediction results
            filename (str): Output filename (optional)
        """
        if not results:
            print("No results to save.")
            return

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"predictions_{timestamp}.csv"

        # Convert results to DataFrame
        df = pd.DataFrame(results)

        # Add some additional columns for analysis
        df['filename'] = df['image_path'].apply(lambda x: os.path.basename(x))
        df['directory'] = df['image_path'].apply(lambda x: os.path.dirname(x))

        # Save to CSV
        df.to_csv(filename, index=False)
        print(f"Results saved to: {filename}")

    def print_batch_summary(self, results):
        """
        Print summary statistics for batch predictions.

        Args:
            results (list): List of prediction results
        """
        if not results:
            print("No results to summarize.")
            return

        total_images = len(results)
        crop_count = sum(1 for r in results if r['predicted_class'] == 1)
        weed_count = total_images - crop_count
        high_confidence_count = sum(1 for r in results if r['is_confident'])

        print("\n📊 Batch Prediction Summary:")
        print("-" * 40)
        print(f"Total images processed: {total_images}")
        print(f"🌾 Crops detected: {crop_count} ({crop_count/total_images*100:.1f}%)")
        print(f"🌿 Weeds detected: {weed_count} ({weed_count/total_images*100:.1f}%)")
        print(f"🟢 High confidence predictions: {high_confidence_count} ({high_confidence_count/total_images*100:.1f}%)")

        # Average confidence
        avg_confidence = np.mean([r['confidence'] for r in results])
        print(f"📈 Average confidence: {avg_confidence:.3f}")

    def create_prediction_report(self, results):
        """
        Create a detailed prediction report.

        Args:
            results (list): List of prediction results

        Returns:
            dict: Report summary
        """
        if not results:
            return {"error": "No results to analyze"}

        df = pd.DataFrame(results)

        report = {
            'total_predictions': len(results),
            'crop_predictions': len(df[df['predicted_class'] == 1]),
            'weed_predictions': len(df[df['predicted_class'] == 0]),
            'high_confidence_predictions': len(df[df['is_confident'] == True]),
            'average_confidence': df['confidence'].mean(),
            'confidence_std': df['confidence'].std(),
            'min_confidence': df['confidence'].min(),
            'max_confidence': df['confidence'].max()
        }

        return report

def main():
    """
    Main prediction function with command-line interface.
    """
    print("🔍 Weed Detection Prediction Tool")
    print("=" * 50)

    # Configuration
    MODEL_PATH = "../models/weed_detector_simple.h5"  # Update this path

    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found: {MODEL_PATH}")
        print("Please train a model first using train_model.py")
        return

    try:
        # Initialize predictor
        predictor = WeedPredictor(MODEL_PATH)

        # Example usage - modify as needed
        print("\nChoose prediction mode:")
        print("1. Single image prediction")
        print("2. Batch prediction on directory")

        choice = input("Enter choice (1 or 2): ").strip()

        if choice == "1":
            # Single image prediction
            image_path = input("Enter image path: ").strip()
            if image_path:
                result = predictor.predict_single_image(
                    image_path,
                    show_image=True
                )
                if result:
                    print(f"\nDetailed result: {result}")

        elif choice == "2":
            # Batch prediction
            directory_path = input("Enter directory path: ").strip()
            if directory_path:
                results = predictor.predict_batch(
                    directory_path,
                    save_results=True,
                    show_images=False
                )

                if results:
                    report = predictor.create_prediction_report(results)
                    print(f"\nDetailed report: {report}")

        else:
            print("Invalid choice. Exiting.")

    except Exception as e:
        print(f"❌ Prediction failed: {str(e)}")

if __name__ == "__main__":
    main()