"""
Training visualization script for weed detection.
This module provides comprehensive visualization tools for training analysis.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

from preprocess import create_data_generators, check_dataset_structure

class TrainingVisualizer:
    """
    Class to create comprehensive visualizations for training analysis.
    """

    def __init__(self, model_path=None, history_data=None):
        """
        Initialize the visualizer.

        Args:
            model_path (str): Path to trained model (optional)
            history_data (dict): Training history data (optional)
        """
        self.model_path = model_path
        self.history_data = history_data
        self.model = None

        if model_path and os.path.exists(model_path):
            self.model = load_model(model_path)

    def plot_training_history(self, history_data=None, save_plot=True, figsize=(15, 5)):
        """
        Plot comprehensive training history.

        Args:
            history_data (dict): Training history data
            save_plot (bool): Whether to save the plot
            figsize (tuple): Figure size
        """
        if history_data is None:
            history_data = self.history_data

        if history_data is None:
            print("No training history data available.")
            return

        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=figsize)

        # Plot 1: Accuracy
        axes[0].plot(history_data['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0].plot(history_data['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Loss
        axes[1].plot(history_data['loss'], label='Training Loss', linewidth=2)
        axes[1].plot(history_data['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Plot 3: Learning Rate (if available)
        if 'lr' in history_data:
            axes[2].plot(history_data['lr'], label='Learning Rate', linewidth=2, color='orange')
            axes[2].set_title('Learning Rate', fontsize=14, fontweight='bold')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('Learning Rate')
            axes[2].set_yscale('log')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        else:
            # Plot validation accuracy vs training accuracy difference
            val_acc = np.array(history_data['val_accuracy'])
            train_acc = np.array(history_data['accuracy'])
            acc_diff = train_acc - val_acc

            axes[2].plot(acc_diff, label='Overfitting Gap', linewidth=2, color='red')
            axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[2].set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('Training - Validation Accuracy')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"training_analysis_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Training analysis plot saved to: {plot_path}")

        plt.show()

    def plot_model_architecture(self, save_plot=True):
        """
        Visualize model architecture.

        Args:
            save_plot (bool): Whether to save the plot
        """
        if self.model is None:
            print("No model loaded. Cannot plot architecture.")
            return

        try:
            plot_path = "model_architecture.png" if save_plot else None
            plot_model(
                self.model,
                to_file=plot_path,
                show_shapes=True,
                show_layer_names=True,
                rankdir='TB',
                expand_nested=False,
                dpi=200
            )

            if save_plot:
                print(f"Model architecture saved to: {plot_path}")

        except Exception as e:
            print(f"Could not plot model architecture: {str(e)}")
            print("Note: Install graphviz and pydot for model visualization")

    def analyze_dataset_distribution(self, dataset_dir, save_plot=True):
        """
        Analyze and visualize dataset distribution.

        Args:
            dataset_dir (str): Path to dataset directory
            save_plot (bool): Whether to save plots
        """
        if not check_dataset_structure(dataset_dir):
            print("Dataset structure is incorrect.")
            return

        # Count images in each class
        classes = ['crops', 'weeds']
        counts = {}

        for class_name in classes:
            class_dir = os.path.join(dataset_dir, class_name)
            if os.path.exists(class_dir):
                image_files = [f for f in os.listdir(class_dir)
                              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
                counts[class_name] = len(image_files)
            else:
                counts[class_name] = 0

        # Create visualizations
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Bar plot
        classes_list = list(counts.keys())
        counts_list = list(counts.values())

        bars = axes[0].bar(classes_list, counts_list, color=['green', 'red'], alpha=0.7)
        axes[0].set_title('Dataset Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Number of Images')

        # Add count labels on bars
        for bar, count in zip(bars, counts_list):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                        str(count), ha='center', va='bottom', fontweight='bold')

        # Pie chart
        if sum(counts_list) > 0:
            axes[1].pie(counts_list, labels=classes_list, autopct='%1.1f%%',
                       colors=['green', 'red'], alpha=0.7, startangle=90)
            axes[1].set_title('Class Distribution', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"dataset_distribution_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Dataset distribution plot saved to: {plot_path}")

        plt.show()

        # Print statistics
        total = sum(counts_list)
        if total > 0:
            print(f"\n📊 Dataset Statistics:")
            print(f"Total images: {total}")
            for class_name, count in counts.items():
                percentage = (count / total) * 100
                print(f"{class_name.capitalize()}: {count} ({percentage:.1f}%)")

            # Check balance
            balance_ratio = min(counts_list) / max(counts_list) if max(counts_list) > 0 else 0
            print(f"Balance ratio: {balance_ratio:.3f}")

            if balance_ratio < 0.5:
                print("⚠️ Dataset is imbalanced. Consider data augmentation or resampling.")
            else:
                print("✅ Dataset is reasonably balanced.")

    def plot_sample_images(self, dataset_dir, samples_per_class=4, save_plot=True):
        """
        Display sample images from each class.

        Args:
            dataset_dir (str): Path to dataset directory
            samples_per_class (int): Number of samples to show per class
            save_plot (bool): Whether to save the plot
        """
        if not check_dataset_structure(dataset_dir):
            print("Dataset structure is incorrect.")
            return

        classes = ['crops', 'weeds']
        fig, axes = plt.subplots(2, samples_per_class, figsize=(15, 8))

        for class_idx, class_name in enumerate(classes):
            class_dir = os.path.join(dataset_dir, class_name)
            image_files = [f for f in os.listdir(class_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]

            # Select random samples
            if len(image_files) >= samples_per_class:
                selected_files = np.random.choice(image_files, samples_per_class, replace=False)
            else:
                selected_files = image_files

            for img_idx, img_file in enumerate(selected_files):
                if img_idx >= samples_per_class:
                    break

                img_path = os.path.join(class_dir, img_file)
                img = plt.imread(img_path)

                axes[class_idx, img_idx].imshow(img)
                axes[class_idx, img_idx].set_title(f"{class_name.capitalize()}")
                axes[class_idx, img_idx].axis('off')

            # Fill remaining subplots if not enough images
            for img_idx in range(len(selected_files), samples_per_class):
                axes[class_idx, img_idx].axis('off')

        plt.suptitle('Sample Images from Dataset', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"sample_images_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Sample images plot saved to: {plot_path}")

        plt.show()

    def create_comprehensive_report(self, dataset_dir, history_data=None, save_report=True):
        """
        Create a comprehensive training report with all visualizations.

        Args:
            dataset_dir (str): Path to dataset directory
            history_data (dict): Training history data
            save_report (bool): Whether to save individual plots
        """
        print("📊 Creating Comprehensive Training Report")
        print("=" * 60)

        # 1. Dataset Analysis
        print("\n1. Analyzing dataset distribution...")
        self.analyze_dataset_distribution(dataset_dir, save_plot=save_report)

        # 2. Sample Images
        print("\n2. Displaying sample images...")
        self.plot_sample_images(dataset_dir, save_plot=save_report)

        # 3. Model Architecture
        if self.model is not None:
            print("\n3. Visualizing model architecture...")
            self.plot_model_architecture(save_plot=save_report)

        # 4. Training History
        if history_data is not None:
            print("\n4. Analyzing training history...")
            self.plot_training_history(history_data, save_plot=save_report)

        print("\n✅ Comprehensive report generation completed!")

def main():
    """
    Main visualization function.
    """
    print("📊 Training Visualization Tool")
    print("=" * 50)

    # Configuration
    MODEL_PATH = "../models/weed_detector_simple.h5"  # Update this path
    DATASET_DIR = "../dataset"

    # Check if model exists
    model_exists = os.path.exists(MODEL_PATH)
    if not model_exists:
        print(f"⚠️ Model file not found: {MODEL_PATH}")
        print("Will proceed with dataset analysis only.")

    try:
        # Initialize visualizer
        visualizer = TrainingVisualizer(MODEL_PATH if model_exists else None)

        # Example training history (replace with actual data if available)
        # In practice, you would load this from a saved file or training logs
        example_history = {
            'accuracy': [0.6, 0.7, 0.75, 0.8, 0.82, 0.85, 0.87, 0.88, 0.89, 0.9],
            'val_accuracy': [0.58, 0.68, 0.72, 0.78, 0.79, 0.81, 0.83, 0.84, 0.85, 0.86],
            'loss': [0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.22, 0.20, 0.18],
            'val_loss': [0.85, 0.65, 0.55, 0.45, 0.40, 0.35, 0.30, 0.28, 0.26, 0.24]
        }

        # Create comprehensive report
        visualizer.create_comprehensive_report(
            dataset_dir=DATASET_DIR,
            history_data=example_history if model_exists else None,
            save_report=True
        )

    except Exception as e:
        print(f"❌ Visualization failed: {str(e)}")

if __name__ == "__main__":
    main()