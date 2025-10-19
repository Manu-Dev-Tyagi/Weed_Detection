"""
CNN model training script for weed detection.
This module implements both a simple CNN and transfer learning with MobileNetV2.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    GlobalAveragePooling2D, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2

# Import our preprocessing module
from preprocess import create_data_generators, check_dataset_structure, get_dataset_info

class WeedDetectionTrainer:
    """
    Class to handle training of weed detection models.
    """

    def __init__(self, dataset_dir, model_save_dir="../models"):
        """
        Initialize the trainer.

        Args:
            dataset_dir (str): Path to dataset directory
            model_save_dir (str): Directory to save trained models
        """
        self.dataset_dir = dataset_dir
        self.model_save_dir = model_save_dir
        self.model = None
        self.history = None

        # Create models directory if it doesn't exist
        os.makedirs(model_save_dir, exist_ok=True)

    def create_simple_cnn(self, input_shape=(224, 224, 3)):
        """
        Create a simple CNN model for binary classification.

        Args:
            input_shape (tuple): Input image shape

        Returns:
            tf.keras.Model: Compiled CNN model
        """
        model = Sequential([
            # First convolutional block
            Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D(2, 2),

            # Second convolutional block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),

            # Third convolutional block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),

            # Fourth convolutional block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D(2, 2),

            # Flatten and dense layers
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')  # Binary classification
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def create_transfer_learning_model(self, input_shape=(224, 224, 3)):
        """
        Create a transfer learning model using MobileNetV2.

        Args:
            input_shape (tuple): Input image shape

        Returns:
            tf.keras.Model: Compiled transfer learning model
        """
        # Load pre-trained MobileNetV2 without top layers
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )

        # Freeze base model layers initially
        base_model.trainable = False

        # Add custom top layers
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train_model(self, model_type='simple', epochs=20, batch_size=32, use_callbacks=True):
        """
        Train the model on the dataset.

        Args:
            model_type (str): 'simple' for basic CNN, 'transfer' for MobileNetV2
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            use_callbacks (bool): Whether to use training callbacks

        Returns:
            tf.keras.callbacks.History: Training history
        """
        # Check dataset structure
        if not check_dataset_structure(self.dataset_dir):
            raise ValueError("Dataset structure is incorrect!")

        # Get dataset info
        dataset_info = get_dataset_info(self.dataset_dir)
        print(f"Dataset Info: {dataset_info}")

        if dataset_info['total'] == 0:
            raise ValueError("No images found in dataset!")

        # Create data generators
        print("Creating data generators...")
        train_gen, val_gen = create_data_generators(
            self.dataset_dir,
            self.dataset_dir,
            batch_size=batch_size
        )

        print(f"Training samples: {train_gen.samples}")
        print(f"Validation samples: {val_gen.samples}")
        print(f"Class indices: {train_gen.class_indices}")

        # Create model
        print(f"Creating {model_type} model...")
        if model_type == 'simple':
            self.model = self.create_simple_cnn()
        elif model_type == 'transfer':
            self.model = self.create_transfer_learning_model()
        else:
            raise ValueError("model_type must be 'simple' or 'transfer'")

        # Print model summary
        print("Model architecture:")
        self.model.summary()

        # Setup callbacks
        callbacks = []
        if use_callbacks:
            # Early stopping
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stopping)

            # Model checkpoint
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_path = os.path.join(
                self.model_save_dir,
                f"best_model_{model_type}_{timestamp}.h5"
            )
            model_checkpoint = ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
            callbacks.append(model_checkpoint)

            # Learning rate reduction
            lr_scheduler = ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
            callbacks.append(lr_scheduler)

        # Train the model
        print(f"Starting training for {epochs} epochs...")
        self.history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        # Save final model
        final_model_path = os.path.join(
            self.model_save_dir,
            f"weed_detector_{model_type}.h5"
        )
        self.model.save(final_model_path)
        print(f"Model saved to: {final_model_path}")

        return self.history

    def plot_training_history(self, save_plot=True):
        """
        Plot training history (accuracy and loss curves).

        Args:
            save_plot (bool): Whether to save the plot to file
        """
        if self.history is None:
            print("No training history available. Train a model first.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Loss plot
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()

        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = os.path.join(self.model_save_dir, f"training_history_{timestamp}.png")
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {plot_path}")

        plt.show()

def main():
    """
    Main training function.
    """
    # Configuration
    DATASET_DIR = "../dataset"
    MODEL_SAVE_DIR = "../models"
    MODEL_TYPE = "simple"  # Change to "transfer" for MobileNetV2
    EPOCHS = 15
    BATCH_SIZE = 32

    print("🌱 Weed Detection Model Training")
    print("=" * 50)

    # Initialize trainer
    trainer = WeedDetectionTrainer(DATASET_DIR, MODEL_SAVE_DIR)

    try:
        # Train the model
        history = trainer.train_model(
            model_type=MODEL_TYPE,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            use_callbacks=True
        )

        # Plot training history
        trainer.plot_training_history(save_plot=True)

        # Print final results
        final_train_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]

        print("=" * 50)
        print("🎉 Training completed!")
        print(f"Final training accuracy: {final_train_acc:.4f}")
        print(f"Final validation accuracy: {final_val_acc:.4f}")

        if final_val_acc > 0.8:
            print("✅ Good model performance!")
        elif final_val_acc > 0.6:
            print("⚠️ Moderate performance. Consider more data or hyperparameter tuning.")
        else:
            print("❌ Low performance. Review dataset quality and model architecture.")

    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()