"""
Multispectral CNN training script for weed segmentation.
This module implements U-Net architecture for semantic segmentation of weed/crop regions.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
from pathlib import Path

# TensorFlow imports
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate,
    BatchNormalization, Activation, Dropout, Conv2DTranspose
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.metrics import (
    BinaryAccuracy, Precision, Recall, MeanIoU
)
from tensorflow.keras.losses import (
    BinaryCrossentropy, binary_crossentropy
)

# Custom data loader
class MultispectralDataLoader:
    """
    Data loader for multispectral images and masks.
    """

    def __init__(self, stacked_dir, masks_dir, batch_size=4, validation_split=0.2):
        """
        Initialize the data loader.

        Args:
            stacked_dir (str): Directory containing stacked multispectral images
            masks_dir (str): Directory containing aligned masks
            batch_size (int): Batch size for training
            validation_split (float): Fraction of data for validation
        """
        self.stacked_dir = Path(stacked_dir)
        self.masks_dir = Path(masks_dir)
        self.batch_size = batch_size
        self.validation_split = validation_split

        # Load file pairs
        self.file_pairs = self._load_file_pairs()
        self.train_pairs, self.val_pairs = self._split_data()

        print(f"Data loader initialized:")
        print(f"  Total samples: {len(self.file_pairs)}")
        print(f"  Training samples: {len(self.train_pairs)}")
        print(f"  Validation samples: {len(self.val_pairs)}")

    def _load_file_pairs(self):
        """Load and pair stacked images with corresponding masks."""
        pairs = []

        stacked_files = list(self.stacked_dir.glob("stacked_*.npy"))
        mask_files = list(self.masks_dir.glob("mask_*.npy"))

        print(f"Found {len(stacked_files)} stacked files and {len(mask_files)} mask files")

        for stacked_file in stacked_files:
            # Extract date from filename
            date_part = stacked_file.stem.replace("stacked_", "")
            corresponding_mask = self.masks_dir / f"mask_{date_part}.npy"

            if corresponding_mask.exists():
                pairs.append((str(stacked_file), str(corresponding_mask)))
                print(f"Paired: {stacked_file.name} <-> {corresponding_mask.name}")
            else:
                print(f"Warning: No corresponding mask for {stacked_file.name}")

        if not pairs:
            raise ValueError("No valid file pairs found!")

        return pairs

    def _split_data(self):
        """Split data into training and validation sets."""
        np.random.shuffle(self.file_pairs)
        split_idx = int(len(self.file_pairs) * (1 - self.validation_split))
        train_pairs = self.file_pairs[:split_idx]
        val_pairs = self.file_pairs[split_idx:]
        return train_pairs, val_pairs

    def _load_and_preprocess(self, stacked_path, mask_path):
        """Load and preprocess a single sample."""
        # Load stacked multispectral image
        stacked_img = np.load(stacked_path).astype(np.float32)

        # Load mask
        mask = np.load(mask_path).astype(np.float32)

        # Ensure mask is binary
        mask = (mask > 0.5).astype(np.float32)

        # Add batch dimension if needed
        if mask.ndim == 2:
            mask = np.expand_dims(mask, axis=-1)

        return stacked_img, mask

    def _augment_data(self, image, mask):
        """Apply data augmentation."""
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)

        # Random vertical flip
        if np.random.random() > 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)

        # Random rotation (90 degree increments)
        k = np.random.randint(0, 4)
        if k > 0:
            image = np.rot90(image, k)
            mask = np.rot90(mask, k)

        return image, mask

    def create_dataset(self, file_pairs, augment=True):
        """Create TensorFlow dataset from file pairs."""
        def generator():
            for stacked_path, mask_path in file_pairs:
                image, mask = self._load_and_preprocess(stacked_path, mask_path)

                if augment:
                    # Generate multiple augmented versions
                    for _ in range(4):  # 4 augmentations per sample
                        aug_image, aug_mask = self._augment_data(image.copy(), mask.copy())
                        yield aug_image, aug_mask
                else:
                    yield image, mask

        # Get sample to determine shapes
        sample_img, sample_mask = self._load_and_preprocess(file_pairs[0][0], file_pairs[0][1])

        dataset = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=sample_img.shape, dtype=tf.float32),
                tf.TensorSpec(shape=sample_mask.shape, dtype=tf.float32)
            )
        )

        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    def get_datasets(self):
        """Get training and validation datasets."""
        train_dataset = self.create_dataset(self.train_pairs, augment=True)
        val_dataset = self.create_dataset(self.val_pairs, augment=False)

        return train_dataset, val_dataset

class UNetMultispectral:
    """
    U-Net architecture for multispectral image segmentation.
    """

    def __init__(self, input_shape, num_classes=1):
        """
        Initialize U-Net model.

        Args:
            input_shape (tuple): Shape of input images (H, W, C)
            num_classes (int): Number of output classes
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def conv_block(self, inputs, filters, dropout_rate=0.0):
        """Convolutional block with BatchNorm and optional dropout."""
        conv = Conv2D(filters, (3, 3), padding='same')(inputs)
        conv = BatchNormalization()(conv)
        conv = Activation('relu')(conv)

        conv = Conv2D(filters, (3, 3), padding='same')(conv)
        conv = BatchNormalization()(conv)
        conv = Activation('relu')(conv)

        if dropout_rate > 0:
            conv = Dropout(dropout_rate)(conv)

        return conv

    def encoder_block(self, inputs, filters, dropout_rate=0.0):
        """Encoder block with conv block and max pooling."""
        conv = self.conv_block(inputs, filters, dropout_rate)
        pool = MaxPooling2D((2, 2))(conv)
        return conv, pool

    def decoder_block(self, inputs, skip_features, filters, dropout_rate=0.0):
        """Decoder block with upsampling and skip connections."""
        upsample = Conv2DTranspose(filters, (2, 2), strides=2, padding='same')(inputs)
        concat = concatenate([upsample, skip_features])
        conv = self.conv_block(concat, filters, dropout_rate)
        return conv

    def build_model(self):
        """Build U-Net model architecture."""
        inputs = Input(shape=self.input_shape)

        # Encoder
        s1, p1 = self.encoder_block(inputs, 64)
        s2, p2 = self.encoder_block(p1, 128)
        s3, p3 = self.encoder_block(p2, 256, dropout_rate=0.2)
        s4, p4 = self.encoder_block(p3, 512, dropout_rate=0.2)

        # Bottleneck
        b1 = self.conv_block(p4, 1024, dropout_rate=0.3)

        # Decoder
        d1 = self.decoder_block(b1, s4, 512, dropout_rate=0.2)
        d2 = self.decoder_block(d1, s3, 256, dropout_rate=0.2)
        d3 = self.decoder_block(d2, s2, 128)
        d4 = self.decoder_block(d3, s1, 64)

        # Output layer
        if self.num_classes == 1:
            outputs = Conv2D(1, (1, 1), activation='sigmoid')(d4)
        else:
            outputs = Conv2D(self.num_classes, (1, 1), activation='softmax')(d4)

        model = Model(inputs, outputs, name='UNet_Multispectral')
        self.model = model

        return model

    def compile_model(self, learning_rate=1e-4):
        """Compile the model with appropriate loss and metrics."""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")

        # Define custom metrics
        metrics = [
            BinaryAccuracy(name='accuracy'),
            Precision(name='precision'),
            Recall(name='recall'),
            MeanIoU(num_classes=2, name='iou')
        ]

        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=BinaryCrossentropy(),
            metrics=metrics
        )

        return self.model

def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """Calculate Dice coefficient for segmentation evaluation."""
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.cast(tf.reshape(y_pred, [-1]), tf.float32)

    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    """Dice loss function."""
    return 1 - dice_coefficient(y_true, y_pred)

class MultispectralTrainer:
    """
    Main trainer class for multispectral weed segmentation.
    """

    def __init__(self, data_dir="dataset", model_save_dir="models"):
        """
        Initialize the trainer.

        Args:
            data_dir (str): Directory containing processed data
            model_save_dir (str): Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(exist_ok=True)

        self.stacked_dir = self.data_dir / "stacked_images"
        self.masks_dir = self.data_dir / "aligned_masks"

        # Load metadata
        metadata_path = self.data_dir / "multispectral_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = None

    def train_model(self, epochs=50, batch_size=4, learning_rate=1e-4):
        """
        Train the multispectral segmentation model.

        Args:
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            learning_rate (float): Learning rate

        Returns:
            tuple: (model, history)
        """
        print("🚀 Starting multispectral weed segmentation training...")

        # Initialize data loader
        data_loader = MultispectralDataLoader(
            self.stacked_dir,
            self.masks_dir,
            batch_size=batch_size
        )

        # Get datasets
        train_dataset, val_dataset = data_loader.get_datasets()

        # Get input shape from first sample
        for sample_batch in train_dataset.take(1):
            input_shape = sample_batch[0].shape[1:]  # Remove batch dimension
            print(f"Input shape: {input_shape}")
            break

        # Build model
        unet = UNetMultispectral(input_shape)
        model = unet.build_model()
        model = unet.compile_model(learning_rate=learning_rate)

        # Print model summary
        print("Model architecture:")
        model.summary()

        # Setup callbacks
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                self.model_save_dir / f"best_multispectral_model_{timestamp}.h5",
                monitor='val_iou',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            CSVLogger(
                self.model_save_dir / f"training_log_{timestamp}.csv"
            )
        ]

        # Train model
        print(f"Training for {epochs} epochs...")
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )

        # Save final model
        final_model_path = self.model_save_dir / "multispectral_weed_segmentation.h5"
        model.save(final_model_path)
        print(f"Final model saved to: {final_model_path}")

        # Plot training history
        self.plot_training_history(history, timestamp)

        return model, history

    def plot_training_history(self, history, timestamp):
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training')
        axes[0, 1].plot(history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # IoU
        axes[1, 0].plot(history.history['iou'], label='Training')
        axes[1, 0].plot(history.history['val_iou'], label='Validation')
        axes[1, 0].set_title('IoU (Intersection over Union)')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('IoU')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Precision and Recall
        axes[1, 1].plot(history.history['precision'], label='Precision')
        axes[1, 1].plot(history.history['recall'], label='Recall')
        axes[1, 1].set_title('Precision & Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()
        plot_path = self.model_save_dir / f"training_history_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {plot_path}")
        plt.show()

def main():
    """
    Main training function.
    """
    print("🛰️ Multispectral Weed Segmentation Training")
    print("=" * 60)

    # Configuration
    DATA_DIR = "dataset"
    MODEL_SAVE_DIR = "models"
    EPOCHS = 30
    BATCH_SIZE = 2  # Small batch size due to large multispectral images
    LEARNING_RATE = 1e-4

    try:
        # Initialize trainer
        trainer = MultispectralTrainer(DATA_DIR, MODEL_SAVE_DIR)

        # Check if processed data exists
        if not trainer.stacked_dir.exists() or not trainer.masks_dir.exists():
            print("❌ Processed multispectral data not found!")
            print("Please run stack_and_align.py first to process the raw data.")
            return

        # Train model
        model, history = trainer.train_model(
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE
        )

        # Print final results
        final_val_iou = history.history['val_iou'][-1]
        final_val_acc = history.history['val_accuracy'][-1]

        print("=" * 60)
        print("🎉 Training completed!")
        print(f"Final validation IoU: {final_val_iou:.4f}")
        print(f"Final validation accuracy: {final_val_acc:.4f}")

        if final_val_iou > 0.7:
            print("✅ Excellent segmentation performance!")
        elif final_val_iou > 0.5:
            print("🟢 Good segmentation performance!")
        else:
            print("🟡 Moderate performance. Consider more training data or hyperparameter tuning.")

    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()