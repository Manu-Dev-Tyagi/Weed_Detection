"""
Data preprocessing module for weed detection.
This module handles image loading, preprocessing, and data augmentation.
"""

import cv2
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import load_img, img_to_array

def create_data_generators(train_dir, val_dir, img_size=(224, 224), batch_size=32):
    """
    Create training and validation data generators with augmentation.

    Args:
        train_dir (str): Directory containing training data
        val_dir (str): Directory containing validation data
        img_size (tuple): Target image size (width, height)
        batch_size (int): Batch size for training

    Returns:
        tuple: (train_generator, validation_generator)
    """
    # Data augmentation for training data
    train_datagen = ImageDataGenerator(
        rescale=1./255,              # Normalize pixel values to [0,1]
        rotation_range=20,           # Random rotation up to 20 degrees
        zoom_range=0.2,              # Random zoom up to 20%
        horizontal_flip=True,        # Random horizontal flip
        width_shift_range=0.1,       # Random horizontal shift
        height_shift_range=0.1,      # Random vertical shift
        brightness_range=[0.8, 1.2], # Random brightness adjustment
        validation_split=0.2         # Use 20% for validation
    )

    # Only rescaling for validation data (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    # Create training generator
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',         # Binary classification: 0=weed, 1=crop
        subset='training',
        shuffle=True,
        seed=42
    )

    # Create validation generator
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False,
        seed=42
    )

    return train_gen, val_gen

def preprocess_single_image(img_path, img_size=(224, 224)):
    """
    Preprocess a single image for prediction.

    Args:
        img_path (str): Path to the image file
        img_size (tuple): Target image size

    Returns:
        numpy.ndarray: Preprocessed image array ready for model input
    """
    try:
        # Load and resize image
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Could not load image from {img_path}")

        # Convert BGR to RGB (OpenCV loads as BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize to target size
        img = cv2.resize(img, img_size)

        # Normalize pixel values to [0,1]
        img = img.astype(np.float32) / 255.0

        # Add batch dimension
        img = np.expand_dims(img, axis=0)

        return img

    except Exception as e:
        print(f"Error preprocessing image {img_path}: {str(e)}")
        return None

def check_dataset_structure(dataset_dir):
    """
    Check if dataset directory has the correct structure.

    Args:
        dataset_dir (str): Path to dataset directory

    Returns:
        bool: True if structure is correct, False otherwise
    """
    required_folders = ['crops', 'weeds']

    if not os.path.exists(dataset_dir):
        print(f"Dataset directory {dataset_dir} does not exist!")
        return False

    for folder in required_folders:
        folder_path = os.path.join(dataset_dir, folder)
        if not os.path.exists(folder_path):
            print(f"Required folder {folder_path} does not exist!")
            return False

        # Check if folder contains images
        image_files = [f for f in os.listdir(folder_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]

        if len(image_files) == 0:
            print(f"Warning: No images found in {folder_path}")
        else:
            print(f"Found {len(image_files)} images in {folder_path}")

    return True

def get_dataset_info(dataset_dir):
    """
    Get information about the dataset.

    Args:
        dataset_dir (str): Path to dataset directory

    Returns:
        dict: Dataset information
    """
    info = {}

    for class_name in ['crops', 'weeds']:
        class_dir = os.path.join(dataset_dir, class_name)
        if os.path.exists(class_dir):
            image_files = [f for f in os.listdir(class_dir)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
            info[class_name] = len(image_files)
        else:
            info[class_name] = 0

    info['total'] = info['crops'] + info['weeds']
    info['balance_ratio'] = min(info['crops'], info['weeds']) / max(info['crops'], info['weeds']) if max(info['crops'], info['weeds']) > 0 else 0

    return info

if __name__ == "__main__":
    # Test the preprocessing functions
    dataset_dir = "../dataset"

    print("Checking dataset structure...")
    if check_dataset_structure(dataset_dir):
        print("✅ Dataset structure is correct!")

        print("\nDataset information:")
        info = get_dataset_info(dataset_dir)
        print(f"Crops: {info['crops']} images")
        print(f"Weeds: {info['weeds']} images")
        print(f"Total: {info['total']} images")
        print(f"Balance ratio: {info['balance_ratio']:.2f}")

        if info['total'] > 0:
            print("\nCreating data generators...")
            try:
                train_gen, val_gen = create_data_generators(dataset_dir, dataset_dir)
                print(f"✅ Data generators created successfully!")
                print(f"Training samples: {train_gen.samples}")
                print(f"Validation samples: {val_gen.samples}")
                print(f"Class indices: {train_gen.class_indices}")
            except Exception as e:
                print(f"❌ Error creating data generators: {str(e)}")
        else:
            print("⚠️ No images found in dataset. Please add images to crops/ and weeds/ folders.")
    else:
        print("❌ Dataset structure is incorrect!")