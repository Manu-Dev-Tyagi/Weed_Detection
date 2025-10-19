"""
Multispectral image stacking and alignment script for drone-based weed detection.
This module processes drone images with multiple spectral bands and aligns them with labeled masks.
"""

import os
import re
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime
from collections import defaultdict
import json

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
except ImportError:
    GDAL_AVAILABLE = False
    print("Warning: GDAL not available. Using OpenCV for TIFF reading (may have limitations)")

class MultispectralProcessor:
    """
    Class to handle multispectral drone image processing and alignment.
    """

    def __init__(self, drone_dir, mask_dir, output_dir="dataset"):
        """
        Initialize the multispectral processor.

        Args:
            drone_dir (str): Directory containing drone images
            mask_dir (str): Directory containing labeled masks
            output_dir (str): Base directory for output
        """
        self.drone_dir = Path(drone_dir)
        self.mask_dir = Path(mask_dir)
        self.output_dir = Path(output_dir)

        # Create output directories
        self.stacked_dir = self.output_dir / "stacked_images"
        self.masks_output_dir = self.output_dir / "aligned_masks"
        self.stacked_dir.mkdir(exist_ok=True)
        self.masks_output_dir.mkdir(exist_ok=True)

        # Spectral bands in order: Blue, Green, Red, Red Edge, NIR
        self.spectral_bands = ['blue', 'green', 'red', 'red edge', 'nir']
        self.band_wavelengths = {
            'blue': '450-495 nm',
            'green': '495-570 nm',
            'red': '620-750 nm',
            'red edge': '705-745 nm',
            'nir': '750-900 nm'
        }

        self.processed_data = {}

    def extract_date_from_filename(self, filename):
        """
        Extract date from filename using regex patterns.

        Args:
            filename (str): Input filename

        Returns:
            str: Extracted date or None
        """
        # Pattern for dates like 12-8-22, 13-7-22, etc.
        patterns = [
            r'(\d{1,2}-\d{1,2}-\d{2,4})',
            r'(\d{1,2}-\d{1,2}-\d{4})'
        ]

        for pattern in patterns:
            match = re.search(pattern, filename)
            if match:
                return match.group(1)
        return None

    def normalize_date_format(self, date_str):
        """
        Normalize date format for consistent matching.

        Args:
            date_str (str): Input date string

        Returns:
            str: Normalized date string
        """
        if not date_str:
            return None

        # Convert 7-9-2022 to 7-9-22 format for consistency
        if date_str.endswith('2022'):
            date_str = date_str.replace('2022', '22')

        return date_str

    def group_images_by_date(self):
        """
        Group drone images by date and spectral band.

        Returns:
            dict: Grouped images by date
        """
        grouped_images = defaultdict(lambda: defaultdict(str))

        print("Scanning drone images...")
        for img_file in self.drone_dir.glob("*.tif"):
            filename = img_file.name
            date = self.extract_date_from_filename(filename)

            if date:
                normalized_date = self.normalize_date_format(date)

                # Extract spectral band
                band = None
                for spec_band in self.spectral_bands:
                    if spec_band.lower() in filename.lower():
                        band = spec_band
                        break

                if band:
                    grouped_images[normalized_date][band] = str(img_file)
                    print(f"Found: {normalized_date} - {band} -> {filename}")
                else:
                    print(f"Warning: Could not identify band for {filename}")
            else:
                print(f"Warning: Could not extract date from {filename}")

        return dict(grouped_images)

    def find_corresponding_mask(self, date):
        """
        Find the corresponding mask file for a given date.

        Args:
            date (str): Date string

        Returns:
            str: Path to mask file or None
        """
        print(f"Looking for mask for date: {date}")

        for mask_file in self.mask_dir.glob("*.png"):
            mask_filename = mask_file.name
            mask_date = self.extract_date_from_filename(mask_filename)

            if mask_date:
                normalized_mask_date = self.normalize_date_format(mask_date)
                print(f"Checking mask: {mask_filename} -> date: {normalized_mask_date}")

                if normalized_mask_date == date:
                    print(f"✅ Found matching mask: {mask_filename}")
                    return str(mask_file)

        print(f"❌ No matching mask found for date: {date}")
        return None

    def load_image(self, image_path):
        """
        Load image using GDAL if available, otherwise OpenCV.

        Args:
            image_path (str): Path to image file

        Returns:
            numpy.ndarray: Loaded image array
        """
        if GDAL_AVAILABLE:
            try:
                # Use GDAL for better TIFF support
                dataset = gdal.Open(image_path)
                if dataset is None:
                    raise Exception(f"Could not open {image_path} with GDAL")

                array = dataset.ReadAsArray()
                if array.ndim == 2:
                    # Single band image
                    return array
                else:
                    # Multi-band image - transpose to H,W,C format
                    return np.transpose(array, (1, 2, 0))

            except Exception as e:
                print(f"GDAL failed for {image_path}: {e}, falling back to OpenCV")

        # Fallback to OpenCV
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise Exception(f"Could not load image: {image_path}")

        return img

    def stack_spectral_bands(self, band_images):
        """
        Stack spectral bands into a single multispectral image.

        Args:
            band_images (dict): Dictionary mapping band names to image paths

        Returns:
            tuple: (stacked_array, metadata)
        """
        stacked_bands = []
        metadata = {
            'bands': [],
            'shapes': [],
            'dtypes': []
        }

        print("Stacking spectral bands...")

        # Process bands in specified order
        for band in self.spectral_bands:
            if band in band_images:
                img_path = band_images[band]
                print(f"Loading {band} band from {img_path}")

                img = self.load_image(img_path)

                # Handle different image formats
                if img.ndim == 3:
                    # Multi-channel image - take first channel
                    img = img[:, :, 0]

                # Normalize to 0-1 range if image is 16-bit
                if img.dtype == np.uint16:
                    img = img.astype(np.float32) / 65535.0
                elif img.dtype == np.uint8:
                    img = img.astype(np.float32) / 255.0
                else:
                    img = img.astype(np.float32)

                stacked_bands.append(img)
                metadata['bands'].append(band)
                metadata['shapes'].append(img.shape)
                metadata['dtypes'].append(str(img.dtype))

                print(f"✅ {band}: shape={img.shape}, dtype={img.dtype}, range=[{img.min():.3f}, {img.max():.3f}]")
            else:
                print(f"⚠️ Missing {band} band")

        if not stacked_bands:
            raise ValueError("No spectral bands found to stack")

        # Stack along the last dimension (H, W, C)
        stacked_array = np.stack(stacked_bands, axis=-1)
        metadata['final_shape'] = stacked_array.shape
        metadata['num_bands'] = len(stacked_bands)

        print(f"✅ Stacked multispectral image: {stacked_array.shape}")
        return stacked_array, metadata

    def resize_and_align(self, stacked_image, mask_image, target_size=(512, 512)):
        """
        Resize and align stacked image with mask.

        Args:
            stacked_image (np.ndarray): Multispectral stacked image
            mask_image (np.ndarray): Mask image
            target_size (tuple): Target size for resizing

        Returns:
            tuple: (aligned_stacked, aligned_mask)
        """
        print(f"Resizing and aligning images to {target_size}")

        h, w = target_size

        # Resize stacked multispectral image
        aligned_stacked = np.zeros((h, w, stacked_image.shape[2]), dtype=np.float32)
        for i in range(stacked_image.shape[2]):
            aligned_stacked[:, :, i] = cv2.resize(
                stacked_image[:, :, i],
                (w, h),
                interpolation=cv2.INTER_LINEAR
            )

        # Resize mask
        if mask_image.ndim == 3:
            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_BGR2GRAY)

        aligned_mask = cv2.resize(mask_image, (w, h), interpolation=cv2.INTER_NEAREST)

        # Convert mask to binary (0/1) format
        aligned_mask = (aligned_mask > 128).astype(np.uint8)

        print(f"✅ Aligned shapes - Stacked: {aligned_stacked.shape}, Mask: {aligned_mask.shape}")
        return aligned_stacked, aligned_mask

    def visualize_sample(self, stacked_image, mask, date, save_path=None):
        """
        Visualize a sample stacked image and its mask.

        Args:
            stacked_image (np.ndarray): Multispectral image
            mask (np.ndarray): Corresponding mask
            date (str): Date identifier
            save_path (str): Path to save visualization
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Create RGB composite (Red, Green, Blue bands)
        if stacked_image.shape[2] >= 3:
            # Assuming order: Blue, Green, Red, Red Edge, NIR
            rgb_composite = stacked_image[:, :, [2, 1, 0]]  # RGB order
            rgb_composite = np.clip(rgb_composite, 0, 1)
        else:
            rgb_composite = np.stack([stacked_image[:, :, 0]] * 3, axis=-1)

        # Plot RGB composite
        axes[0, 0].imshow(rgb_composite)
        axes[0, 0].set_title('RGB Composite')
        axes[0, 0].axis('off')

        # Plot individual bands
        band_titles = ['Blue', 'Green', 'Red', 'Red Edge', 'NIR']
        for i in range(min(4, stacked_image.shape[2])):
            row = i // 2
            col = (i % 2) + 1
            axes[row, col].imshow(stacked_image[:, :, i], cmap='gray')
            axes[row, col].set_title(f'{band_titles[i] if i < len(band_titles) else f"Band {i+1}"}')
            axes[row, col].axis('off')

        # Plot mask
        axes[1, 2].imshow(mask, cmap='Reds', alpha=0.7)
        axes[1, 2].set_title('Segmentation Mask')
        axes[1, 2].axis('off')

        plt.suptitle(f'Multispectral Data - {date}', fontsize=16)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")

        plt.show()

    def process_all_dates(self, target_size=(512, 512), visualize_first=True):
        """
        Process all dates: stack bands and align with masks.

        Args:
            target_size (tuple): Target size for all images
            visualize_first (bool): Whether to visualize the first sample

        Returns:
            dict: Processing results and metadata
        """
        print("🚀 Starting multispectral processing...")

        # Group images by date
        grouped_images = self.group_images_by_date()

        if not grouped_images:
            raise ValueError("No grouped images found!")

        print(f"Found {len(grouped_images)} dates to process")

        results = {
            'processed_samples': [],
            'metadata': {
                'total_dates': len(grouped_images),
                'target_size': target_size,
                'spectral_bands': self.spectral_bands,
                'band_wavelengths': self.band_wavelengths,
                'processing_date': datetime.now().isoformat()
            }
        }

        for i, (date, band_images) in enumerate(grouped_images.items()):
            print(f"\n📅 Processing date {i+1}/{len(grouped_images)}: {date}")

            try:
                # Find corresponding mask
                mask_path = self.find_corresponding_mask(date)
                if not mask_path:
                    print(f"⚠️ Skipping {date} - no corresponding mask found")
                    continue

                # Stack spectral bands
                stacked_image, band_metadata = self.stack_spectral_bands(band_images)

                # Load and process mask
                mask_image = cv2.imread(mask_path, cv2.IMREAD_COLOR)
                if mask_image is None:
                    print(f"❌ Could not load mask: {mask_path}")
                    continue

                # Resize and align
                aligned_stacked, aligned_mask = self.resize_and_align(
                    stacked_image, mask_image, target_size
                )

                # Save processed data
                stacked_filename = f"stacked_{date}.npy"
                mask_filename = f"mask_{date}.npy"

                stacked_path = self.stacked_dir / stacked_filename
                mask_path_output = self.masks_output_dir / mask_filename

                np.save(stacked_path, aligned_stacked)
                np.save(mask_path_output, aligned_mask)

                # Visualize first sample
                if i == 0 and visualize_first:
                    viz_path = self.output_dir / f"sample_visualization_{date}.png"
                    self.visualize_sample(aligned_stacked, aligned_mask, date, viz_path)

                # Store results
                sample_result = {
                    'date': date,
                    'stacked_path': str(stacked_path),
                    'mask_path': str(mask_path_output),
                    'stacked_shape': aligned_stacked.shape,
                    'mask_shape': aligned_mask.shape,
                    'band_metadata': band_metadata,
                    'num_weed_pixels': int(np.sum(aligned_mask)),
                    'num_crop_pixels': int(np.sum(1 - aligned_mask))
                }

                results['processed_samples'].append(sample_result)

                print(f"✅ Saved: {stacked_filename} and {mask_filename}")
                print(f"   Shapes: Stacked={aligned_stacked.shape}, Mask={aligned_mask.shape}")
                print(f"   Weed pixels: {sample_result['num_weed_pixels']}, Crop pixels: {sample_result['num_crop_pixels']}")

            except Exception as e:
                print(f"❌ Error processing {date}: {str(e)}")
                continue

        # Save metadata
        metadata_path = self.output_dir / "multispectral_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n🎉 Processing complete!")
        print(f"✅ Processed {len(results['processed_samples'])} samples")
        print(f"📁 Stacked images saved to: {self.stacked_dir}")
        print(f"📁 Aligned masks saved to: {self.masks_output_dir}")
        print(f"📄 Metadata saved to: {metadata_path}")

        return results

def main():
    """
    Main function to run multispectral processing.
    """
    print("🛰️ Multispectral Drone Image Processing")
    print("=" * 60)

    # Configuration
    DRONE_DIR = "dataset/Drone_Image_2022"
    MASK_DIR = "dataset/labelled_rgb"
    OUTPUT_DIR = "dataset"
    TARGET_SIZE = (512, 512)  # Adjust as needed

    try:
        # Initialize processor
        processor = MultispectralProcessor(DRONE_DIR, MASK_DIR, OUTPUT_DIR)

        # Process all dates
        results = processor.process_all_dates(
            target_size=TARGET_SIZE,
            visualize_first=True
        )

        # Print summary
        print("\n📊 Processing Summary:")
        print("-" * 40)
        for sample in results['processed_samples']:
            date = sample['date']
            weed_pct = (sample['num_weed_pixels'] / (sample['num_weed_pixels'] + sample['num_crop_pixels'])) * 100
            print(f"Date: {date} | Weed coverage: {weed_pct:.1f}% | Bands: {sample['band_metadata']['num_bands']}")

        print(f"\n🎯 Ready for training!")
        print(f"Use {len(results['processed_samples'])} multispectral samples for model training.")

    except Exception as e:
        print(f"❌ Processing failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()