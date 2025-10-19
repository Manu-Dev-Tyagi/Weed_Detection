"""
Multispectral data visualization script for drone-based weed detection.
This module provides comprehensive visualization tools for multispectral satellite/drone imagery.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime

class MultispectralVisualizer:
    """
    Class to handle comprehensive visualization of multispectral data.
    """

    def __init__(self, stacked_dir, masks_dir, metadata_path=None):
        """
        Initialize the visualizer.

        Args:
            stacked_dir (str): Directory containing stacked multispectral images
            masks_dir (str): Directory containing aligned masks
            metadata_path (str): Path to metadata JSON file
        """
        self.stacked_dir = Path(stacked_dir)
        self.masks_dir = Path(masks_dir)

        # Load metadata if available
        self.metadata = None
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)

        # Spectral band information
        self.band_info = {
            0: {'name': 'Blue', 'wavelength': '450-495 nm', 'color': 'blue'},
            1: {'name': 'Green', 'wavelength': '495-570 nm', 'color': 'green'},
            2: {'name': 'Red', 'wavelength': '620-750 nm', 'color': 'red'},
            3: {'name': 'Red Edge', 'wavelength': '705-745 nm', 'color': 'darkred'},
            4: {'name': 'NIR', 'wavelength': '750-900 nm', 'color': 'darkmagenta'}
        }

        # Load available data
        self.available_dates = self._get_available_dates()

    def _get_available_dates(self):
        """Get list of available dates from stacked images."""
        stacked_files = list(self.stacked_dir.glob("stacked_*.npy"))
        dates = []

        for file in stacked_files:
            date = file.stem.replace("stacked_", "")
            dates.append(date)

        return sorted(dates)

    def load_sample_data(self, date):
        """
        Load a specific sample by date.

        Args:
            date (str): Date identifier

        Returns:
            tuple: (stacked_image, mask, success)
        """
        stacked_path = self.stacked_dir / f"stacked_{date}.npy"
        mask_path = self.masks_dir / f"mask_{date}.npy"

        if not stacked_path.exists() or not mask_path.exists():
            return None, None, False

        try:
            stacked_img = np.load(stacked_path)
            mask = np.load(mask_path)
            return stacked_img, mask, True
        except Exception as e:
            print(f"Error loading data for {date}: {e}")
            return None, None, False

    def plot_spectral_bands(self, date, save_path=None):
        """
        Plot all spectral bands for a specific date.

        Args:
            date (str): Date identifier
            save_path (str): Path to save the plot
        """
        stacked_img, mask, success = self.load_sample_data(date)

        if not success:
            print(f"Could not load data for date: {date}")
            return

        num_bands = stacked_img.shape[2]
        cols = 3
        rows = (num_bands + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)

        for i in range(num_bands):
            row = i // cols
            col = i % cols

            band_data = stacked_img[:, :, i]
            band_info = self.band_info.get(i, {'name': f'Band {i+1}', 'wavelength': 'Unknown'})

            im = axes[row, col].imshow(band_data, cmap='gray')
            axes[row, col].set_title(f"{band_info['name']} ({band_info['wavelength']})")
            axes[row, col].axis('off')

            # Add colorbar
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

        # Hide unused subplots
        for i in range(num_bands, rows * cols):
            row = i // cols
            col = i % cols
            axes[row, col].axis('off')

        plt.suptitle(f'Spectral Bands - {date}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Spectral bands plot saved to: {save_path}")

        plt.show()

    def plot_rgb_composites(self, date, save_path=None):
        """
        Plot different RGB composites (True Color, False Color, etc.).

        Args:
            date (str): Date identifier
            save_path (str): Path to save the plot
        """
        stacked_img, mask, success = self.load_sample_data(date)

        if not success:
            print(f"Could not load data for date: {date}")
            return

        if stacked_img.shape[2] < 5:
            print("Need at least 5 bands for comprehensive RGB composites")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # True Color RGB (Red, Green, Blue)
        true_color = np.stack([
            stacked_img[:, :, 2],  # Red
            stacked_img[:, :, 1],  # Green
            stacked_img[:, :, 0]   # Blue
        ], axis=-1)
        true_color = np.clip(true_color, 0, 1)

        axes[0, 0].imshow(true_color)
        axes[0, 0].set_title('True Color (RGB)')
        axes[0, 0].axis('off')

        # False Color (NIR, Red, Green)
        false_color = np.stack([
            stacked_img[:, :, 4],  # NIR
            stacked_img[:, :, 2],  # Red
            stacked_img[:, :, 1]   # Green
        ], axis=-1)
        false_color = np.clip(false_color, 0, 1)

        axes[0, 1].imshow(false_color)
        axes[0, 1].set_title('False Color (NIR-R-G)')
        axes[0, 1].axis('off')

        # Color Infrared (NIR, Red Edge, Red)
        color_ir = np.stack([
            stacked_img[:, :, 4],  # NIR
            stacked_img[:, :, 3],  # Red Edge
            stacked_img[:, :, 2]   # Red
        ], axis=-1)
        color_ir = np.clip(color_ir, 0, 1)

        axes[0, 2].imshow(color_ir)
        axes[0, 2].set_title('Color Infrared (NIR-RE-R)')
        axes[0, 2].axis('off')

        # NDVI (Normalized Difference Vegetation Index)
        nir = stacked_img[:, :, 4]
        red = stacked_img[:, :, 2]
        ndvi = (nir - red) / (nir + red + 1e-8)

        im1 = axes[1, 0].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
        axes[1, 0].set_title('NDVI')
        axes[1, 0].axis('off')
        plt.colorbar(im1, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # Red Edge NDVI
        red_edge = stacked_img[:, :, 3]
        red_edge_ndvi = (nir - red_edge) / (nir + red_edge + 1e-8)

        im2 = axes[1, 1].imshow(red_edge_ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
        axes[1, 1].set_title('Red Edge NDVI')
        axes[1, 1].axis('off')
        plt.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.04)

        # Segmentation Mask Overlay
        axes[1, 2].imshow(true_color)
        axes[1, 2].imshow(mask, cmap='Reds', alpha=0.5)
        axes[1, 2].set_title('Mask Overlay')
        axes[1, 2].axis('off')

        plt.suptitle(f'RGB Composites and Indices - {date}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"RGB composites plot saved to: {save_path}")

        plt.show()

    def plot_vegetation_indices(self, date, save_path=None):
        """
        Calculate and plot various vegetation indices.

        Args:
            date (str): Date identifier
            save_path (str): Path to save the plot
        """
        stacked_img, mask, success = self.load_sample_data(date)

        if not success:
            print(f"Could not load data for date: {date}")
            return

        if stacked_img.shape[2] < 5:
            print("Need at least 5 bands for vegetation indices")
            return

        # Extract bands
        blue = stacked_img[:, :, 0]
        green = stacked_img[:, :, 1]
        red = stacked_img[:, :, 2]
        red_edge = stacked_img[:, :, 3]
        nir = stacked_img[:, :, 4]

        # Calculate indices
        # NDVI (Normalized Difference Vegetation Index)
        ndvi = (nir - red) / (nir + red + 1e-8)

        # GNDVI (Green Normalized Difference Vegetation Index)
        gndvi = (nir - green) / (nir + green + 1e-8)

        # Red Edge NDVI
        red_edge_ndvi = (nir - red_edge) / (nir + red_edge + 1e-8)

        # SAVI (Soil Adjusted Vegetation Index) - L factor = 0.5
        savi = ((nir - red) / (nir + red + 0.5)) * 1.5

        # EVI (Enhanced Vegetation Index)
        evi = 2.5 * ((nir - red) / (nir + 6 * red - 7.5 * blue + 1))

        # MCARI (Modified Chlorophyll Absorption Ratio Index)
        mcari = ((red_edge - red) - 0.2 * (red_edge - green)) * (red_edge / red)

        indices = [
            (ndvi, 'NDVI', 'RdYlGn', (-1, 1)),
            (gndvi, 'GNDVI', 'RdYlGn', (-1, 1)),
            (red_edge_ndvi, 'Red Edge NDVI', 'RdYlGn', (-1, 1)),
            (savi, 'SAVI', 'RdYlGn', (-1, 1)),
            (evi, 'EVI', 'RdYlGn', (-1, 3)),
            (mcari, 'MCARI', 'viridis', None)
        ]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        for i, (index_data, title, cmap, vrange) in enumerate(indices):
            if vrange:
                im = axes[i].imshow(index_data, cmap=cmap, vmin=vrange[0], vmax=vrange[1])
            else:
                im = axes[i].imshow(index_data, cmap=cmap)

            axes[i].set_title(title)
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

        plt.suptitle(f'Vegetation Indices - {date}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Vegetation indices plot saved to: {save_path}")

        plt.show()

    def plot_spectral_profiles(self, date, num_samples=100, save_path=None):
        """
        Plot spectral profiles for crop and weed pixels.

        Args:
            date (str): Date identifier
            num_samples (int): Number of random samples per class
            save_path (str): Path to save the plot
        """
        stacked_img, mask, success = self.load_sample_data(date)

        if not success:
            print(f"Could not load data for date: {date}")
            return

        # Get crop and weed pixel locations
        crop_pixels = np.where(mask == 0)
        weed_pixels = np.where(mask == 1)

        if len(crop_pixels[0]) == 0 or len(weed_pixels[0]) == 0:
            print("Need both crop and weed pixels for spectral profiles")
            return

        # Sample random pixels
        crop_indices = np.random.choice(len(crop_pixels[0]), min(num_samples, len(crop_pixels[0])), replace=False)
        weed_indices = np.random.choice(len(weed_pixels[0]), min(num_samples, len(weed_pixels[0])), replace=False)

        # Extract spectral profiles
        num_bands = stacked_img.shape[2]
        band_names = [self.band_info.get(i, {'name': f'Band {i+1}'})['name'] for i in range(num_bands)]
        band_positions = np.arange(num_bands)

        crop_profiles = []
        weed_profiles = []

        for idx in crop_indices:
            y, x = crop_pixels[0][idx], crop_pixels[1][idx]
            profile = stacked_img[y, x, :]
            crop_profiles.append(profile)

        for idx in weed_indices:
            y, x = weed_pixels[0][idx], weed_pixels[1][idx]
            profile = stacked_img[y, x, :]
            weed_profiles.append(profile)

        crop_profiles = np.array(crop_profiles)
        weed_profiles = np.array(weed_profiles)

        # Plot spectral profiles
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Individual profiles
        for profile in crop_profiles[:10]:  # Show first 10
            ax1.plot(band_positions, profile, color='green', alpha=0.3, linewidth=1)
        for profile in weed_profiles[:10]:  # Show first 10
            ax1.plot(band_positions, profile, color='red', alpha=0.3, linewidth=1)

        ax1.set_xlabel('Spectral Band')
        ax1.set_ylabel('Reflectance')
        ax1.set_title('Individual Spectral Profiles')
        ax1.set_xticks(band_positions)
        ax1.set_xticklabels(band_names, rotation=45)
        ax1.legend(['Crop (sample)', 'Weed (sample)'])
        ax1.grid(True, alpha=0.3)

        # Mean profiles with standard deviation
        crop_mean = np.mean(crop_profiles, axis=0)
        crop_std = np.std(crop_profiles, axis=0)
        weed_mean = np.mean(weed_profiles, axis=0)
        weed_std = np.std(weed_profiles, axis=0)

        ax2.plot(band_positions, crop_mean, color='green', linewidth=3, label='Crop (mean)')
        ax2.fill_between(band_positions, crop_mean - crop_std, crop_mean + crop_std,
                        color='green', alpha=0.2)

        ax2.plot(band_positions, weed_mean, color='red', linewidth=3, label='Weed (mean)')
        ax2.fill_between(band_positions, weed_mean - weed_std, weed_mean + weed_std,
                        color='red', alpha=0.2)

        ax2.set_xlabel('Spectral Band')
        ax2.set_ylabel('Reflectance')
        ax2.set_title('Mean Spectral Profiles ± Std Dev')
        ax2.set_xticks(band_positions)
        ax2.set_xticklabels(band_names, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.suptitle(f'Spectral Profiles - {date}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Spectral profiles plot saved to: {save_path}")

        plt.show()

        # Print statistical differences
        print(f"\n📊 Spectral Band Statistics for {date}:")
        print("-" * 50)
        for i, band_name in enumerate(band_names):
            crop_mean_val = crop_mean[i]
            weed_mean_val = weed_mean[i]
            difference = abs(crop_mean_val - weed_mean_val)
            print(f"{band_name:12}: Crop={crop_mean_val:.3f}, Weed={weed_mean_val:.3f}, Diff={difference:.3f}")

    def create_comprehensive_report(self, save_dir="visualizations"):
        """
        Create comprehensive multispectral visualization report.

        Args:
            save_dir (str): Directory to save visualizations
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)

        print("🎨 Creating Comprehensive Multispectral Visualization Report")
        print("=" * 70)

        if not self.available_dates:
            print("❌ No processed data found!")
            return

        # Visualize first available date
        sample_date = self.available_dates[0]
        print(f"Using sample date: {sample_date}")

        # Generate all visualizations
        print("\n1. Plotting spectral bands...")
        self.plot_spectral_bands(sample_date, save_dir / f"spectral_bands_{sample_date}.png")

        print("\n2. Plotting RGB composites...")
        self.plot_rgb_composites(sample_date, save_dir / f"rgb_composites_{sample_date}.png")

        print("\n3. Plotting vegetation indices...")
        self.plot_vegetation_indices(sample_date, save_dir / f"vegetation_indices_{sample_date}.png")

        print("\n4. Plotting spectral profiles...")
        self.plot_spectral_profiles(sample_date, save_path=save_dir / f"spectral_profiles_{sample_date}.png")

        # Create summary information
        summary = {
            'report_date': datetime.now().isoformat(),
            'sample_date': sample_date,
            'available_dates': self.available_dates,
            'total_samples': len(self.available_dates),
            'spectral_bands': list(self.band_info.values()),
            'visualizations_created': [
                f"spectral_bands_{sample_date}.png",
                f"rgb_composites_{sample_date}.png",
                f"vegetation_indices_{sample_date}.png",
                f"spectral_profiles_{sample_date}.png"
            ]
        }

        # Save summary
        summary_path = save_dir / "visualization_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n📄 Visualization summary saved to: {summary_path}")
        print(f"📁 All visualizations saved in: {save_dir}")
        print("\n✅ Comprehensive visualization report completed!")

def main():
    """
    Main visualization function.
    """
    print("🛰️ Multispectral Data Visualization Tool")
    print("=" * 60)

    # Configuration
    STACKED_DIR = "dataset/stacked_images"
    MASKS_DIR = "dataset/aligned_masks"
    METADATA_PATH = "dataset/multispectral_metadata.json"
    SAVE_DIR = "visualizations"

    # Check if processed data exists
    if not Path(STACKED_DIR).exists():
        print(f"❌ Stacked images directory not found: {STACKED_DIR}")
        print("Please run stack_and_align.py first to process the data")
        return

    try:
        # Initialize visualizer
        visualizer = MultispectralVisualizer(STACKED_DIR, MASKS_DIR, METADATA_PATH)

        if not visualizer.available_dates:
            print("❌ No processed multispectral data found!")
            return

        print(f"Found {len(visualizer.available_dates)} processed samples")
        print(f"Available dates: {', '.join(visualizer.available_dates)}")

        # Create comprehensive report
        visualizer.create_comprehensive_report(SAVE_DIR)

    except Exception as e:
        print(f"❌ Visualization failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()