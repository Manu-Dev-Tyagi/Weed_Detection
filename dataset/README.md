# Dataset Directory

This directory contains the multispectral drone imagery and processing outputs for the weed detection system.

## Directory Structure

```
dataset/
├── Drone_Image_2022/     # Raw multispectral TIFF images (5 bands per date)
├── labelled_rgb/         # Ground truth segmentation masks (PNG format)
├── stacked_images/       # Processed 4-channel multispectral arrays (.npy)
├── aligned_masks/        # Aligned binary segmentation masks (.npy)
└── multispectral_metadata.json  # Processing metadata
```

## Data Requirements

### Raw Multispectral Images (Drone_Image_2022/)
Place your raw drone TIFF files in this directory with naming convention:
- `drone_image_[date]_transparent_mosaic_blue.tif`
- `drone_image_[date]_transparent_mosaic_green.tif`
- `drone_image_[date]_transparent_mosaic_red.tif`
- `drone_image_[date]_transparent_mosaic_red edge.tif`
- `drone_image_[date]_transparent_mosaic_nir.tif`

### Ground Truth Masks (labelled_rgb/)
Place corresponding segmentation masks:
- `drone_image_[date]_transparent_mosaic.png`

## Processing Pipeline

1. **Raw Data**: Place multispectral TIFFs and masks in respective directories
2. **Processing**: Run `python src/stack_and_align.py` to generate stacked arrays
3. **Training**: Use processed data with `python src/train_multispectral_model.py`
4. **Prediction**: Use trained model with `python src/predict_multispectral.py`

## File Sizes

- Raw TIFF files: ~50-100MB each
- Processed arrays: ~4MB each
- Total dataset: ~1-2GB

## Note

Large data files (.tif, .npy, .h5) are excluded from Git tracking.
Sample data should be obtained separately for training and testing.