# Multispectral Weed Detection System

A state-of-the-art machine learning system for precision agriculture that uses multispectral drone imagery to detect and segment weeds from crops using deep learning.

## 🌾 Project Overview

This project implements a U-Net based semantic segmentation model that processes 4-channel multispectral imagery (Blue, Green, Red, Red Edge, NIR) to perform pixel-level classification of crops vs weeds. The system is designed for deployment on agricultural drones and edge devices for real-time field monitoring.

### Key Features

- **Multispectral Processing**: Handles 4-band drone imagery with advanced spectral analysis
- **U-Net Segmentation**: Deep learning architecture optimized for agricultural imagery
- **End-to-End Pipeline**: Complete workflow from raw TIFF processing to trained model
- **Vegetation Indices**: NDVI, GNDVI, SAVI, EVI, and MCARI calculations
- **Production Ready**: Optimized for deployment on Raspberry Pi and agricultural hardware
- **Comprehensive Evaluation**: Detailed performance metrics and visualizations

## 📊 Performance Metrics

- **Test Accuracy**: 42.47%
- **Precision**: 28.58% (weed detection accuracy)
- **Recall**: 65.32% (weed detection coverage)
- **IoU**: 24.81%
- **Dice Coefficient**: 39.76%

## 🛠️ System Requirements

### Hardware Requirements
- **RAM**: Minimum 8GB (16GB recommended for training)
- **Storage**: 5GB free space
- **GPU**: Optional but recommended (NVIDIA GPU with CUDA support)
- **CPU**: Multi-core processor (Intel i5 or equivalent)

### Software Requirements
- **Python**: 3.8+ (3.10 recommended)
- **Operating System**: Windows 10+, macOS 10.15+, or Ubuntu 18.04+
- **CUDA**: Optional, for GPU acceleration

## 🚀 Installation & Setup

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd Weed_Detection
```

### Step 2: Create Virtual Environment

```bash
# Using conda (recommended)
conda create -n weed_detection python=3.10
conda activate weed_detection

# Or using venv
python -m venv weed_detection_env
source weed_detection_env/bin/activate  # On Windows: weed_detection_env\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# For GDAL support (optional, for better TIFF handling)
# On Ubuntu/Debian:
sudo apt-get install gdal-bin libgdal-dev

# On macOS:
brew install gdal

# On Windows:
# Download GDAL wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/#gdal
```

### Step 4: Verify Installation

```bash
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
python -c "import cv2; print('OpenCV version:', cv2.__version__)"
python -c "import numpy as np; print('NumPy version:', np.__version__)"
```

## 📁 Project Structure

```
Weed_Detection/
├── dataset/                          # Data directory
│   ├── Drone_Image_2022/            # Raw multispectral TIFF images
│   ├── labelled_rgb/                # Segmentation masks (PNG)
│   ├── stacked_images/              # Processed multispectral arrays
│   ├── aligned_masks/               # Aligned binary masks
│   └── multispectral_metadata.json  # Dataset metadata
├── models/                          # Trained models and outputs
│   ├── multispectral_weed_segmentation.h5  # Final trained model
│   ├── training_history_*.png       # Training visualizations
│   ├── training_log_*.csv          # Training metrics
│   └── evaluation_results/          # Evaluation outputs
├── src/                            # Source code
│   ├── stack_and_align.py          # Multispectral preprocessing
│   ├── train_multispectral_model.py # U-Net training pipeline
│   ├── evaluate_segmentation.py     # Model evaluation
│   ├── visualize_multispectral.py   # Data visualization
│   ├── preprocess.py               # Legacy RGB preprocessing
│   ├── train_model.py              # Legacy RGB training
│   ├── evaluate_model.py           # Legacy RGB evaluation
│   ├── predict.py                  # Prediction interface
│   └── optimize_for_pi.py          # Raspberry Pi optimization
├── requirements.txt                # Python dependencies
├── ProgressLog.md                 # Development documentation
└── README.md                      # This file
```

## 🔄 Usage Workflow

### 1. Data Preparation

Place your multispectral drone images in the appropriate directories:

```bash
# Raw multispectral TIFF files (5 bands per date)
dataset/Drone_Image_2022/
├── 12-8-22_blue.tif
├── 12-8-22_green.tif
├── 12-8-22_red.tif
├── 12-8-22_red_edge.tif
├── 12-8-22_nir.tif
└── ... (more dates)

# Corresponding segmentation masks
dataset/labelled_rgb/
├── 12-8-22_mask.png
├── 13-7-22_mask.png
└── ... (more dates)
```

### 2. Process Multispectral Data

Stack and align multispectral bands with masks:

```bash
python src/stack_and_align.py
```

**Output**:
- Stacked multispectral images (512×512×4)
- Aligned binary masks (512×512×1)
- Processing metadata and statistics

### 3. Train the Model

Train the U-Net segmentation model:

```bash
python src/train_multispectral_model.py
```

**Configuration Options**:
- `EPOCHS`: Number of training epochs (default: 30)
- `BATCH_SIZE`: Training batch size (default: 2)
- `LEARNING_RATE`: Learning rate (default: 1e-4)

### 4. Evaluate Performance

Assess model performance on test data:

```bash
python src/evaluate_segmentation.py
```

**Outputs**:
- Confusion matrix visualization
- Prediction overlays
- Detailed performance metrics
- JSON evaluation report

### 5. Visualize Results

Generate comprehensive visualizations:

```bash
python src/visualize_multispectral.py
```

**Features**:
- Spectral band comparisons
- Vegetation indices (NDVI, GNDVI, etc.)
- RGB composites
- Spectral profile analysis

### 6. Make Predictions

Use the trained model for inference:

```bash
python src/predict.py
```

## 🔧 Advanced Configuration

### Training Parameters

Edit `src/train_multispectral_model.py` to modify:

```python
# Configuration section
EPOCHS = 30                # Training epochs
BATCH_SIZE = 2            # Batch size (reduce if memory issues)
LEARNING_RATE = 1e-4      # Learning rate
```

### Model Architecture

The U-Net architecture can be customized in `UNetMultispectral` class:

```python
# Encoder levels with filter counts
s1, p1 = self.encoder_block(inputs, 64)
s2, p2 = self.encoder_block(p1, 128)
s3, p3 = self.encoder_block(p2, 256, dropout_rate=0.2)
s4, p4 = self.encoder_block(p3, 512, dropout_rate=0.2)
```

### Data Augmentation

Modify augmentation in `MultispectralDataLoader._augment_data()`:

```python
# Current augmentations:
# - Random horizontal/vertical flips
# - 90-degree rotations
# - 4x augmentation multiplier per sample
```

## 🎯 Performance Optimization

### For Better Accuracy

1. **Increase Dataset Size**: Add more multispectral samples (target: 50+ samples)
2. **Advanced Augmentation**: Implement more sophisticated data augmentation
3. **Transfer Learning**: Use pre-trained segmentation models
4. **Loss Function**: Implement focal loss for class imbalance
5. **Ensemble Methods**: Combine multiple models

### For Speed Optimization

1. **Model Quantization**: Convert to TensorFlow Lite
2. **Batch Processing**: Process multiple images simultaneously
3. **GPU Acceleration**: Ensure CUDA is properly configured
4. **Edge Deployment**: Use `optimize_for_pi.py` for Raspberry Pi

## 🔍 Troubleshooting

### Common Issues

**1. CUDA/GPU Issues**
```bash
# Check GPU availability
python -c "import tensorflow as tf; print('GPU Available:', tf.config.list_physical_devices('GPU'))"

# Force CPU usage if needed
export CUDA_VISIBLE_DEVICES=""
```

**2. Memory Issues**
- Reduce `BATCH_SIZE` in training script
- Close other applications
- Use smaller image sizes (modify `TARGET_SIZE`)

**3. GDAL Import Errors**
```bash
# Install GDAL system dependencies first
# Ubuntu: sudo apt-get install gdal-bin libgdal-dev
# macOS: brew install gdal
# Then: pip install GDAL
```

**4. Visualization Issues**
```bash
# For headless servers
export MPLBACKEND=Agg

# Install display backend
pip install PyQt5  # or tkinter
```

### Performance Issues

**Low Accuracy (IoU < 0.3)**:
- Increase training data
- Adjust learning rate
- Check data quality and labels
- Implement class balancing

**Overfitting (Train >> Validation)**:
- Increase dropout rates
- Add more regularization
- Reduce model complexity
- Increase data augmentation

## 📈 Model Interpretation

### Spectral Analysis

The model leverages spectral differences between crops and weeds:

- **Red Edge Band**: Most discriminative (0.295 difference)
- **Red Band**: Strong vegetation signal (0.216 difference)
- **NIR Band**: Biomass and structure information
- **Blue/Green**: Chlorophyll absorption characteristics

### Vegetation Indices

The system computes several vegetation health indicators:

- **NDVI**: (NIR-Red)/(NIR+Red) - Standard vegetation index
- **GNDVI**: (NIR-Green)/(NIR+Green) - Green vegetation
- **Red Edge NDVI**: (NIR-RedEdge)/(NIR+RedEdge) - Chlorophyll sensitive
- **SAVI**: Soil-adjusted vegetation index
- **EVI**: Enhanced vegetation index

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset provided by agricultural research partners
- Built with TensorFlow, OpenCV, and scikit-learn
- U-Net architecture based on Ronneberger et al. (2015)
- Multispectral analysis techniques from remote sensing literature

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the ProgressLog.md for detailed implementation notes
3. Create an issue in the repository
4. Contact the development team

---

**Built for Precision Agriculture 🌱 | Powered by Deep Learning 🧠**