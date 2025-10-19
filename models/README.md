# Models Directory

This directory contains trained models and training outputs for the multispectral weed detection system.

## Contents

### Trained Models
- `multispectral_weed_segmentation.h5` - Final U-Net segmentation model
- `best_*_model_*.h5` - Best models from training checkpoints

### Training Outputs
- `training_history_*.png` - Training performance visualizations
- `training_log_*.csv` - Detailed training metrics
- `segmentation_confusion_matrix.png` - Evaluation confusion matrix
- `segmentation_predictions.png` - Sample prediction visualizations

## Model Specifications

### U-Net Architecture
- **Input**: 512×512×4 (multispectral: Blue, Green, Red, Red Edge)
- **Output**: 512×512×1 (binary segmentation mask)
- **Parameters**: ~31 million
- **Size**: ~745 MB
- **Performance**: IoU 0.248, Dice 0.397, Recall 0.653

### Training Configuration
- **Epochs**: 11 (early stopping)
- **Batch Size**: 2
- **Learning Rate**: 1e-4
- **Optimizer**: Adam
- **Loss**: Binary Crossentropy
- **Metrics**: IoU, Dice coefficient, Precision, Recall

## Usage

### Loading Model
```python
from tensorflow.keras.models import load_model
model = load_model('models/multispectral_weed_segmentation.h5')
```

### Prediction
```python
from src.predict_multispectral import MultispectralWeedPredictor
predictor = MultispectralWeedPredictor('models/multispectral_weed_segmentation.h5')
result = predictor.predict_stacked_image('path/to/stacked_image.npy')
```

## Note

Model files (.h5) are large (>700MB) and excluded from Git tracking.
Download trained models separately or train your own using the provided scripts.