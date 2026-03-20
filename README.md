# Radar Signal Classification Enhanced V2: Complete Feature Vector with Daubechies 3

A deep learning-based system for classifying radar signals using a combination of time-frequency analysis techniques.

## Project Overview

This project implements a robust radar signal classification system that combines three key signal processing techniques:
- Spectrogram analysis
- Daubechies 3 Wavelet decomposition
- FFT-based statistical features

The system achieves high accuracy in classifying various types of radar signals, with special attention to AM signal detection.

## Key Features

- **Signal Processing Pipeline**:
  - Spectrogram analysis with 64-sample windows and 32-sample overlap
  - Daubechies 3 wavelet decomposition (level 3)
  - FFT-based statistical features (mean, std, max, median, peak count, sum)

- **Model Architecture**:
  - Dense neural network with batch normalization
  - Dropout regularization (0.5)
  - Early stopping and learning rate reduction
  - Class weight balancing for imbalanced data

- **Performance**:
  - Overall accuracy: 98.60%
  - AM signal accuracy: 97.41%
  - Cross-validation support
  - Comprehensive metrics and visualizations

## Project Structure

```
├── src/
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── model.py           # Neural network model definition
│   ├── train.py           # Training pipeline
│   └── utils.py           # Visualization and utility functions
├── results/
│   ├── logs/              # Training logs and metrics
│   ├── models/            # Saved model checkpoints
│   └── plots/             # Generated visualizations
├── main.py                # Main execution script
└── requirements.txt       # Project dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/radar_classification_enhanced_V2_Daubechies_3.git
cd radar_classification_enhanced_V2_Daubechies_3
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python main.py --train_dataset path/to/train.h5 \
               --test_dataset path/to/test.h5 \
               --epochs 50 \
               --batch_size 32 \
               --cross_validation
```

### Key Parameters

- `--train_dataset`: Path to training HDF5 dataset
- `--test_dataset`: Path to test HDF5 dataset (optional)
- `--data_percentage`: Percentage of data to use (0.0 to 1.0)
- `--samples_per_class`: Number of samples per class
- `--combine_am`: Combine AM-related signals into one class
- `--epochs`: Number of training epochs
- `--batch_size`: Training batch size
- `--cross_validation`: Enable cross-validation
- `--cv_splits`: Number of cross-validation splits

## Results

The model achieves the following performance metrics:

### Overall Performance
- Accuracy: 98.60%
- Macro F1-score: 98.76%

### AM Signal Classification
- Accuracy: 97.41%
- F1-score: 98.69%
- Support: 11,555 samples

### Class Distribution
- AM_combined: 11,555 samples
- BPSK_SATCOM: 3,851 samples
- FMCW_Radar Altimeter: 3,851 samples
- PULSED_Air-Ground-MTI: 3,852 samples
- PULSED_Airborne-detection: 3,852 samples
- PULSED_Airborne-range: 3,852 samples
- PULSED_Ground mapping: 3,851 samples

## Data Split
- Training: 70%
- Validation: 15%
- Test: 15%

## Dependencies

- Python 3.8+
- TensorFlow 2.x
- NumPy
- SciPy
- PyWavelets
- scikit-learn
- matplotlib
- seaborn
- h5py

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License.

## Acknowledgments

- Special thanks to the signal processing community for their valuable insights
- Based on research in radar signal classification and deep learning
