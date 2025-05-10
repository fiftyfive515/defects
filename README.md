# Preprocessing, Detection, and Classification Suite for Defects

This repository provides three interactive notebooks demonstrating a complete workflow—from raw image preparation through mask generation to object-level classification.

## Notebooks

1. **imgPreprocessing.ipynb**  
   A standalone pipeline that converts images to grayscale, applies Gaussian blur, and removes high-frequency noise via FFT low-pass filtering.

2. **5-fold_crossValidation.ipynb**  
   A concise example showing how to load data, build a convolutional neural network (CNN), train with 5-fold cross-validation, and visualize performance metrics.

3. **imgPrediction.ipynb**  
   Leverages Meta’s Segment-Anything Model (SAM) to generate object masks, extract bounding boxes, crop and resize regions of interest, and classify each region using a pre-trained Keras model.

## Requirements

- Python 3.7 or higher  
- `tensorflow` / `keras`  
- `opencv-python`  
- `matplotlib`  
- `numpy`  
- `Pillow`  
- `segment_anything` (SAM model registry & utilities)  
- `scipy` (for FFT operations)

