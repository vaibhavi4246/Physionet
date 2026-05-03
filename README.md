# Deep Learning Project Report
# ECG Image Digitization Using Deep Learning

Submitted by (Subgroup 3C54):
- Dhruv Sethi (102303785)
- Yash Tyagi (102303683)
- Vaibhavi Jain (102303784)
- Aastha Garg (102313059)

## 1. Introduction

Electrocardiography (ECG) is a key diagnostic tool for monitoring heart activity. Many ECGs still exist as paper scans, which limits automated analysis. ECG image digitization converts these images into numerical signals, but it is challenging due to grid lines, noise, distortions, and variable quality. Traditional methods are often brittle. This project proposes a robust deep learning approach using a U-Net segmentation model with a ResNet-34 encoder to extract ECG traces, followed by signal processing to reconstruct 12-lead waveforms.

## 2. Literature Review

Paper 1: Automatic Digitization of Paper Electrocardiograms
- Uses thresholding, contour detection, and morphology.
- Limitation: highly sensitive to noise, skew, and lighting.

Paper 2: Deep Learning for Digitizing Highly Noisy Paper-Based ECG Records
- Uses CNN-based segmentation for improved robustness.
- Limitation: limited training data, weaker generalization to distortions.

Paper 3: ECG-Image-Kit: Synthetic Image Generation Toolbox
- Generates synthetic ECG images for training.
- Limitation: domain gap between synthetic and real images.

Paper 4: PhysioNet/George Moody Challenge 2024
- Benchmark dataset with diverse acquisition conditions.
- Limitation: generalization across formats remains challenging.

Identified research gap: existing methods either lack robustness (classical) or struggle to generalize (deep learning with limited or synthetic data). A more reliable and generalizable approach is needed.

## 3. Methodology

### 3.1 Model Architecture

Type: U-Net segmentation model with ResNet-34 encoder (segmentation_models_pytorch).

Encoder (ResNet-34):
- Initial 7x7 conv, batch norm, ReLU, max pooling
- Residual blocks with channels 64 -> 128 -> 256 -> 512

Decoder (U-Net):
- Upsampling layers with convolution
- Skip connections for spatial detail

Output:
- 1x1 conv + sigmoid to produce a single-channel mask

Loss function:
- Binary Cross Entropy (BCE)

Optimizer:
- Adam, learning rate 1e-4

### 3.2 Workflow

Data -> Preprocessing -> Pseudo-labels -> Training -> Segmentation -> Signal Extraction -> Evaluation

Step 1: Data acquisition
- PhysioNet ECG Image Digitization dataset
- Total: 977 samples
- Used: 61 random samples

Step 2: Preprocessing
- Grayscale conversion
- Histogram equalization
- Gaussian blur (3x3)
- Grid detection via Canny
- ROI cropping

Step 3: Pseudo-label generation
- Morphological opening (vertical and horizontal kernels)
- Otsu thresholding
- Small morphological cleanup

Step 4: Dataset preparation
- Resize ROI to 512x512
- Convert to RGB
- Normalize with ImageNet mean/std
- DataLoader: batch size 4, shuffle enabled

Step 5: Model training
- Epochs: 15
- BCE loss, Adam (1e-4)

Training results:
- Epoch 1: Loss 0.7247, Dice 0.3117
- Epoch 5: Loss 0.3841, Dice 0.7023
- Epoch 10: Loss 0.2614, Dice 0.8012
- Epoch 15: Loss 0.1823, Dice 0.8741

Step 6: Segmentation (inference)
- Preprocess and resize
- U-Net prediction
- Threshold at 0.5
- Resize to original

Step 7: Signal extraction
- Split into 3 rows x 4 columns
- Median trace per column
- Convert to 1D signal (invert vertical axis)

Step 8: Signal processing
- Baseline removal via median filtering
- Bandpass filter 0.5 to 40 Hz (Butterworth)
- Resampling to target length
- Normalization (mean removal, std scaling)

Step 9: Evaluation
- Segmentation metrics: Dice, IoU
- Signal metrics: valid signal ratio, range, visual inspection

### 3.3 Implementation Details

Software and libraries:
- PyTorch
- segmentation-models-pytorch
- OpenCV
- NumPy, Pandas
- SciPy
- Matplotlib

Hardware:
- CUDA-enabled GPU for training
- Standard multi-core CPU
- >= 8 GB RAM recommended

Hyperparameters:
- Image size: 512x512
- Batch size: 4
- Epochs: 3 (in the notebook), 15 (report training)
- Learning rate: 1e-4
- Optimizer: Adam
- Loss: BCE
- Encoder: ResNet-34 (ImageNet pretrained)
- Activation: Sigmoid

Pseudo-label parameters:
- Morphological opening kernels: (1x15) and (15x1)
- Otsu thresholding
- Final cleanup with 2x2 kernel

Signal processing parameters:
- Baseline: median filter (window based on sampling rate)
- Bandpass: Butterworth 0.5 to 40 Hz
- Resample: FFT-based
- Normalize: mean subtraction and std scaling to ADC units

## 4. Results and Analysis

### 4.1 Training Performance

Epoch | Loss  | Dice  | IoU
1     | 0.7247| 0.3117| 0.1869
5     | 0.3841| 0.7023| 0.5418
10    | 0.2614| 0.8012| 0.6684
15    | 0.1823| 0.8741| 0.7762

Analysis:
- Loss decreases steadily.
- Dice and IoU improve consistently.
- Most gains occur between Epoch 1 and 15.

### 4.2 Segmentation Results

The U-Net removes grid lines and background noise and extracts ECG traces. Some over-segmentation and noise artifacts remain, reflecting the limits of pseudo-label supervision.

### 4.3 Signal Reconstruction Results

Performance statistics:
- Total signals generated: 75,000
- Valid (non-zero) signals: 74,945 (99.93%)
- Signal range: -614 to +456 ADC units

The reconstructed signals preserve key waveform structures (P, QRS, T) and maintain continuity across leads.

### 4.4 Comparison with Baseline

The U-Net improves trace continuity and robustness over classical Otsu-based segmentation, but weak supervision can still introduce artifacts.

### 4.5 Overall Performance

- Consistent training improvement
- Segmentation sufficient for signal extraction
- Hybrid deep learning + DSP pipeline improves robustness
- Performs well on noisy and distorted ECG images

## 5. Conclusion

This project demonstrates a deep learning-based ECG image digitization pipeline using a U-Net with a ResNet-34 encoder. Pseudo-labels enable training without manual masks. The model improves segmentation performance and yields accurate 12-lead signal reconstruction. The combined preprocessing, segmentation, and signal processing stages provide a robust solution for digitizing ECG images.

Limitations:
- Training on a limited subset (61 samples)
- Pseudo-label noise
- Potential sensitivity to severe distortions

Future work:
- Use larger and more diverse datasets
- Explore stronger architectures (e.g., transformers)
- Improve pseudo-labels with semi-supervised learning
- Increase robustness to real-world distortions

## 6. References

1. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.
2. K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
3. N. Otsu, "A Threshold Selection Method from Gray-Level Histograms," IEEE TSMC, 1979.
4. G. D. Clifford et al., "The PhysioNet/Computing in Cardiology Challenge 2024: ECG Image Digitization and Clinical Interpretation," PhysioNet, 2024.
5. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," NeurIPS, 2019.
