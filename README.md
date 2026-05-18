# Tool Image Classification

A multi-class image classification project comparing custom CNNs against transfer learning (InceptionV3) on a dataset of tool images.

## Overview

Given an image of a tool, the model predicts which of 8 categories it belongs to. Three model architectures are explored progressively, with the main takeaway that **transfer learning dramatically outperforms custom CNNs trained from scratch** on limited data.

## Dataset

~7,000 images across 8 classes: Gasoline Can; Hammer; Pebbles; Pliers; Rope; Screwdriver; Toolbox; Wrench.

Images are resized to **224 × 224 pixels** and split 90% training / 10% validation.

The dataset is not included in this repository. Download it from Google Drive and place it in a folder named `dataset1/` at the project root:

**[Download dataset1 from Google Drive](https://drive.google.com/drive/folders/1EnMz00VZX2zftP8c2qk1XLQRYqWAbExe?usp=sharing)**

## Models

### Model 0 — Simple CNN
A baseline two-block convolutional network:
```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) + Dropout(0.5) → Dense(8, softmax)
```
Trained first without augmentation (heavy overfitting), then with augmentation.

### Model 1 — Deeper CNN
Adds extra convolutional and dense layers (~23M parameters):
```
Conv2D(32)×2 → MaxPool → Conv2D(64)×2 → MaxPool → Flatten → Dense(128) + Dense(32) + Dropout → Dense(8, softmax)
```
Marginal improvement over Model 0 despite added complexity.

### Model 2 — Transfer Learning with InceptionV3 *(best)*
Pre-trained InceptionV3 (ImageNet weights, frozen) with a custom head:
```
InceptionV3 (frozen) → GlobalAveragePooling2D → Dense(1024, relu) → Dense(8, softmax)
```
Only the custom top layers are trained. Delivers the largest accuracy jump of all experiments.

## Techniques

- **Data augmentation** — rotation (±20°), width/height shift, shear, zoom, horizontal flip
- **Transfer learning** — frozen InceptionV3 base retains ImageNet features
- **Regularization** — Dropout (0.5), early stopping (patience 4–7 epochs on val accuracy)
- **Learning curve analysis** — trained on 1%, 5%, 10%, 20%, 40%, 60%, 80%, 100% of the data to study the effect of dataset size

## Key Findings

1. Data augmentation significantly reduces overfitting for the custom CNN.
2. Increasing model complexity (Model 1 vs. Model 0) yields only marginal gains.
3. Learning curves show no plateau up to 100% of training data — more data would likely continue to help.
4. Transfer learning (InceptionV3) produces the best results by a wide margin, validating the use of pre-trained features when the training set is limited.

## Project Structure

```
.
├── classificazione_immagini_eng.ipynb   # Main notebook
├── dataset1/                            # Image dataset (8 class folders)
├── model_0_trainHistoryDict             # Training history — Model 0
├── m_vals01_tranf_earlyStop3_moreComplx_trainHistoryDict
├── m_vals01_tranf_earlyStop7_InceptionV3_trainHistoryDict
├── m_vals03_tranf_earlyStop_trainHistoryDict
└── hist_chages                          # Experiment changelog
```

## Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy, Matplotlib, scikit-learn, TensorBoard, tensorflow/docs

Install dependencies:

```bash
python3 -m pip install matplotlib numpy scikit-learn tensorflow tensorboard git+https://github.com/tensorflow/docs
```

## Usage

Open and run the notebook:

```bash
jupyter notebook classificazione_immagini_eng.ipynb
```

The notebook is self-contained and walks through each experiment in order.
