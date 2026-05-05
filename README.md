# 🫁 Pneumonia Detection using Deep Learning

A deep learning project that detects pneumonia from chest X-ray images using convolutional neural networks (CNNs) with transfer learning in PyTorch.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Results](#results)
- [Technologies Used](#technologies-used)

---

## Overview

This project builds a binary image classification model to distinguish between **NORMAL** and **PNEUMONIA** chest X-ray images. The model leverages **transfer learning** with a pretrained ResNet backbone, fine-tuned on the chest X-ray dataset.

Key highlights:
- Binary classification: `NORMAL` vs `PNEUMONIA`
- Transfer learning with ResNet (pretrained on ImageNet)
- Mixed Precision Training (AMP) for faster GPU computation
- Data augmentation to improve generalization
- Evaluated using accuracy, classification report, confusion matrix, and ROC-AUC

---

## Dataset

**Source:** [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Split | Samples |
|-------|---------|
| Train | 5,216   |
| Val   | 16      |
| Test  | 624     |

**Classes:**
- `0` → NORMAL
- `1` → PNEUMONIA

The dataset is downloaded using `kagglehub`:
```python
import kagglehub
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
```

---

## Project Structure

```
Pneumonia Detection/
├── PneumoniaDetection.ipynb   # Main Jupyter Notebook
└── README.md                  # Project documentation
```

---

## Model Architecture

- **Backbone:** ResNet18 / ResNet50 (pretrained on ImageNet)
- **Final Layer:** Replaced with a custom fully connected layer for binary classification
- **Loss Function:** Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`)
- **Optimizer:** Adam
- **Scheduler:** `ReduceLROnPlateau` (monitors validation loss)
- **Mixed Precision:** Enabled via `torch.cuda.amp.autocast` + `GradScaler`

### Image Preprocessing

| Stage      | Transforms |
|------------|-----------|
| Training   | Resize (224×224), Random Horizontal Flip, Random Rotation (±10°), Color Jitter, ToTensor, Normalize |
| Validation/Test | Resize (224×224), ToTensor, Normalize |

Normalization uses ImageNet mean/std:
- Mean: `[0.485, 0.456, 0.406]`
- Std: `[0.229, 0.224, 0.225]`

---

## Setup & Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended — tested on **NVIDIA Tesla T4**)
- Google Colab or local environment

### Install Dependencies

```bash
pip install torch torchvision kagglehub scikit-learn matplotlib seaborn pillow opencv-python
```

### Kaggle API Setup

1. Download your `kaggle.json` API token from [Kaggle Account Settings](https://www.kaggle.com/settings)
2. Upload it when prompted in the notebook, or place it at `~/.kaggle/kaggle.json`

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

---

## Usage

1. Open `PneumoniaDetection.ipynb` in Jupyter Notebook or Google Colab
2. Run all cells sequentially
3. The notebook will:
   - Download the dataset via Kaggle API
   - Load and preprocess images
   - Train the ResNet model with transfer learning
   - Evaluate on the test set
   - Display metrics: accuracy, confusion matrix, classification report, ROC-AUC

### Environment

```python
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

The notebook auto-detects GPU availability and runs on CUDA if available.

---

## Results

The model is evaluated on the test set (624 images) using the following metrics:

- **Accuracy**
- **Classification Report** (Precision, Recall, F1-score)
- **Confusion Matrix**
- **ROC-AUC Score**

> ⚡ Training was performed on a **NVIDIA Tesla T4** GPU (Google Colab) with PyTorch `2.10.0+cu128` and CUDA `13.0`.

---

## Technologies Used

| Tool | Purpose |
|------|---------|
| **Python** | Core language |
| **PyTorch** | Deep learning framework |
| **Torchvision** | Pretrained models & image transforms |
| **KaggleHub** | Dataset download |
| **scikit-learn** | Metrics (classification report, confusion matrix, ROC-AUC) |
| **Matplotlib / Seaborn** | Visualization |
| **Pillow / OpenCV** | Image processing |
| **Google Colab** | Training environment (GPU) |

---

## License

This project is for educational purposes. The dataset is provided by Kaggle under its respective license.

---

*Built with ❤️ using PyTorch and Transfer Learning*
