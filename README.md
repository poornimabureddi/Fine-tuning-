# Knee Osteoarthritis Detection Using Deep Learning with Activation Function Rotation

> Automated KL-grade classification of knee X-ray images using transfer learning and rotating activation function schemes across eight CNN architectures.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
- [Activation Function Schemes (AFS)](#activation-function-schemes-afs)
- [Models Tested](#models-tested)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

---

## Overview

This project automates the diagnosis of **Knee Osteoarthritis (KOA)** using deep learning and transfer learning techniques. Knee X-ray images are classified according to the **Kellgren-Lawrence (KL) grading system**, which assesses KOA severity on a scale of **0 to 4**:

| KL Grade | Severity |
|----------|----------|
| 0 | Normal |
| 1 | Doubtful |
| 2 | Mild |
| 3 | Moderate |
| 4 | Severe |

The key contribution of this work is the systematic **rotation of activation functions** across the dense classification head — referred to as **Activation Function Schemes (AFS)** — applied to eight pretrained CNN base architectures to identify the optimal configuration for diagnosis accuracy.

---

## Dataset

The dataset is sourced from the **Osteoarthritis Initiative (OAI)** and public repositories (e.g., [Kaggle](https://www.kaggle.com/)):

- Knee X-ray images labeled with KL grades 0–4
- Images preprocessed and resized to match each model's input requirements
- Standard train/validation/test splits applied

---

## Architecture

Each model follows this structure:

```
Pretrained CNN Base (frozen weights)
        ↓
    Flatten
        ↓
Dense(1024, activation=AFS[0])
        ↓
Dense(512,  activation=AFS[1])
        ↓
Dense(256,  activation=AFS[2])
        ↓
Dense(5,    activation='sigmoid')   ← fixed
```

- The **base CNN layers are frozen** (transfer learning)
- A **custom classification head** is appended
- The **sigmoid** activation in the final layer is fixed for multi-label binary classification across 5 KL grades

---

## Activation Function Schemes (AFS)

Three rotation schemes are tested across the first three dense layers:

| Scheme | Dense(1024) | Dense(512) | Dense(256) | Dense(5) |
|--------|-------------|------------|------------|----------|
| **AFS-1** | ELU | Swish | ReLU | Sigmoid |
| **AFS-2** | Swish | ReLU | ELU | Sigmoid |
| **AFS-3** | ReLU | ELU | Swish | Sigmoid |

Each scheme is evaluated across all eight models to determine which combination of architecture + activation ordering yields the best diagnostic performance.

---

## Models Tested

Eight pretrained CNN architectures are benchmarked:

1. NASNetMobile / NASNetLarge
2. ResNet50
3. DenseNet121 / DenseNet169
4. VGG16
5. InceptionV3
6. EfficientNet (variant)
7. MobileNetV2
8. Xception

> Each model is tested with all three AFS variants, resulting in **24 total experimental configurations**.

---

## Project Structure

```
knee-koa-detection/
│
├── data/
│   ├── train/
│   ├── val/
│   └── test/
│
├── models/
│   ├── resnet50_afs1.py
│   ├── resnet50_afs2.py
│   ├── densenet_afs3.py
│   └── ...
│
├── utils/
│   ├── data_loader.py
│   ├── metrics.py
│   └── visualize.py
│
├── results/
│   └── accuracy_comparison.csv
│
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/knee-koa-detection.git
cd knee-koa-detection

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt** should include:

```
tensorflow>=2.10
keras
numpy
pandas
matplotlib
scikit-learn
opencv-python
```

---

## Usage

### Training a Model

```bash
python train.py --model resnet50 --afs 1 --epochs 50 --batch_size 32
```

| Argument | Description | Options |
|----------|-------------|---------|
| `--model` | Base CNN architecture | `resnet50`, `densenet121`, `nasnet`, ... |
| `--afs` | Activation Function Scheme | `1`, `2`, `3` |
| `--epochs` | Number of training epochs | Integer |
| `--batch_size` | Batch size | Integer |

### Evaluating a Model

```bash
python evaluate.py --model resnet50 --afs 1 --weights ./saved_models/resnet50_afs1.h5
```

---

## Results

Accuracy and performance metrics (F1-score, AUC, confusion matrix) are logged per model and AFS scheme. Summary results are stored in `results/accuracy_comparison.csv`.

| Model | AFS-1 Acc. | AFS-2 Acc. | AFS-3 Acc. |
|-------|-----------|-----------|-----------|
| ResNet50 | — | — | — |
| DenseNet121 | — | — | — |
| NASNet | — | — | — |
| ... | — | — | — |

> Results will be populated after full experimental runs.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{koa_afs_2024,
  title     = {Knee Osteoarthritis Detection with Activation Function Rotation in Deep Learning},
  author    = {Your Name},
  year      = {2024},
  url       = {https://github.com/your-username/knee-koa-detection}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
