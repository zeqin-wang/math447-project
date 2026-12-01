# MATH 447 Final Project: Image Classification

Final project for MATH 447 (Mathematics of Machine Learning).

> **Status:** early draft. This README will be finalized later.

## Overview

We classify images as **people** or **large carnivores** using numerical features
extracted from each image. Three supervised models are trained on the same data
and compared on held-out images.

| Model | File | Implementation |
| --- | --- | --- |
| k-nearest neighbors | `models/nearest-neighbor/knn.py` | NumPy |
| Logistic regression | `models/logistic-regression/regression.py` | scikit-learn |
| Neural network | `models/neural-network/neural.py` | PyTorch |

## Dataset

A subset of [CIFAR-100](https://cave.cs.toronto.edu/kriz/cifar.html) with 10 of its
classes, grouped into two labels:

- `0` large carnivores: bear, leopard, lion, tiger, wolf
- `1` people: baby, boy, girl, man, woman

Each row holds 512 features from a frozen ResNet-18 pretrained on ImageNet. They
are already computed and standardized with training-set statistics, so no image
download is needed. Exact duplicate images across splits were removed.

| Split | Rows | Files in `data/cifar100/` |
| --- | --- | --- |
| Train | 3,998 | `embedding-train.npz` |
| Validation | 999 | `embedding-validation.npz` |
| Test | 1,000 | `embedding-test.npz`, `test-labels.npz` |

`splits.csv` lists the split, label and original class of every image.
`metadata.json` records how the features were prepared.

## Repository Structure

```
data/cifar100/               features, labels and split information
models/
  logistic-regression/
    regression.py            model
    run.py                   tune and evaluate
  nearest-neighbor/
    knn.py
    run.py                   also saves the plots
    plots/
  neural-network/
    neural.py
    run.py
evaluation.py                shared loading, tuning and scoring code
requirements-lock.txt        Python dependencies
```

## Setup and Usage

Use Python 3.12.

```sh
python -m pip install -r requirements-lock.txt
```

Tune each model on the validation set:

```sh
python models/nearest-neighbor/run.py --validation-only
python models/logistic-regression/run.py --validation-only
python models/neural-network/run.py --validation-only
```

Results go to `results/<model>/`, and the kNN plots go to
`models/nearest-neighbor/plots/`. Once the group has finalized its settings, run the
same commands without `--validation-only` to evaluate on the test set. Selected
settings are saved before the test labels are read.

Each setting is run with three random seeds. kNN and logistic regression are
deterministic, so their accuracy is the same for every seed.

## Deliverables

- Written report (less than 20 pages), with commented code at the end
- 15-minute presentation
- Working program that we can demonstrate and explain

Due Friday, December 4, 2026 on Gradescope.

## Group Members

To be added.
