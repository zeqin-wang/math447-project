# MATH 447 Final Project: Image Classification

Final project for MATH 447 (Mathematics of Machine Learning).

> **Status:** early draft. This README will be finalized later.

## Overview

We classify images as **people** or **large carnivores** using numerical features
extracted from each image. Three supervised models are trained on the same data
and compared on held-out images.

| Model | File | Implementation |
| --- | --- | --- |
| k-nearest neighbors | `models/nearest_neighbor.py` | NumPy |
| Logistic regression | `models/logistic_regression.py` | scikit-learn |
| Neural network | `models/neural_network.py` | PyTorch |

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
| Train | 3,998 | `embedding_train.npz` |
| Validation | 999 | `embedding_validation.npz` |
| Test | 1,000 | `embedding_test.npz`, `test_labels.npz` |

`splits.csv` lists the split, label and original class of every image.
`metadata.json` records how the features were prepared.

## Repository Structure

```
data/cifar100/               features, labels and split information
models/                      one file per model
evaluation.py                shared loading, tuning and scoring code
run_nearest_neighbor.py      one run file per model
run_logistic_regression.py
run_neural_network.py
requirements-lock.txt        Python dependencies
```

## Setup and Usage

Use Python 3.12.

```sh
python -m pip install -r requirements-lock.txt
```

Tune each model on the validation set:

```sh
python run_nearest_neighbor.py --validation-only
python run_logistic_regression.py --validation-only
python run_neural_network.py --validation-only
```

Results go to `results/<model>/`. Once the group has finalized its settings, run the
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
