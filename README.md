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
    run.py                   tune and evaluate the L2 baseline
    run_comparison.py        compare L1 and L2 regularization
  nearest-neighbor/
    knn.py                   model, written after Section 19.1 of the textbook
    run.py                   tune and evaluate (self-contained)
    plots.py                 draw the figures from run.py's results
    plots/
  neural-network/
    neural.py
    run.py
evaluation.py                shared loading, tuning and scoring code (logistic regression and neural network)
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

Results go to `results/<model>/`. Run `python models/nearest-neighbor/plots.py` after the
kNN run to draw its figures in `models/nearest-neighbor/plots/`. Once the group has finalized its settings, run the
same commands without `--validation-only` to evaluate on the test set. Selected
settings are saved before the test labels are read.

The shared evaluation runs each setting with three random seeds. Logistic regression is
deterministic, so its accuracy is the same for every seed. kNN uses its own run.py and has
no randomness, so it runs each k once.

### Logistic regression comparison

Run the L1 and L2 comparison from the repository root:

```sh
python models/logistic-regression/run_comparison.py
```

This experiment uses the same splits, the liblinear solver and seed 17. It selects
C separately for each penalty using validation balanced accuracy. On the 1,000
test images, L1 classified 989 correctly with 111 nonzero feature weights. L2
classified 984 correctly with all 512 weights nonzero. The script prints both
results and regenerates the validation plot. Add `--validation-only` to generate
the plot without evaluating the test set.

[Analysis](models/logistic-regression/comparison.md) ·
[Validation plot](models/logistic-regression/regularization.png) ·
[Word report](models/logistic-regression/logistic-report.docx)

## Deliverables

- Written report (less than 20 pages), with commented code at the end
- 15-minute presentation
- Working program that we can demonstrate and explain
