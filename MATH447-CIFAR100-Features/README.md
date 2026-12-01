# MATH 447 · CIFAR-100 shared features

Use this package to train K-Means, logistic regression and a PyTorch neural network on the same CIFAR-100 people vs. large carnivores subset. The feature matrices are already computed, so you can skip image downloads and feature extraction.

## Quick start

Extract the ZIP and open a terminal in the extracted folder. Use Python 3.12 and install the project dependencies. If you already have the environment for our project, you can reuse it.

```sh
python -m pip install -r requirements-lock.txt
```

Run the validation command for your model. Each command writes validation scores and the selected hyperparameters to its own results folder.

```sh
python run.py --features embedding --models kmeans --validation-only --out-dir results/kmeans
python run.py --features embedding --models logistic --validation-only --out-dir results/logistic
python run.py --features embedding --models neural --validation-only --out-dir results/neural
```

The three modules are in `models/`. When the group has finalized its settings, the shared evaluation command records validation choices before reading the held-out test labels.

```sh
python run.py --features embedding --out-dir results/team-final
```

## Files and labels

Each row contains 512 pooled features from a frozen ImageNet-pretrained ResNet-18. Standardization statistics come from the training split. The labels are `0 = large carnivores` and `1 = people`.

| File | Contents |
| --- | --- |
| `embedding_train.npz` | 3,998 rows and labels |
| `embedding_validation.npz` | 999 rows and labels |
| `embedding_test.npz` | 1,000 rows with stable IDs |
| `test_labels.npz` | Held-out labels in test feature order |
| `splits.csv`, `metadata.json` | Shared split manifest and preparation settings |

Dataset source is the [official CIFAR-100 release](https://cave.cs.toronto.edu/kriz/cifar.html).
