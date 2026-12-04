"""Choose k on the validation set, then evaluate the chosen k-NN model on the test set."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from knn import NearestNeighbor

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "cifar100"
RESULT_DIR = ROOT / "results" / "nearest-neighbor"

# Try odd values of k only so a vote cannot tie, with large values to show underfitting
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101, 151, 251, 501, 1001, 2001, 3001, 3997]


def load(split):
    # Read the 512 features of every image in the split, along with its label and image ID
    with np.load(DATA_DIR / f"embedding-{split}.npz") as data:
        return data["X"], data.get("y"), data["ids"]


def load_test_labels(test_ids):
    # Read the test labels, and check that they are in the same order as the test images
    with np.load(DATA_DIR / "test-labels.npz") as data:
        y, ids, animals = data["y"], data["ids"], data["fine"]
    if not np.array_equal(ids, test_ids):
        raise ValueError("Test labels do not line up with the test images")
    return y, animals


def balanced_accuracy(y, labels):
    # Average the accuracy on large carnivores (0) and people (1), so each class counts equally
    return float(np.mean([np.mean(labels[y == c] == c) for c in (0, 1)]))


def save(name, data):
    (RESULT_DIR / name).write_text(json.dumps(data, indent=2) + "\n")


def tune(x, y, x_val, y_val):
    # For each k, train on the training set and record the training and validation error
    rows = []
    for k in K_VALUES:
        model = NearestNeighbor(k).training(x, y)
        train_error = 1 - balanced_accuracy(y, model.classify(x))
        val_error = 1 - balanced_accuracy(y_val, model.classify(x_val))
        rows.append({"k": k, "train_error": train_error, "val_error": val_error})
        print(f"k = {k:>4}: training error {train_error:.2%}, validation error {val_error:.2%}", flush=True)

    # Pick the k with the lowest validation error, preferring the smaller k in a tie
    best = min(rows, key=lambda row: (row["val_error"], row["k"]))
    return rows, best["k"]


def test(x, y, best_k):
    # Train the chosen model, and time how long it takes to classify the test set
    x_test, _, test_ids = load("test")
    y_test, animals = load_test_labels(test_ids)
    start = time.perf_counter()
    model = NearestNeighbor(best_k).training(x, y)
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    labels = model.classify(x_test)
    classify_seconds = time.perf_counter() - start

    # Save the test scores and timings, along with the prediction for every test image
    summary = {"k": best_k,
               "test_accuracy": float(np.mean(labels == y_test)),
               "test_balanced_accuracy": balanced_accuracy(y_test, labels),
               "train_seconds": train_seconds,
               "classify_seconds": classify_seconds,
               "test_images": len(x_test)}
    save("summary.json", summary)
    with (RESULT_DIR / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "animal_or_person", "label", "predicted"))
        writer.writerows(zip(test_ids, animals, y_test, labels))
    return summary


if __name__ == "__main__":
    # Let the group stop before the test set until everyone has settled on their choices
    parser = argparse.ArgumentParser(description="Tune and evaluate k-nearest neighbors.")
    parser.add_argument("--validation-only", action="store_true", help="stop before reading the test labels")
    args = parser.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the training and validation sets, then choose k on the validation set
    x, y, _ = load("train")
    x_val, y_val, _ = load("validation")
    rows, best_k = tune(x, y, x_val, y_val)
    print(f"Chosen k = {best_k}")

    # Save the choice of k before the test labels are ever read
    save("validation.json", rows)
    save("selected.json", {"k": best_k})

    # Evaluate the chosen k on the test set, unless the run stops at validation
    if not args.validation_only:
        summary = test(x, y, best_k)
        print(f"Test accuracy {summary['test_accuracy']:.2%}, "
              f"balanced accuracy {summary['test_balanced_accuracy']:.2%}, "
              f"classified {summary['test_images']} images in {summary['classify_seconds']:.1f} s")
