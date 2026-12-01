"""Shared pipeline used by every models/*/run.py file.

Tune on validation, record the decisions, then evaluate on the held-out test set.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import sklearn
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits

SEEDS = (17, 29, 43)
DATA_DIR = Path(__file__).resolve().parent / "data" / "cifar100"


def best_config(validation_scores):
    return max(range(len(validation_scores)), key=lambda i: mean(validation_scores[i]))


def load_split(data, kind, split):
    with np.load(data / f"{kind}-{split}.npz", allow_pickle=False) as payload:
        x = np.ascontiguousarray(payload["X"], dtype=np.float32)
        ids = payload["ids"]
        if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
            raise ValueError(f"Invalid feature matrix for {kind}/{split}")
        if ids.shape != (len(x),) or len(np.unique(ids)) != len(x):
            raise ValueError(f"Invalid image IDs for {kind}/{split}")
        if split == "test":
            return x, ids
        y = payload["y"]
        if y.shape != (len(x),) or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError(f"Invalid binary labels for {kind}/{split}")
        return x, y.astype(int), ids


def fit_grid(fit, grid, arrays):
    x, y, vx, vy = arrays
    rows, finalists, scores = [], [], []
    for i, config in enumerate(grid):
        models, val_scores = [], []
        for seed in SEEDS:
            start = time.perf_counter()
            model = fit(x, y, vx, vy, config, seed)
            fit_seconds = time.perf_counter() - start
            row = dict(config_index=i, config=config, seed=seed, fit_seconds=fit_seconds,
                       train_bacc=balanced_accuracy_score(y, model.predict(x)),
                       val_bacc=balanced_accuracy_score(vy, model.predict(vx)),
                       details=getattr(model, "details", {}))
            val_scores.append(row["val_bacc"])
            rows.append(row)
            models.append((model, row))
        scores.append(val_scores)
        finalists.append(models)
    chosen = best_config(scores)
    return rows, chosen, finalists[chosen]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def describe(values):
    return {"mean": mean(values), "sd": stdev(values)}


def run(name, fit, grid, data, out, threads, validation_only):
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=threads):
        x, y, ids_train = load_split(data, "embedding", "train")
        vx, vy, ids_val = load_split(data, "embedding", "validation")
        if x.shape[1] != vx.shape[1] or np.intersect1d(ids_train, ids_val).size:
            raise ValueError("Inconsistent train/validation data")
        tune, chosen, models = fit_grid(fit, grid, (x, y, vx, vy))
        print(f"{name}: selected {grid[chosen]}", flush=True)

        # Persist the completed validation choices before opening test labels.
        dump(out / "validation.json", tune)
        dump(out / "selected.json", grid[chosen])
        dump(out / "environment.json", dict(python=platform.python_version(),
             system=platform.platform(), machine=platform.machine(), threads=threads,
             numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__))
        if validation_only:
            return

        with np.load(data / "test-labels.npz", allow_pickle=False) as labels:
            y, ids, fine = labels["y"], labels["ids"], labels["fine"]
        if (y.ndim != 1 or ids.shape != y.shape or fine.shape != y.shape
                or len(np.unique(ids)) != len(ids) or not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError("Invalid test-label interface")
        if np.intersect1d(ids, np.concatenate((ids_train, ids_val))).size:
            raise ValueError("Test IDs overlap with training or validation")
        tx, test_ids = load_split(data, "embedding", "test")
        if not np.array_equal(test_ids, ids) or tx.shape[1] != x.shape[1]:
            raise ValueError("Test IDs or feature dimension do not match")

        rows, predictions, histories = [], [], {}
        for model, row in models:
            t0 = time.perf_counter()
            for _ in range(5):
                pred = model.predict(tx)
            pred_ms = (time.perf_counter() - t0) * 1000 / 5
            rows.append(dict(row, accuracy=float((y == pred).mean()),
                             test_bacc=balanced_accuracy_score(y, pred), predict_ms=pred_ms,
                             matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist()))
            if hasattr(model, "history"):
                histories[str(row["seed"])] = model.history
            for image_id, subtype, actual, estimate in zip(ids, fine, y, pred):
                predictions.append((row["seed"], image_id, subtype, actual, estimate))
        metrics = ("train_bacc", "val_bacc", "test_bacc", "accuracy", "fit_seconds", "predict_ms")
        dump(out / "test-runs.json", rows)
        dump(out / "summary.json", {m: describe([row[m] for row in rows]) for m in metrics})
        if histories:
            dump(out / "learning-curves.json", histories)
        with (out / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("seed", "image_id", "fine_label", "label", "predict"))
            writer.writerows(predictions)


def main(name, fit, grid):
    """Command line shared by the run files."""
    parser = argparse.ArgumentParser(description=f"Tune and evaluate {name}.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("results") / name)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-only", action="store_true",
                        help="stop before reading the held-out test labels")
    args = parser.parse_args()
    run(name, fit, grid, args.data_dir, args.out_dir, args.threads, args.validation_only)
    return args
