"""Tune on validation, record the decisions, then evaluate on the held-out test set."""
import argparse
import csv
import importlib
import json
import platform
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import sklearn
import torch
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits

SEEDS = (17, 29, 43)
GRIDS = {
    "kmeans": [{"k": k} for k in (2, 5, 10, 20)],
    "logistic": [{"C": c} for c in (0.01, 0.1, 1, 10)],
    "neural": [{"width": w, "l2": l2} for w in (16, 64, 256) for l2 in (0.01, 0)],
}


def best_config(validation_scores):
    return max(range(len(validation_scores)), key=lambda i: mean(validation_scores[i]))


def load_split(data, kind, split):
    with np.load(data / f"{kind}_{split}.npz", allow_pickle=False) as payload:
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


def fit_grid(name, arrays):
    x, y, vx, vy = arrays
    fit = importlib.import_module(f"models.{name}").fit
    rows, finalists, scores = [], [], []
    for i, config in enumerate(GRIDS[name]):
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


def run(data, out, kinds, names, threads, validation_only):
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    tune, selected, retained, dimensions = {}, {}, {}, {}
    reference = None
    with threadpool_limits(limits=threads):
        for kind in kinds:
            x, y, ids_train = load_split(data, kind, "train")
            vx, vy, ids_val = load_split(data, kind, "validation")
            if x.shape[1] != vx.shape[1] or np.intersect1d(ids_train, ids_val).size:
                raise ValueError(f"Inconsistent train/validation data for {kind}")
            if reference is not None and not all(
                np.array_equal(a, b) for a, b in zip(reference, (ids_train, ids_val, y, vy))
            ):
                raise ValueError(f"Train/validation IDs or labels differ for {kind}")
            reference = (ids_train, ids_val, y, vy)
            arrays = (x, y, vx, vy)
            dimensions[kind] = x.shape[1]
            for name in names:
                key = f"{kind}/{name}"
                rows, chosen, models = fit_grid(name, arrays)
                tune[key] = rows
                selected[key] = GRIDS[name][chosen]
                retained[key] = models
                print(f"{key}: {selected[key]}", flush=True)
        # Persist the completed validation choices before opening test labels.
        dump(out / "validation.json", tune)
        dump(out / "selected.json", selected)
        dump(out / "environment.json", dict(python=platform.python_version(),
             system=platform.platform(), machine=platform.machine(), threads=threads,
             numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__))
        if validation_only:
            return

        with np.load(data / "test_labels.npz", allow_pickle=False) as labels:
            y, ids, fine = labels["y"], labels["ids"], labels["fine"]
        if (y.ndim != 1 or ids.shape != y.shape or fine.shape != y.shape
                or len(np.unique(ids)) != len(ids) or not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError("Invalid test-label interface")

        if np.intersect1d(ids, np.concatenate(reference[:2])).size:
            raise ValueError("Test IDs overlap with training or validation")
        tests = {}
        for kind in kinds:
            tx, test_ids = load_split(data, kind, "test")
            if not np.array_equal(test_ids, ids) or tx.shape[1] != dimensions[kind]:
                raise ValueError(f"Test IDs or feature dimension do not match for {kind}")
            tests[kind] = tx

        rows, predictions, histories, summary = [], [], {}, {}
        for key, models in retained.items():
            tx = tests[key.split("/")[0]]
            repeat_rows = []
            for model, row in models:
                t0 = time.perf_counter()
                for _ in range(5):
                    pred = model.predict(tx)
                pred_ms = (time.perf_counter() - t0) * 1000 / 5
                result = dict(row, experiment=key,
                              accuracy=float((y == pred).mean()),
                              test_bacc=balanced_accuracy_score(y, pred),
                              predict_ms=pred_ms, matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())
                if hasattr(model, "predict_clusters"):
                    result["ari"] = adjusted_rand_score(y, model.predict_clusters(tx))
                if hasattr(model, "history"):
                    histories[f"{key}/{row['seed']}"] = model.history
                for image_id, subtype, actual, estimate in zip(ids, fine, y, pred):
                    predictions.append((key, row["seed"], image_id, subtype, actual, estimate))
                repeat_rows.append(result)
            rows.extend(repeat_rows)
            metrics = ("train_bacc", "val_bacc", "test_bacc", "accuracy", "fit_seconds", "predict_ms")
            if "ari" in repeat_rows[0]:
                metrics += ("ari",)
            summary[key] = {metric: describe([row[metric] for row in repeat_rows]) for metric in metrics}
        dump(out / "test_runs.json", rows)
        dump(out / "summary.json", summary)
        dump(out / "learning_curves.json", histories)
        with (out / "predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("experiment", "seed", "image_id", "fine_label", "label", "predict"))
            writer.writerows(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/cifar100"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/cifar100"))
    parser.add_argument("--features", nargs="+", default=("raw", "embedding"))
    parser.add_argument("--models", nargs="+", choices=tuple(GRIDS), default=tuple(GRIDS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, args.features, args.models, args.threads, args.validation_only)
