"""Draw the k-NN figures from the results of run.py."""
import csv
import json
import time
from pathlib import Path

import matplotlib
# Save figures to files without opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.decomposition import PCA

from knn import NearestNeighbor
from run import RESULT_DIR, balanced_accuracy, load

PLOT_DIR = Path(__file__).resolve().parent / "plots"
NAMES = ("Large carnivores", "People")
BLUE, ORANGE, INK, GRAY = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
COLORS, MARKERS = (BLUE, ORANGE), ("o", "s")
SEED = 447


def style(ax, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def log_ticks(ax, values):
    # Label the log-scale axis with the exact values that were measured
    ax.set_xscale("log")
    ax.set_xticks(values)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_minor_formatter(lambda v, _: "")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / name, dpi=200)
    plt.close(fig)


def plot_error(best_k):
    # Read the training and validation error of every k from run.py
    rows = json.loads((RESULT_DIR / "validation.json").read_text())
    ks = [row["k"] for row in rows]
    train = [row["train_error"] for row in rows]
    val = [row["val_error"] for row in rows]

    # Draw the full range on the left and a zoom on the small k on the right, since the largest k dominate the scale
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, title in zip(axes, ("All k", "Zoom: k up to 251")):
        ax.plot(ks, val, color=BLUE, marker="o", lw=2, label="Validation error (estimates true error)")
        ax.plot(ks, train, color=ORANGE, marker="s", lw=2, label="Training error")
        ax.axvline(best_k, color=GRAY, lw=1, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        style(ax, "k (log scale)", "Error (1 - balanced accuracy)", title)
    small = [i for i, k in enumerate(ks) if k <= 251]
    axes[1].set_xlim(0.9, 260)
    axes[1].set_ylim(-0.002, 1.25 * max(max(val[i], train[i]) for i in small))
    axes[1].annotate(f"lowest: k = {best_k}, {val[ks.index(best_k)]:.1%}", (best_k, val[ks.index(best_k)]),
                     xytext=(8, -18), textcoords="offset points", color=INK)
    axes[0].legend(frameon=False)
    save(fig, "error-vs-k.png")


def plot_voronoi(best_k):
    # Project the training set onto 2 dimensions, and pick 20 random points from each class
    x, y, _ = load("train")
    pca = PCA(n_components=2).fit(x)
    rng = np.random.default_rng(SEED)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), 20, replace=False) for c in (0, 1)])
    points, labels = pca.transform(x[rows]), y[rows]

    # Build a grid of pixels covering the points, with some padding around the edges
    low, high = points.min(axis=0), points.max(axis=0)
    pad = 0.1 * (high - low)
    size = 300
    gx, gy = np.meshgrid(np.linspace(low[0] - pad[0], high[0] + pad[0], size),
                         np.linspace(low[1] - pad[1], high[1] + pad[1], size))
    pixels = np.column_stack([gx.ravel(), gy.ravel()])

    # For k = 1 and the chosen k, shade every pixel by the class that k-NN gives it
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, k in zip(axes, (1, best_k)):
        vote = NearestNeighbor(k).training(points, labels).classify(pixels).reshape(size, size)
        ax.contourf(gx, gy, vote, levels=[-0.5, 0.5, 1.5], colors=COLORS, alpha=0.18)

        # If k is 1, then draw the Voronoi cells, since each cell takes the label of the point inside it
        if k == 1:
            voronoi_plot_2d(Voronoi(points), ax=ax, show_points=False, show_vertices=False,
                            line_colors=GRAY, line_width=1.2)
        for c in (0, 1):
            ax.scatter(*points[labels == c].T, s=55, color=COLORS[c], marker=MARKERS[c],
                       edgecolor="white", linewidth=1.2, label=NAMES[c], zorder=3)
        ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), aspect="equal",
               xlabel="Principal component 1", ylabel="Principal component 2",
               title="Voronoi tessellation (k = 1)" if k == 1 else f"Decision regions (k = {k})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("40 training points in 2D (PCA). Shading is the majority vote.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(PLOT_DIR / "voronoi.png", dpi=200)
    plt.close(fig)


def plot_confusion():
    # Count each pair of true/predicted labels from the test predictions saved by run.py
    summary = json.loads((RESULT_DIR / "summary.json").read_text())
    with (RESULT_DIR / "predictions.csv").open() as stream:
        pairs = [(int(row["label"]), int(row["predicted"])) for row in csv.DictReader(stream)]
    matrix = np.zeros((2, 2), dtype=int)
    for true, predicted in pairs:
        matrix[true, predicted] += 1
    share = matrix / matrix.sum(axis=1, keepdims=True)

    # Draw the matrix with each cell's count and its share of the true class
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]}\n({share[i, j]:.1%})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else INK, fontsize=12)
    ax.set(xticks=(0, 1), yticks=(0, 1), xticklabels=NAMES, yticklabels=NAMES,
           xlabel="Predicted class", ylabel="True class",
           title=f"Test confusion matrix (k = {summary['k']}, accuracy {summary['test_accuracy']:.1%})")
    save(fig, "confusion-matrix.png")
    return matrix.tolist()


def plot_runtime(best_k):
    x, y, _ = load("train")
    queries = load("test")[0][:100]

    def measure(x_train, y_train, points):
        # Time the whole classification, and the sorting step on its own, for the same points
        model = NearestNeighbor(best_k).training(x_train, y_train)
        start = time.perf_counter()
        model.classify(points)
        total = time.perf_counter() - start
        distances = np.random.default_rng(SEED).random((len(points), len(x_train)))
        start = time.perf_counter()
        for row in distances:
            np.argsort(row, kind="stable")
        return total, time.perf_counter() - start

    # Grow the training size m by repeating training rows, since the running time does not depend on the values
    ms = [500, 1000, 2000, 4000, 8000, 16000, 32000]
    by_m = [measure(x[np.arange(m) % len(x)], y[np.arange(m) % len(x)], queries) for m in ms]

    # Grow the dimension d by keeping the first d features
    ds = [32, 64, 128, 256, 512]
    by_d = [measure(x[:, :d], y, queries[:, :d]) for d in ds]

    # Plot the time per point against m on the left and against d on the right
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, values, times, xlabel, title in (
            (axes[0], ms, by_m, "Training examples m (log scale)", "Grows with m (d = 512)"),
            (axes[1], ds, by_d, "Feature dimension d (log scale)", f"Grows with d (m = {len(x):,})")):
        total, sort = (np.array(t) * 1000 / len(queries) for t in zip(*times))
        ax.plot(values, total, color=BLUE, marker="o", lw=2, label="Whole hypothesis (distances + sort + vote)")
        ax.plot(values, sort, color=ORANGE, marker="s", lw=2, label="Sorting the distances only")
        ax.plot(values, total[0] * np.array(values) / values[0], color=INK, lw=1, ls=":",
                label="Linear growth (reference)")
        ax.set_yscale("log")
        log_ticks(ax, values)
        style(ax, xlabel, "Time per new point (ms, log scale)", title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Time to classify one new point with k = {best_k} (average over {len(queries)} test points)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(PLOT_DIR / "runtime-scaling.png", dpi=200)
    plt.close(fig)
    return {"m": dict(values=ms, total_seconds=[t[0] for t in by_m], sort_seconds=[t[1] for t in by_m]),
            "d": dict(values=ds, total_seconds=[t[0] for t in by_d], sort_seconds=[t[1] for t in by_d]),
            "points": len(queries)}


def plot_learning_curve():
    x, y, _ = load("train")
    x_val, y_val, _ = load("validation")
    rng = np.random.default_rng(SEED)

    # For each training size, train on 5 random subsets and record the average validation error of each k
    sizes = [50, 100, 200, 400, 800, 1600, len(x)]
    ks = {1: BLUE, 3: ORANGE, 15: GRAY}
    curves = {k: [] for k in ks}
    for m in sizes:
        errors = {k: [] for k in ks}
        for _ in range(1 if m == len(x) else 5):
            rows = rng.choice(len(x), m, replace=False)
            for k in ks:
                labels = NearestNeighbor(k).training(x[rows], y[rows]).classify(x_val)
                errors[k].append(1 - balanced_accuracy(y_val, labels))
        for k in ks:
            curves[k].append((float(np.mean(errors[k])), float(np.std(errors[k]))))

    # Plot the average error of each k, with a band for the spread over the subsets
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for k, color in ks.items():
        mean, sd = np.array(curves[k]).T
        ax.plot(sizes, mean, color=color, marker="o", lw=2, label=f"k = {k}")
        ax.fill_between(sizes, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
    log_ticks(ax, sizes)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    style(ax, "Training examples m (log scale)", "Validation error (1 - balanced accuracy)",
          "Learning curve (band = 1 sd over 5 random subsets)")
    ax.legend(frameon=False)
    save(fig, "learning-curve.png")
    return dict(sizes=sizes, curves={str(k): v for k, v in curves.items()})


def plot_dimension(best_k):
    x, y, _ = load("train")
    x_val, y_val, _ = load("validation")
    rng = np.random.default_rng(SEED)

    # For each d, keep d random features, and record the validation error and how far the nearest point is compared to an average point
    dims = [2, 4, 8, 16, 32, 64, 128, 256, 512]
    error, ratio = [], []
    for d in dims:
        errors, ratios = [], []
        for _ in range(1 if d == 512 else 3):
            cols = rng.permutation(512)[:d]
            labels = NearestNeighbor(best_k).training(x[:, cols], y).classify(x_val[:, cols])
            errors.append(1 - balanced_accuracy(y_val, labels))
            subset_ratios = []
            for point in x_val[:300, cols]:
                distances = np.linalg.norm(x[:, cols] - point, axis=1)
                subset_ratios.append(distances.min() / distances.mean())
            ratios.append(float(np.mean(subset_ratios)))
        error.append((float(np.mean(errors)), float(np.std(errors))))
        ratio.append((float(np.mean(ratios)), float(np.std(ratios))))

    # Plot the error on the left and the distance ratio on the right
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, values, color in ((axes[0], error, BLUE), (axes[1], ratio, ORANGE)):
        mean, sd = np.array(values).T
        ax.plot(dims, mean, color=color, marker="o", lw=2)
        ax.fill_between(dims, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
        log_ticks(ax, dims)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    style(axes[0], "Random features kept, d (log scale)", "Validation error (1 - balanced accuracy)",
          f"Error with k = {best_k} (band = 1 sd over 3 feature subsets)")
    style(axes[1], "Random features kept, d (log scale)", "Nearest distance / average distance",
          "Nearest point vs a typical point")
    save(fig, "dimension-effect.png")
    return dict(dims=dims, error=error, nearest_over_mean=ratio)


if __name__ == "__main__":
    # Read the chosen k from run.py, then draw every figure
    best_k = json.loads((RESULT_DIR / "selected.json").read_text())["k"]
    PLOT_DIR.mkdir(exist_ok=True)
    plot_error(best_k)
    plot_voronoi(best_k)
    numbers = dict(confusion=plot_confusion(),
                   runtime=plot_runtime(best_k),
                   learning_curve=plot_learning_curve(),
                   dimension=plot_dimension(best_k))

    # Save the plotted numbers next to the figures so the write-ups can quote them
    (PLOT_DIR / "plot-data.json").write_text(json.dumps(numbers, indent=2) + "\n")
