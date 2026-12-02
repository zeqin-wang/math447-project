"""Extra kNN plots: confusion matrix, runtime scaling, learning curve and dimension effects."""
import json
import sys
import time
from pathlib import Path

import matplotlib
# Save figures to files without opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits

# Let Python find evaluation.py in the repository root
sys.path.append(str(Path(__file__).resolve().parents[2]))

from evaluation import DATA_DIR, load_split
from knn import NearestNeighbor
from run import BLUE, GRAY, INK, NAMES, ORANGE, PLOT_DIR

SEED = 447
THREADS = 4
RESULT_DIR = Path(__file__).resolve().parents[2] / "results" / "nearest-neighbor"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def seconds(job, repeats=5):
    """Median wall-clock time of job() over a few repeats."""
    # Run once first to warm up the caches and the thread pool
    job()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        job()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def plot_confusion(data, best_k):
    """Test-set confusion matrix of the selected model."""
    # Predict the test set with the selected k, and count each type of mistake
    x, y, _ = load_split(data, "embedding", "train")
    tx, ids = load_split(data, "embedding", "test")
    with np.load(data / "test-labels.npz", allow_pickle=False) as labels:
        ty = labels["y"]
    pred = NearestNeighbor(best_k).fit(x, y).predict(tx)
    matrix = confusion_matrix(ty, pred, labels=[0, 1])
    share = matrix / matrix.sum(axis=1, keepdims=True)

    # Draw the matrix with each cell's count and its share of the true class
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]}\n({share[i, j]:.1%})", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else INK, fontsize=12)
    ax.set(xticks=(0, 1), yticks=(0, 1), xticklabels=NAMES, yticklabels=NAMES,
           xlabel="Predicted class", ylabel="True class")
    ax.set_title(f"Test confusion matrix (k = {best_k}, "
                 f"accuracy {np.mean(pred == ty):.1%})")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "confusion-matrix.png", dpi=200)
    plt.close(fig)
    return matrix.tolist()


def plot_runtime(data, best_k):
    """Prediction time as the training size n and the dimension d grow."""
    x, y, _ = load_split(data, "embedding", "train")
    queries, _ = load_split(data, "embedding", "test")
    m = len(queries)

    def measure(xs, ys, qs):
        # Time the distance matrix, the selection of k neighbors, and the whole prediction separately
        model = NearestNeighbor(best_k).fit(xs, ys)
        dist = model.squared_distances(qs)
        t_dist = seconds(lambda: model.squared_distances(qs))
        t_pick = seconds(lambda: np.argpartition(dist, best_k - 1, axis=1)[:, :best_k])
        t_all = seconds(lambda: model.predict(qs))
        return t_dist, t_pick, t_all

    results = {}
    with threadpool_limits(limits=THREADS):
        # Stretch n by repeating the training rows, since the running time does not depend on the values
        ns = [500, 1000, 2000, 4000, 8000, 16000, 32000]
        by_n = []
        for n in ns:
            rows = np.arange(n) % len(x)
            by_n.append(measure(x[rows], y[rows], queries))
        ds = [32, 64, 128, 256, 512]
        by_d = [measure(x[:, :d], y, queries[:, :d]) for d in ds]
    results["n"] = dict(m=m, k=best_k, values=ns, dist=[r[0] for r in by_n],
                        select=[r[1] for r in by_n], total=[r[2] for r in by_n])
    results["d"] = dict(m=m, k=best_k, n=len(x), values=ds, dist=[r[0] for r in by_d],
                        select=[r[1] for r in by_d], total=[r[2] for r in by_d])

    # Plot the times against n on the left and against d on the right
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, xs, label in ((axes[0], "n", ns, "Training rows n (log scale)"),
                               (axes[1], "d", ds, "Feature dimension d (log scale)")):
        r = results[key]
        ax.plot(xs, np.array(r["total"]) * 1000, color=BLUE, marker="o", lw=2, label="Total predict")
        ax.plot(xs, np.array(r["dist"]) * 1000, color=ORANGE, marker="s", lw=2, label="Distance matrix")
        ax.plot(xs, np.array(r["select"]) * 1000, color=GRAY, marker="^", lw=2, label="Pick k smallest")
        # Draw what linear growth would look like, starting from the first total
        guide = r["total"][0] * 1000 * np.array(xs) / xs[0]
        ax.plot(xs, guide, color=INK, lw=1, ls=":", label="Linear growth (reference)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.xaxis.set_minor_formatter(lambda v, _: "")
        style(ax, label, "Time for 1,000 test queries (ms, log scale)")
    axes[0].set_title("Grows with n (d = 512)")
    axes[1].set_title(f"Grows with d (n = {len(x):,})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Brute-force kNN prediction time for {m:,} queries, k = {best_k}", y=0.98)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(PLOT_DIR / "runtime-scaling.png", dpi=200)
    plt.close(fig)
    return results


def plot_learning_curve(data):
    """Validation error as the training set grows, for a few values of k."""
    x, y, _ = load_split(data, "embedding", "train")
    vx, vy, _ = load_split(data, "embedding", "validation")
    rng = np.random.default_rng(SEED)
    # Train on random subsets of increasing size and score each one on the validation set
    sizes = [50, 100, 200, 400, 800, 1600, len(x)]
    ks = {1: BLUE, 3: ORANGE, 15: GRAY}
    repeats = 10
    curves = {k: [] for k in ks}
    for n in sizes:
        errors = {k: [] for k in ks}
        # Average over random subsamples, except for the full training set where repeating adds nothing
        for _ in range(1 if n == len(x) else repeats):
            rows = rng.choice(len(x), n, replace=False)
            for k in ks:
                pred = NearestNeighbor(k).fit(x[rows], y[rows]).predict(vx)
                errors[k].append(1 - balanced_accuracy_score(vy, pred))
        for k in ks:
            curves[k].append((float(np.mean(errors[k])), float(np.std(errors[k]))))

    # Plot the mean error of each k with a band for the spread
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for k, color in ks.items():
        mean, sd = np.array(curves[k]).T
        ax.plot(sizes, mean, color=color, marker="o", lw=2, label=f"k = {k}")
        ax.fill_between(sizes, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_minor_formatter(lambda v, _: "")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_minor_formatter(lambda v, _: "")
    ax.set_yticks([0.03, 0.05, 0.1, 0.2])
    style(ax, "Training rows n (log scale)", "Validation error (1 - balanced accuracy)")
    ax.legend(frameon=False)
    ax.set_title("Learning curve (band = 1 sd over 10 subsamples)")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "learning-curve.png", dpi=200)
    plt.close(fig)
    return dict(sizes=sizes, curves={str(k): v for k, v in curves.items()})


def plot_dimension(data, best_k):
    """Accuracy and distance concentration when only d random features are kept."""
    x, y, _ = load_split(data, "embedding", "train")
    vx, vy, _ = load_split(data, "embedding", "validation")
    rng = np.random.default_rng(SEED)
    # Keep only d randomly chosen features, and record the error and the distance ratio
    dims = [2, 4, 8, 16, 32, 64, 128, 256, 512]
    repeats = 10
    err, ratio = [], []
    # Use 300 validation queries for the distance statistics
    queries = vx[:300]
    for d in dims:
        errs, ratios = [], []
        for _ in range(1 if d == 512 else repeats):
            cols = rng.permutation(512)[:d]
            model = NearestNeighbor(best_k).fit(x[:, cols], y)
            errs.append(1 - balanced_accuracy_score(vy, model.predict(vx[:, cols])))
            dist = np.sqrt(np.maximum(model.squared_distances(queries[:, cols]), 0))
            # Compare the nearest distance with the average distance, where a value near 1 means all points look equally far
            ratios.append(float(np.mean(dist.min(axis=1) / dist.mean(axis=1))))
        err.append((float(np.mean(errs)), float(np.std(errs))))
        ratio.append((float(np.mean(ratios)), float(np.std(ratios))))

    # Plot the error on the left and the distance ratio on the right
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, values, color in ((axes[0], err, BLUE), (axes[1], ratio, ORANGE)):
        mean, sd = np.array(values).T
        ax.plot(dims, mean, color=color, marker="o", lw=2)
        ax.fill_between(dims, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(dims)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.xaxis.set_minor_formatter(lambda v, _: "")
    style(axes[0], "Random features kept, d (log scale)", "Validation error (1 - balanced accuracy)")
    style(axes[1], "Random features kept, d (log scale)", "Nearest distance / average distance")
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].set_title(f"Error with k = {best_k} (band = 1 sd over 10 feature subsets)")
    axes[1].set_title("Nearest point vs a typical point")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "dimension-effect.png", dpi=200)
    plt.close(fig)
    return dict(dims=dims, error=err, nearest_over_mean=ratio)


if __name__ == "__main__":
    # Read the selected k, then draw every figure and keep its numbers
    best_k = json.loads((RESULT_DIR / "selected.json").read_text())["k"]
    PLOT_DIR.mkdir(exist_ok=True)
    numbers = dict(confusion=plot_confusion(DATA_DIR, best_k),
                   runtime=plot_runtime(DATA_DIR, best_k),
                   learning_curve=plot_learning_curve(DATA_DIR),
                   dimension=plot_dimension(DATA_DIR, best_k))
    # Save the plotted numbers next to the figures so the write-ups can quote them
    (PLOT_DIR / "plot-data.json").write_text(json.dumps(numbers, indent=2) + "\n")
