"""Tune and evaluate k-nearest neighbors, then plot the results."""
import json
import sys
from pathlib import Path

import matplotlib
# Save figures to files without opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, voronoi_plot_2d
from sklearn.decomposition import PCA

# Let Python find evaluation.py in the repository root
sys.path.append(str(Path(__file__).resolve().parents[2]))

from evaluation import load_split, main
from knn import NearestNeighbor, fit

# Try odd values of k only so a vote cannot tie, with large values to show underfitting
GRID = [{"k": k} for k in (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101, 151, 251,
                           501, 1001, 2001, 3001, 3997)]

NAMES = ("Large carnivores", "People")
BLUE, ORANGE = "#2a78d6", "#eb6834"
COLORS, MARKERS = (BLUE, ORANGE), ("o", "s")
INK, GRAY = "#0b0b0b", "#52514e"
VORONOI_POINTS = 40
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def plot_error(out, best_k):
    """Training error and estimated true error for every k in the grid."""
    rows = json.loads((out / "validation.json").read_text())
    # Keep one row per k, since kNN is deterministic and all seeds agree
    by_k = {row["config"]["k"]: row for row in rows}
    ks = sorted(by_k)
    train = [1 - by_k[k]["train_bacc"] for k in ks]
    # Estimate the true error with the validation error, since the true error needs the unknown distribution
    val = [1 - by_k[k]["val_bacc"] for k in ks]
    best = val[ks.index(best_k)]

    # Draw the full range on the left and a zoom on the right, since the largest k dominate the scale
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax in axes:
        ax.plot(ks, val, color=BLUE, marker="o", lw=2, label="Validation error (estimates true error)")
        ax.plot(ks, train, color=ORANGE, marker="s", lw=2, label="Training (empirical) error")
        ax.axvline(best_k, color=GRAY, lw=1, ls=":")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda k, _: f"{k:,.0f}")
        ax.set_xlabel("k (log scale)")
        ax.set_ylabel("Error (1 - balanced accuracy)")
        ax.grid(color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 0.55)
    axes[0].set_title("All k")
    zoom = [i for i, k in enumerate(ks) if k <= 251]
    axes[1].set_xlim(0.9, 260)
    axes[1].set_ylim(-0.002, 1.25 * max(max(val[i], train[i]) for i in zoom))
    axes[1].set_title("Zoom: k up to 251")
    axes[1].annotate(f"lowest: k = {best_k}, {best:.1%}", (best_k, best),
                     xytext=(8, -18), textcoords="offset points", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle("kNN error as k increases", y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.savefig(PLOT_DIR / "error-vs-k.png", dpi=200)
    plt.close(fig)


def nearest_set(points, queries, k):
    """Sorted indices of the k nearest points, one row per query."""
    model = NearestNeighbor(k).fit(points, np.zeros(len(points), dtype=int))
    nearest = np.argpartition(model.squared_distances(queries), k - 1, axis=1)[:, :k]
    return np.sort(nearest, axis=1)


def plot_voronoi(data, best_k):
    """Voronoi cells of a 2D sample, next to its best-k regions."""
    x, y, _ = load_split(data, "embedding", "train")
    pca = PCA(n_components=2).fit(x)
    share = pca.explained_variance_ratio_.sum()
    # Randomly pick the same number of points from each class so the cells stay readable
    rng = np.random.default_rng(447)
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), VORONOI_POINTS // 2, replace=False)
                           for c in (0, 1)])
    points, labels = pca.transform(x[rows]).astype(float), y[rows]

    low, high = points.min(axis=0), points.max(axis=0)
    pad = 0.1 * (high - low)
    xlim, ylim = zip(low - pad, high + pad)
    # Label every pixel with its set of k nearest points and its majority vote
    size = 700
    gx, gy = np.meshgrid(np.linspace(*xlim, size), np.linspace(*ylim, size))
    pixels = np.column_stack([gx.ravel(), gy.ravel()])

    def draw(ax, k, title):
        sets = nearest_set(points, pixels, k)
        vote = (labels[sets].mean(axis=1) > 0.5).reshape(size, size)
        ax.contourf(gx, gy, vote, levels=[-0.5, 0.5, 1.5], colors=COLORS, alpha=0.18)
        if k == 1:
            voronoi_plot_2d(Voronoi(points), ax=ax, show_points=False, show_vertices=False,
                            line_colors=GRAY, line_width=1.2)
            for lines in ax.collections:
                if hasattr(lines, "get_segments"):
                    # Redraw the unbounded borders as solid lines, since SciPy dashes them
                    lines.set_linestyle("solid")
        else:
            # Mark a cell border wherever the set of k nearest points changes
            ids = np.unique(sets, axis=0, return_inverse=True)[1].reshape(size, size)
            border = np.zeros((size, size), dtype=bool)
            border[:, 1:] |= ids[:, 1:] != ids[:, :-1]
            border[1:, :] |= ids[1:, :] != ids[:-1, :]
            ax.contourf(gx, gy, border, levels=[0.5, 1.5], colors=[GRAY])
        for c in (0, 1):
            mask = labels == c
            ax.scatter(*points[mask].T, s=55, color=COLORS[c], marker=MARKERS[c],
                       edgecolor="white", linewidth=1.2, label=NAMES[c], zorder=3)
        # Use equal axes so the borders stay perpendicular to the lines between points
        ax.set(xlim=xlim, ylim=ylim, aspect="equal", title=title,
               xlabel="Principal component 1", ylabel="Principal component 2")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    draw(axes[0], 1, "Voronoi tessellation (nearest point, k = 1)")
    draw(axes[1], best_k, f"Order-{best_k} Voronoi (same {best_k} nearest points, k = {best_k})")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{VORONOI_POINTS} training points in 2D (PCA keeps {share:.0%} of the variance). "
                 "Shading is the majority vote.", y=0.98)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(PLOT_DIR / "voronoi.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    # Tune and evaluate, then plot the error curve and the Voronoi regions for the selected k
    args = main("nearest-neighbor", fit, GRID)
    best_k = json.loads((args.out_dir / "selected.json").read_text())["k"]
    PLOT_DIR.mkdir(exist_ok=True)
    plot_error(args.out_dir, best_k)
    plot_voronoi(args.data_dir, best_k)
