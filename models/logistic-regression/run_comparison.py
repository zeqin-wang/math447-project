"""Compare L1 and L2 logistic regression on the team's CIFAR-100 embeddings."""
import argparse
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


DATA = Path(__file__).resolve().parents[2] / "data" / "cifar100"


def plot_validation(results):
    figure = Figure(figsize=(9, 4), layout="constrained")
    accuracy, weights = figure.subplots(1, 2)
    for penalty, rows in results.items():
        c_values, scores, counts = zip(*rows)
        for axis, values in ((accuracy, np.array(scores) * 100), (weights, counts)):
            axis.semilogx(c_values, values, marker="o", label=penalty.upper())
    for axis in (accuracy, weights):
        axis.set_xticks(c_values, labels=["0.01", "0.1", "1", "10"])
        axis.set_xlabel("C (larger = weaker regularization)")
        axis.grid(axis="y", alpha=0.25)
    accuracy.set_ylabel("Validation balanced accuracy (%)")
    weights.set_ylabel("Nonzero feature weights (out of 512)")
    weights.set_ylim(0, 540)
    accuracy.legend()
    figure.savefig(Path(__file__).with_name("regularization.png"), dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    with np.load(DATA / "embedding-train.npz") as train:
        x_train, y_train = train["X"], train["y"]
    with np.load(DATA / "embedding-validation.npz") as val:
        x_val, y_val = val["X"], val["y"]

    selected = []
    results = {}
    for penalty in ("l1", "l2"):
        results[penalty] = []
        best_score = -1
        for c in (0.01, 0.1, 1, 10):
            model = LogisticRegression(
                penalty=penalty, C=c, solver="liblinear", max_iter=2500, random_state=17
            )
            model.fit(x_train, y_train)
            score = balanced_accuracy_score(y_val, model.predict(x_val))
            print(f"{penalty.upper()} C={c:g}  validation balanced accuracy={score:.2%}")
            results[penalty].append((c, score, np.count_nonzero(model.coef_)))
            if score > best_score:
                best_score = score
                best_model = model
        selected.append(best_model)

    plot_validation(results)
    if args.validation_only:
        return

    with np.load(DATA / "embedding-test.npz") as test, np.load(DATA / "test-labels.npz") as labels:
        if not np.array_equal(test["ids"], labels["ids"]):
            raise ValueError("Test features and labels have different image IDs.")
        x_test, y_test = test["X"], labels["y"]

    for model in selected:
        correct = np.count_nonzero(model.predict(x_test) == y_test)
        active = np.count_nonzero(model.coef_)
        print(f"{model.penalty.upper()} C={model.C:g}  nonzero weights={active}/{x_test.shape[1]}"
              f"  test accuracy={correct}/{len(y_test)} ({correct / len(y_test):.2%})")


if __name__ == "__main__":
    main()
