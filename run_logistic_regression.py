"""Tune and evaluate logistic regression."""
from evaluation import main
from models.logistic_regression import fit

GRID = [{"C": c} for c in (0.01, 0.1, 1, 10)]

if __name__ == "__main__":
    main("logistic_regression", fit, GRID)
