"""Tune and evaluate logistic regression."""
import sys
from pathlib import Path

# Let Python find evaluation.py in the repository root.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from evaluation import main
from regression import fit

GRID = [{"C": c} for c in (0.01, 0.1, 1, 10)]

if __name__ == "__main__":
    main("logistic-regression", fit, GRID)
