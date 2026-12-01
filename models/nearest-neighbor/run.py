"""Tune and evaluate k-nearest neighbors."""
import sys
from pathlib import Path

# Let Python find evaluation.py in the repository root.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from evaluation import main
from knn import fit

# Odd k only, so a two-class vote cannot tie.
GRID = [{"k": k} for k in (1, 3, 5, 9, 15, 25, 51)]

if __name__ == "__main__":
    main("nearest-neighbor", fit, GRID)
