"""Tune and evaluate the neural network."""
import sys
from pathlib import Path

# Let Python find evaluation.py in the repository root.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from evaluation import main
from neural import fit

GRID = [{"width": w, "l2": l2} for w in (16, 64, 256) for l2 in (0.01, 0)]

if __name__ == "__main__":
    main("neural-network", fit, GRID)
