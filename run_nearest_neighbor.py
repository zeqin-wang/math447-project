"""Tune and evaluate k-nearest neighbors."""
from evaluation import main
from models.nearest_neighbor import fit

# Odd k only, so a two-class vote cannot tie.
GRID = [{"k": k} for k in (1, 3, 5, 9, 15, 25, 51)]

if __name__ == "__main__":
    main("nearest_neighbor", fit, GRID)
