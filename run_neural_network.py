"""Tune and evaluate the neural network."""
from evaluation import main
from models.neural_network import fit

GRID = [{"width": w, "l2": l2} for w in (16, 64, 256) for l2 in (0.01, 0)]

if __name__ == "__main__":
    main("neural_network", fit, GRID)
