"""Kevin's module. Brute-force k-nearest neighbors with Euclidean distance."""
import numpy as np


class NearestNeighbor:
    def __init__(self, k):
        self.k = k

    def fit(self, x, y):
        # Check if k is between 1 and the number of training rows, since kNN has no training step beyond storing the data
        if not 1 <= self.k <= len(x):
            raise ValueError("k must be between 1 and the number of training rows")
        # Store the training data in double precision, along with the squared norm of each training row
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y)
        self.sq_norms = (self.x ** 2).sum(axis=1)
        return self

    def squared_distances(self, queries):
        # Calculate the squared distance between every query/training pair by expanding ||q - x||^2, skipping the square root since the ranking stays the same
        q = np.asarray(queries, dtype=np.float64)
        return (q ** 2).sum(axis=1)[:, None] - 2 * q @ self.x.T + self.sq_norms

    def predict(self, queries):
        distances = self.squared_distances(queries)
        # Find the k nearest training rows of each query without fully sorting the distances
        nearest = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
        # Predict class 1 if more than half of the k neighbors are in class 1, so an even-k tie goes to class 0
        return (self.y[nearest].mean(axis=1) > 0.5).astype(int)


def fit(x_train, y_train, x_val, y_val, config, seed):
    # Store the training data and record the number of stored rows, ignoring the seed since nothing is random
    model = NearestNeighbor(config["k"]).fit(x_train, y_train)
    model.details = {"stored_rows": len(x_train)}
    return model
