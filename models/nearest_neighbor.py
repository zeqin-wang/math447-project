"""Kevin's module. Brute-force k-nearest neighbors with Euclidean distance."""
import numpy as np


class NearestNeighbor:
    def __init__(self, k):
        self.k = k

    def fit(self, x, y):
        # kNN has no training step. It stores the data and works at prediction time.
        if not 1 <= self.k <= len(x):
            raise ValueError("k must be between 1 and the number of training rows")
        # Double precision keeps the distance of a point to itself close to zero.
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y)
        self.sq_norms = (self.x ** 2).sum(axis=1)
        return self

    def squared_distances(self, queries):
        # ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2, for every query/training pair.
        # The square root is skipped because it does not change the ranking.
        q = np.asarray(queries, dtype=np.float64)
        return (q ** 2).sum(axis=1)[:, None] - 2 * q @ self.x.T + self.sq_norms

    def predict(self, queries):
        distances = self.squared_distances(queries)
        # argpartition puts the k smallest distances first without a full sort.
        nearest = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
        # Labels are 0/1, so the mean vote is the share of neighbors in class 1.
        # An odd k cannot tie. With an even k, a tie goes to class 0.
        return (self.y[nearest].mean(axis=1) > 0.5).astype(int)


def fit(x_train, y_train, x_val, y_val, config, seed):
    # Nothing here is random, so the seed is unused.
    model = NearestNeighbor(config["k"]).fit(x_train, y_train)
    model.details = {"stored_rows": len(x_train)}
    return model
