"""Kevin's module. The k-NN rule written step by step after Section 19.1 of the textbook."""
import numpy as np


class NearestNeighbor:
    def __init__(self, k):
        self.k = k

    # Define the metric (rho) to be the Euclidean distance
    def metric(self, x, x_i):
        return np.sqrt(np.sum((x - x_i) ** 2))

    # Memorize the training examples by storing them
    def training(self, x, y):
        self.sample_x = np.asarray(x, dtype=np.float64)
        self.sample_y = np.asarray(y, dtype=np.float64)
        self.m = len(self.sample_x)
        return self

    # Classify a new point x by the majority label among its k nearest neighbors
    def hypothesis(self, x):
        # Store the distance from x to every training point
        distances = []
        for i in range(self.m):
            distances.append(self.metric(x, self.sample_x[i]))
        distances = np.array(distances)

        # Reorder the indices (pi) to sort the distances in ascending order
        reordering = np.argsort(distances, kind="stable")

        # Collect the labels of the k closest training points
        nearest_labels = self.sample_y[reordering[:self.k]]

        # Count the number of human (1) and carnivore (0) labels, and return the majority
        human_labels = np.sum(nearest_labels == 1)
        carnivore_labels = np.sum(nearest_labels == 0)
        return int(human_labels > carnivore_labels)

    # Classify a set of new points
    def classify(self, points):
        labels = []
        for x in points:
            labels.append(self.hypothesis(x))
        return np.array(labels)
