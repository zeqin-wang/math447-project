"""Kevin's module. Cluster fitting is unsupervised, with training-only decoding."""
from functools import partial
from types import SimpleNamespace

import numpy as np
from sklearn.cluster import KMeans


def predict_classes(estimator, mapping, x):
    return mapping[estimator.predict(x)]


def fit(x_train, y_train, x_val, y_val, config, seed):
    estimator = KMeans(n_clusters=config["k"], n_init=10, max_iter=300, random_state=seed)
    train_clusters = estimator.fit_predict(x_train)
    # np.argmax breaks ties toward class 0. An empty cluster gets the train mode.
    counts = np.zeros((estimator.n_clusters, 2), dtype=int)
    np.add.at(counts, (train_clusters, y_train), 1)
    mapping = counts.argmax(axis=1)
    mapping[counts.sum(axis=1) == 0] = np.bincount(y_train, minlength=2).argmax()
    return SimpleNamespace(predict=partial(predict_classes, estimator, mapping),
                           predict_clusters=estimator.predict,
                           details={"cluster_to_class": mapping.tolist(),
                                    "inertia": float(estimator.inertia_),
                                    "lloyd_iterations": estimator.n_iter_})
