"""Jinseong's module. L2-regularized logistic regression on shared features."""
from sklearn.linear_model import LogisticRegression


def fit(x_train, y_train, x_val, y_val, config, seed):
    # Weak regularization on correlated pixels can need more than 1,000 steps.
    estimator = LogisticRegression(C=config["C"], solver="lbfgs", max_iter=2500)
    estimator.fit(x_train, y_train)
    estimator.details = {"lbfgs_iterations": int(estimator.n_iter_[0]), "max_iter": estimator.max_iter}
    return estimator
