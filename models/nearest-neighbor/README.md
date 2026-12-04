# k-Nearest Neighbors

*Referenced from Understanding Machine Learning (Shalev-Shwartz and Ben-David), Chapter 19.*

k-NN classifies a new point by looking at the training points closest to it. The idea is that points that are close together usually have the same label.

## How it works

The algorithm first memorizes the training sample $S = (x_1, y_1), \ldots, (x_m, y_m)$. There is no other training step.

To classify a new point $x$:

1. **Find the distances.** Compute the distance from $x$ to every training point $x_i$, using the Euclidean distance

   $$\rho(x, x_i) = \sqrt{\sum_{j=1}^{d} (x_j - x_{i,j})^2}$$

2. **Reorder the training points** from closest to farthest. The book calls this reordering $\pi$, so $x_{\pi_1(x)}$ is the closest point, $x_{\pi_2(x)}$ the second closest, and so on.
3. **Take the majority label** among the $k$ closest points, $y_{\pi_1(x)}, \ldots, y_{\pi_k(x)}$.

## The setup

- Each image is a vector of $d = 512$ features.
- Labels are `0` for large carnivores and `1` for people.
- There are $m = 3{,}998$ training points.
- $k$ is chosen on the validation set by `run.py`.

## Where each step is in `knn.py`

| Step | Code |
| --- | --- |
| Distance $\rho(x, x_i)$ | `metric(x, x_i)` |
| Memorize $S$ | `training(x, y)` |
| Distances, reordering $\pi$ and majority vote | `hypothesis(x)` |
| Classify many points | `classify(points)` |
