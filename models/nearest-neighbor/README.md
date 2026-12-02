# k-Nearest Neighbors (kNN)

This folder holds our kNN classifier for the people vs large carnivores problem. This page explains what the model does, how the code is laid out, what we measured, and how to rerun everything. Every number below comes from an actual run of the code in this folder.

## 1. The problem

- **Task:** look at an image and say whether it shows a person (label `1`) or a large carnivore (label `0`: bear, leopard, lion, tiger, wolf).
- **Data:** a 10-class subset of CIFAR-100. Each image is already turned into a vector of **d = 512** numbers (a standardized ResNet-18 embedding), so the classifier never sees pixels.
- **Splits:**

| Split | Rows | Use |
| --- | --- | --- |
| Train | 3,998 | the points kNN stores |
| Validation | 999 | choose k |
| Test | 1,000 | final score, opened only after k is fixed |

- **Goal:** pick the k with the best validation score, then report accuracy on the test set. The score used during tuning is balanced accuracy (the two classes are almost evenly split, so it is nearly the same as plain accuracy).

## 2. How kNN works

kNN does not learn any weights. It simply remembers the training set. To classify a new image $x$:

1. **Measure distance** from $x$ to every training vector, using ordinary Euclidean distance $\|x - x_i\|$.
2. **Pick the k closest** training vectors (the "neighbors").
3. **Vote:** predict the label that most of those k neighbors have.

The idea is "things that look alike are alike". Here "look alike" means "close in the 512-dimensional embedding space".

**Ties.** With two classes and an odd k, a vote can never tie. We only try odd values of k. If someone does use an even k, the code predicts class `0` (carnivore) on a tie, because it predicts class `1` only when strictly more than half of the neighbors are class `1`.

**Choosing k.** A small k follows the training data very closely (low bias, high variance). A large k averages over many points and becomes too smooth (high bias). We try k from 1 up to 3,997 (the whole training set), score each on the validation set, and keep the best. The shared pipeline in `evaluation.py` does this and saves the choice before the test labels are read.

**Speed trick.** Computing 4,000 distances per query one by one would be slow in Python, so the code uses the identity

$$\|q - x\|^2 = \|q\|^2 - 2\,q\cdot x + \|x\|^2$$

which turns all query/training distances into one matrix multiplication. The square root is skipped because it never changes which points are closest.

## 3. How the code is organized

| File | What it does |
| --- | --- |
| `knn.py` | The model. `NearestNeighbor.fit` stores the training data (and each row's squared norm). `squared_distances` builds the query-by-training distance matrix. `predict` picks the k smallest distances per query with `np.argpartition` and takes the majority vote. `fit(...)` at the bottom is the wrapper the shared pipeline calls. |
| `run.py` | Runs the shared tuning/evaluation pipeline (`evaluation.main`) over the grid of k values, then draws `error-vs-k.png` and `voronoi.png`. |
| `plots.py` | Draws the extra figures: confusion matrix, runtime scaling, learning curve and dimension effect. Also saves the plotted numbers to `plots/plot-data.json`. Needs `run.py` to have been run first (it reads the selected k). |
| `plots/` | All figures. |

Results (selected k, validation and test scores, timings) are written by `run.py` to `results/nearest-neighbor/` at the repository root.

## 4. Results

**Chosen k = 3.** Python 3.12, 4 threads, Apple Silicon.

| Measure | Value |
| --- | --- |
| Training balanced accuracy | 98.2% |
| Validation balanced accuracy | 96.5% (error 3.5%) |
| **Test accuracy** | **97.2%** (972 of 1,000 correct) |
| "Fit" time | about 0.7 ms (it only stores the data) |
| Predict time, 1,000 test images | about 14 ms |

kNN is deterministic, so the three seeds the pipeline runs give identical scores.

### Error as k grows

![Error vs k](plots/error-vs-k.png)

Training error is 0 at k = 1 (every point is its own nearest neighbor) and rises with k. Validation error is lowest at k = 3 and 5 (3.5%), and becomes worse again as k grows: at k = 1,001 it is 20%, and at k = 3,997 the model always predicts the majority class (50% error). So a small k is the sweet spot, and the validation curve is fairly flat (3.5% to 5.9%) for k up to 251.

### What the decision regions look like

![Voronoi regions](plots/voronoi.png)

A 2D picture (PCA of the embeddings, 40 points) of how kNN carves up space. For k = 1 each training point owns a Voronoi cell and the cell takes its label. For k = 3 the cells are cut by which 3 points are closest, so the boundary is smoother. This picture is only an illustration, since the real model works in 512 dimensions.

### Where the test mistakes are

![Confusion matrix](plots/confusion-matrix.png)

Of 1,000 test images, 17 carnivores were called people and 11 people were called carnivores. Both classes are recognized about equally well (96.6% and 97.8%), so the model is not favoring one class.

### Learning curve

![Learning curve](plots/learning-curve.png)

Validation error falls steadily as we give kNN more training points (for k = 3, from about 9% at 50 points to 3.5% at 3,998), and it has not flattened yet, so more data would likely help. With very little data a large k (15) is much worse and noisier, because the neighbors reach far across the space.

### Runtime

![Runtime scaling](plots/runtime-scaling.png)

Prediction time for 1,000 queries grows about linearly in the number of training rows n: going from n = 4,000 to 32,000 (8 times more) took 14 ms to 109 ms (about 8 times more). Larger n values repeat the training rows, which is fine for timing because the running time does not depend on the values. Picking the k smallest distances takes time roughly independent of d, while building the distance matrix grows with d, as expected from $O(qnd)$ work for $q$ queries.

### The effect of dimension

![Dimension effect](plots/dimension-effect.png)

We keep only d randomly chosen features. Error drops from 37% (2 features) to 3.5% (all 512), so the embeddings carry a lot of useful signal spread over many features. The right panel shows distance concentration: in 2 dimensions the nearest point is about 1% as far as a typical point, in 512 dimensions it is 64% as far. Neighbors are less "special" in high dimension, which is the curse of dimensionality (see the report). kNN still works well here, which suggests the embeddings behave as if they live on a much lower-dimensional structure than 512.

## 5. How to run it

From the repository root (Python 3.12 and `requirements-lock.txt` installed):

```sh
# tune k on the validation set and evaluate on the test set, then draw the two original plots
python models/nearest-neighbor/run.py

# tune only (does not read test labels)
python models/nearest-neighbor/run.py --validation-only

# draw the extra plots (needs results/nearest-neighbor/selected.json from run.py, and a full run for the confusion matrix)
python models/nearest-neighbor/plots.py
```

The whole thing takes about 15 seconds for `run.py` and about 10 seconds for `plots.py`. Timings in the runtime plot vary by a few percent between runs. Plots with random subsets use a fixed seed (447).

## 6. Theory pointers

The report (`knn-report.docx`) connects this model to Chapter 19 of the course textbook: the 1-NN error bound of twice the Bayes error (Theorem 19.3), the generalization to k-NN (Theorem 19.5), the exponential sample size needed in high dimension (Theorem 19.4), and the $\Theta(dm)$ prediction cost (Section 19.3). The textbook writes the number of training examples as $m$. This README and the code call it $n$.
