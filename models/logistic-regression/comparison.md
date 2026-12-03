# L1 and L2 logistic regression

We trained both classifiers on the same 3,998 CIFAR-100 images using 512 standardized ResNet-18 features, the liblinear solver and seed 17. For each penalty, we selected C by balanced accuracy on 999 validation images, then evaluated the selected model on the same 1,000 test images.

For standardized features with weights $w_j$, L1 penalizes $\sum_j |w_j|$ and L2 penalizes $\tfrac12\sum_j w_j^2$. L1 charges the same penalty for each unit increase in the absolute value of any feature weight. A feature earns a nonzero weight only when its contribution to reducing logistic loss justifies that cost given the other features. L2 uses squared weights, so doubling a weight quadruples its penalty. This discourages large weights while allowing many features to make small contributions.

Within each fit, C stays fixed and all 512 weights are learned together. For example, reducing C from 0.1 to 0.01 increases the penalty relative to the training loss tenfold.

![Validation balanced accuracy and the number of nonzero feature weights across four regularization settings](regularization.png)

L1 reached its highest validation balanced accuracy (97.3%) at C = 0.1, with 111 nonzero weights. Stronger regularization (C = 0.01) left only 36 weights and reduced accuracy to 95.1%. Increasing C beyond 0.1 retained more features while validation accuracy declined. L2 kept all 512 weights at every setting and reached its highest validation balanced accuracy (97.1%) at C = 0.01.

| Penalty | Selected C | Nonzero weights | Test accuracy |
|---|---:|---:|---:|
| L1 | 0.1 | 111 / 512 | 989 / 1,000 (98.9%) |
| L2 | 0.01 | 512 / 512 | 984 / 1,000 (98.4%) |

L1 assigned zero weight to 401 features. With 21.7% of coefficients active, it correctly classified five more test images than L2. These results show that a sparse classifier achieved comparable accuracy on this split. Both classifiers still received the full 512-feature embedding.

From the repository root, run `python models/logistic-regression/run_comparison.py` to regenerate the figure and print test results. Add `--validation-only` to generate the figure using only training and validation data.
