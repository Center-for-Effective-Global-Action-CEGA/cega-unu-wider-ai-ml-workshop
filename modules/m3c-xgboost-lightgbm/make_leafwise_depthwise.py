"""Generates leafwise_depthwise.png: the same 8-leaf budget grown two different ways.
`max_depth=3` forces every leaf at a given depth to split before going deeper
(depth-wise, XGBoost's default); `max_leaf_nodes=8` instead splits whichever single
leaf reduces error the most at each step, regardless of depth (leaf-wise/best-first,
LightGBM's default) -- which is why its tree below ends up lopsided.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 110})

n = 600
X = rng.uniform(0, 10, size=(n, 2))
y = (
    2.0 * (X[:, 0] > 6)
    + 1.2 * (X[:, 1] > 7) * (X[:, 0] > 6)
    + 0.6 * np.sin(X[:, 0])
    + rng.normal(0, 0.15, n)
)
feature_names = ["x1", "x2"]

depthwise = DecisionTreeRegressor(max_depth=3, random_state=SEED).fit(X, y)
leafwise = DecisionTreeRegressor(max_leaf_nodes=8, random_state=SEED).fit(X, y)

fig, axes = plt.subplots(2, 1, figsize=(13, 13))
plot_tree(
    depthwise, feature_names=feature_names, filled=True, rounded=True,
    impurity=False, precision=1, fontsize=8, ax=axes[0],
)
axes[0].set_title(f"Depth-wise (max_depth=3): {depthwise.get_n_leaves()} leaves, balanced", fontsize=12)

plot_tree(
    leafwise, feature_names=feature_names, filled=True, rounded=True,
    impurity=False, precision=1, fontsize=8, ax=axes[1],
)
axes[1].set_title(f"Leaf-wise (max_leaf_nodes=8): {leafwise.get_n_leaves()} leaves, lopsided", fontsize=12)

plt.tight_layout()
plt.savefig("leafwise_depthwise.png", dpi=130)
