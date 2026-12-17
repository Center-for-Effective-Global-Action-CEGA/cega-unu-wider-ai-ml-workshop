"""Generates boundary_comparison.png: a tree's axis-aligned/staircase decision boundary,
paired with the exact tree that drew it. The true region is an "L-shaped" notch -- no
single straight line (diagonal or otherwise) separates it, the same kind of shape that
needed a kernel transform for SVM -- but it falls out of two plain yes/no questions here.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 42
rng = np.random.default_rng(SEED)
cmap = ListedColormap(["#2a9d8f", "#e76f51"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# An L-shaped (non-diagonal, non-linear) region: class 1 only in a rectangular notch.
n = 300
X = rng.uniform(0, 7, size=(n, 2))
y = ((X[:, 0] > 3) & (X[:, 1] <= 2.5)).astype(int)

clf = DecisionTreeClassifier(max_depth=2, random_state=SEED).fit(X, y)

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
DecisionBoundaryDisplay.from_estimator(
    clf, X, response_method="predict", cmap=cmap, alpha=0.25, ax=axes[0], grid_resolution=300
)
axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor="white", s=25)
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("Boundary: two axis-aligned splits", fontsize=10)

plot_tree(
    clf, feature_names=["x1", "x2"], class_names=["class 0", "class 1"],
    filled=True, rounded=True, impurity=False, precision=1, fontsize=8, ax=axes[1],
)
axes[1].set_title("The tree that drew it", fontsize=10)

plt.tight_layout()
plt.savefig("boundary_comparison.png", dpi=130)
