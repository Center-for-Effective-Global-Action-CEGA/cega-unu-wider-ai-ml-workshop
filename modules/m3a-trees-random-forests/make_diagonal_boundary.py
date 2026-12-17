"""Generates diagonal_boundary.png: a tree approximates a diagonal boundary with a
staircase of axis-aligned rectangles, never the diagonal line itself.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.tree import DecisionTreeClassifier

SEED = 42
rng = np.random.default_rng(SEED)
cmap = ListedColormap(["#2a9d8f", "#e76f51"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

n = 400
X = rng.uniform(-3, 3, size=(n, 2))
y = (X[:, 1] > X[:, 0]).astype(int)

clf = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(X, y)

fig, ax = plt.subplots(figsize=(4.6, 4.2))
DecisionBoundaryDisplay.from_estimator(
    clf, X, response_method="predict", cmap=cmap, alpha=0.25, ax=ax, grid_resolution=300
)
ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor="white", s=22)
ax.plot([-3, 3], [-3, 3], "k--", linewidth=1.3, label="true boundary")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("A staircase of rectangles\napproximates the diagonal", fontsize=11)
ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("diagonal_boundary.png", dpi=130)
