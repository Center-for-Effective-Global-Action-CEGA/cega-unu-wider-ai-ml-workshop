"""Generates margin_demo.png: hard margin (brittle) vs. soft margin (robust).

A single point from one class planted close to the other class's cluster forces
a hard margin (large C) to collapse down to a thin gap around that point. Letting
it violate the margin (small C) recovers a much wider, more representative margin.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.svm import SVC

SEED = 7
rng = np.random.default_rng(SEED)
cmap = ListedColormap(["#2a9d8f", "#e76f51"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

class0 = rng.normal(loc=[-2, -2], scale=0.6, size=(14, 2))
class1 = rng.normal(loc=[2, 2], scale=0.6, size=(14, 2))
outlier = np.array([[0.3, 0.1]])
class0 = np.vstack([class0, outlier])

X = np.vstack([class0, class1])
y = np.array([0] * len(class0) + [1] * len(class1))

x_grid, y_grid = np.meshgrid(
    np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 300),
    np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 300),
)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharex=True, sharey=True)

for ax, C, title in zip(axes, [1000, 0.1], ["Hard margin: brittle", "Soft margin: robust"]):
    clf = SVC(kernel="linear", C=C).fit(X, y)
    decision = clf.decision_function(np.c_[x_grid.ravel(), y_grid.ravel()]).reshape(x_grid.shape)
    margin_width = 2 / np.linalg.norm(clf.coef_[0])

    ax.contour(
        x_grid, y_grid, decision, levels=[-1, 0, 1],
        colors="black", linestyles=["--", "-", "--"], linewidths=1.1,
    )
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor="white", s=35, zorder=3)
    ax.scatter(
        outlier[:, 0], outlier[:, 1],
        facecolor="none", edgecolor="#e63946", s=160, linewidth=1.8, zorder=4,
    )
    ax.set_title(f"{title}\nmargin width ≈ {margin_width:.2f}", fontsize=10)
    ax.set_xlabel("x1")

axes[0].set_ylabel("x2")
plt.tight_layout()
plt.savefig("margin_demo.png", dpi=130)
