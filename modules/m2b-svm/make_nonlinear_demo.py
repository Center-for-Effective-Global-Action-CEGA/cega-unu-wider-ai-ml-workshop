"""Generates nonlinear_demo.png: a toy example of data no single straight line can separate."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons

SEED = 42
cmap = ListedColormap(["#2a9d8f", "#e76f51"])
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

X, y = make_moons(n_samples=200, noise=0.15, random_state=SEED)

fig, ax = plt.subplots(figsize=(4.2, 3.2))
ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor="white", s=30)
ax.set_title("Nonlinearly separable data")
ax.set_xlabel("x1")
ax.set_ylabel("x2")
plt.tight_layout()
plt.savefig("nonlinear_demo.png", dpi=130)
