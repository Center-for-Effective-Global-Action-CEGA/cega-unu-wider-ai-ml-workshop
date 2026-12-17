"""Generates regression_tree_example.png: a small regression tree, and the
piecewise-constant step function it predicts over a single feature.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# Toy example: years of education vs. log consumption, with three clean "steps"
x = np.sort(rng.uniform(0, 12, 45))
y = np.select([x < 4, x < 8], [1.0, 2.0], default=3.0) + rng.normal(0, 0.15, len(x))

tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=5, random_state=SEED).fit(x.reshape(-1, 1), y)
x_grid = np.linspace(0, 12, 300).reshape(-1, 1)
y_pred = tree.predict(x_grid)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

axes[0].scatter(x, y, color="grey", s=20, zorder=2)
axes[0].plot(x_grid, y_pred, color="#2a9d8f", lw=2.5, zorder=3)
axes[0].set_xlabel("Years of Education)")
axes[0].set_ylabel("log(Consumption)")
axes[0].set_title("Each leaf predicts a constant", fontsize=11)

plot_tree(
    tree, feature_names=["years_education_head"], filled=True, rounded=True,
    impurity=False, precision=1, fontsize=8, ax=axes[1],
)
axes[1].set_title("The tree behind the steps", fontsize=11)

plt.tight_layout()
plt.savefig("regression_tree_example.png", dpi=130)
