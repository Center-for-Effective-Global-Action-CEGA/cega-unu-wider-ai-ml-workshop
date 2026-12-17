"""Generates boosting_demo.png: a 1D toy curve fit by gradient boosting with shallow
stumps, shown after 1, 10, and 100 rounds -- each round's prediction is the sum of
every stump so far, and the residual each new stump chases shrinks round by round.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

x = np.sort(rng.uniform(0, 10, 120))
y = np.sin(x) + 0.15 * x + rng.normal(0, 0.2, len(x))
X = x.reshape(-1, 1)
x_grid = np.linspace(0, 10, 300).reshape(-1, 1)

learning_rate = 0.3
n_rounds = 100
pred_train = np.zeros_like(y)
pred_grid = np.zeros(len(x_grid))
snapshots = {}

for round_i in range(1, n_rounds + 1):
    residual = y - pred_train
    stump = DecisionTreeRegressor(max_depth=1, random_state=SEED).fit(X, residual)
    pred_train = pred_train + learning_rate * stump.predict(X)
    pred_grid = pred_grid + learning_rate * stump.predict(x_grid)
    if round_i in (1, 10, 100):
        snapshots[round_i] = pred_grid.copy()

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
for ax, (round_i, curve) in zip(axes, snapshots.items()):
    ax.scatter(x, y, color="grey", s=14, alpha=0.4, zorder=2)
    ax.plot(x_grid.ravel(), curve, color="#2a9d8f", lw=2.2, zorder=3)
    ax.set_title(f"After {round_i} round{'s' if round_i > 1 else ''}", fontsize=11)
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
plt.tight_layout()
plt.savefig("boosting_demo.png", dpi=130)
