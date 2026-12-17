"""Generates tree_instability.png: two shallow trees fit on two bootstrap resamples
of the same (small) sample diverge in which feature and threshold they split on first.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree

SEED = 42
rng = np.random.default_rng(SEED)
plt.rcParams.update({"figure.dpi": 110})

# Regenerate the same synthetic household survey used in the module (subset of columns)
n = 1500
feature_noise = 0.5
wealth = rng.normal(0, 1, n)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


households = pd.DataFrame({
    "household_size": np.clip(np.round(5 - 0.8 * wealth + rng.normal(0, 1.5 * feature_noise, n)), 1, 12),
    "years_education_head": np.clip(np.round(6 + 3 * wealth + rng.normal(0, 2.5 * feature_noise, n)), 0, 16),
    "assets_owned": np.clip(np.round(3 + 2 * wealth + rng.normal(0, 1.5 * feature_noise, n)), 0, 10),
    "distance_to_market_km": np.clip(12 - 3 * wealth + rng.normal(0, 5 * feature_noise, n), 0.5, None),
    "monthly_income": np.clip(40000 + 20000 * wealth + rng.normal(0, 15000 * feature_noise, n), 5000, None),
    "has_electricity": (rng.random(n) < sigmoid(1.5 * wealth - 0.3)).astype(int),
})

households["log_consumption"] = (
    0.8
    + 0.4 * wealth
    + 0.35 * ((households["has_electricity"] == 1) & (households["distance_to_market_km"] < 10))
    + 0.30 * (households["years_education_head"] >= 12)
    - 0.12 * np.maximum(households["household_size"] - 6, 0)
    + rng.normal(0, 0.25, n)
)

feature_cols = [
    "household_size", "years_education_head", "assets_owned",
    "distance_to_market_km", "monthly_income", "has_electricity",
]
X = households[feature_cols]
y = households["log_consumption"]

# A modest subsample makes bootstrap resampling actually move the splits around --
# with the full 1500 rows, the dominant feature wins the root split almost every time.
sample_idx = rng.choice(len(X), size=120, replace=False)
X_small = X.iloc[sample_idx].reset_index(drop=True)
y_small = y.iloc[sample_idx].reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, seed in zip(axes, [1, 2]):
    boot_idx = np.random.default_rng(seed).choice(len(X_small), size=len(X_small), replace=True)
    tree = DecisionTreeRegressor(max_depth=2, random_state=SEED).fit(
        X_small.iloc[boot_idx], y_small.iloc[boot_idx]
    )
    plot_tree(
        tree, feature_names=feature_cols, filled=True, rounded=True,
        impurity=False, precision=1, fontsize=8, ax=ax,
    )
    ax.set_title(f"Tree fit on bootstrap resample {seed}", fontsize=11)

plt.tight_layout()
plt.savefig("tree_instability.png", dpi=130)
