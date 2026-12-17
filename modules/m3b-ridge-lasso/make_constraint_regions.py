"""Generates constraint_regions.png: the classic "why L1 induces sparsity, L2 doesn't"
diagram. Elliptical contours are the squared-error loss around the unconstrained OLS
estimate; the diamond (L1 ball) and circle (L2 ball) are the penalty's constraint
region. Both solutions below come from the actual soft-thresholding / ridge-shrinkage
closed form for a diagonal (uncorrelated-feature) quadratic loss -- not hand-drawn --
so the tangency points are exactly where each penalty would really land.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# Diagonal quadratic loss a1*(b1-x1)^2 + a2*(b2-x2)^2 -- as if two uncorrelated features
# with different precision, centered at the unconstrained OLS estimate (x1, x2).
a1, a2 = 1.0, 4.0
x1, x2 = 2.0, 0.2

# Closed-form solutions for a single shared penalty strength `lam`, chosen so Lasso's
# soft-threshold kills coordinate 2 (the "cheap to zero out" one: a2 * x2 < a1 * x1)
# while Ridge, which only ever shrinks, never does.
lam = 2.8
lasso = np.array([
    np.sign(x1) * max(abs(x1) - lam / (2 * a1), 0),
    np.sign(x2) * max(abs(x2) - lam / (2 * a2), 0),
])
ridge = np.array([x1 * a1 / (a1 + lam), x2 * a2 / (a2 + lam)])
t = np.abs(lasso).sum()          # L1 ball radius implied by the Lasso solution
r = np.linalg.norm(ridge)        # L2 ball radius implied by the Ridge solution

grid = np.linspace(-1.1, 2.3, 400)
gx, gy = np.meshgrid(grid, grid)
loss = a1 * (gx - x1) ** 2 + a2 * (gy - x2) ** 2

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharex=True, sharey=True)

panels = [
    (axes[0], "Lasso ($\\ell_1$ ball): a diamond", lasso, t, "diamond"),
    (axes[1], "Ridge ($\\ell_2$ ball): a circle", ridge, r, "circle"),
]
for ax, title, solution, radius, shape in panels:
    ax.contour(gx, gy, loss, levels=12, colors="#8d99ae", linewidths=0.9)
    if shape == "diamond":
        diamond = np.array([[radius, 0], [0, radius], [-radius, 0], [0, -radius], [radius, 0]])
        ax.fill(diamond[:, 0], diamond[:, 1], color="#2a9d8f", alpha=0.25)
        ax.plot(diamond[:, 0], diamond[:, 1], color="#2a9d8f", lw=1.6)
    else:
        theta = np.linspace(0, 2 * np.pi, 200)
        ax.fill(radius * np.cos(theta), radius * np.sin(theta), color="#2a9d8f", alpha=0.25)
        ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="#2a9d8f", lw=1.6)

    ax.scatter(*[x1, x2], marker="*", s=180, color="#e76f51", zorder=5, label="Unconstrained OLS estimate")
    ax.scatter(*solution, s=70, color="#264653", zorder=5, label="Penalized solution")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(r"$\beta_1$")

axes[1].annotate(
    "touches off-axis:\nboth coefficients survive",
    xy=tuple(ridge), xytext=(1.0, -0.75),
    fontsize=8.5, color="#264653", ha="center",
    arrowprops=dict(arrowstyle="->", color="#264653", lw=1),
)
axes[0].annotate(
    "touches at a corner:\n$\\beta_2$ = 0 exactly",
    xy=tuple(lasso), xytext=(0.0, -0.75),
    fontsize=8.5, color="#264653", ha="center",
    arrowprops=dict(arrowstyle="->", color="#264653", lw=1),
)
axes[0].set_ylabel(r"$\beta_2$")
axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig("constraint_regions.png", dpi=130)
