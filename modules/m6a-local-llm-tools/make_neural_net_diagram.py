"""Generates neural_net_diagram.png: a small fully-connected feedforward network
(4 inputs -> 5 -> 5 hidden -> 1 output), with one neuron's computation annotated
to tie the diagram directly to the z = w^Tx + b, h = sigma(z) text above it.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

plt.rcParams.update({"figure.dpi": 110})

LAYER_SIZES = [4, 5, 5, 1]
LAYER_NAMES = ["Input layer\n(features)", "Hidden layer 1", "Hidden layer 2", "Output layer\n(prediction)"]
LAYER_X = [0, 2.2, 4.4, 6.6]
NODE_RADIUS = 0.22
INPUT_LABELS = ["household\nsize", "years\neducation", "owns\nradio", "distance to\nmarket"]

INPUT_COLOR = "#8d99ae"
HIDDEN_COLOR = "#2a9d8f"
OUTPUT_COLOR = "#e76f51"
EDGE_COLOR = "#cdd3dd"


def layer_y_positions(n):
    span = (max(LAYER_SIZES) - 1) * 0.9
    if n == 1:
        return [0.0]
    step = span / (n - 1)
    start = -step * (n - 1) / 2
    return [start + i * step for i in range(n)]


fig, ax = plt.subplots(figsize=(10, 6))

positions = [layer_y_positions(n) for n in LAYER_SIZES]

# Edges first, so nodes draw on top
for li in range(len(LAYER_SIZES) - 1):
    for y0 in positions[li]:
        for y1 in positions[li + 1]:
            ax.add_patch(FancyArrowPatch(
                (LAYER_X[li] + NODE_RADIUS, y0), (LAYER_X[li + 1] - NODE_RADIUS, y1),
                color=EDGE_COLOR, lw=0.8, zorder=1, arrowstyle="-",
            ))

node_colors = [INPUT_COLOR, HIDDEN_COLOR, HIDDEN_COLOR, OUTPUT_COLOR]
for li, (x, ys, color) in enumerate(zip(LAYER_X, positions, node_colors)):
    for y in ys:
        ax.add_patch(Circle((x, y), NODE_RADIUS, facecolor=color, edgecolor="white", lw=1.2, zorder=2))
    ax.text(x, max(positions[0]) + 0.75, LAYER_NAMES[li], ha="center", va="bottom", fontsize=11)

for y, label in zip(positions[0], INPUT_LABELS):
    ax.text(LAYER_X[0] - 0.4, y, label, ha="right", va="center", fontsize=8.5)

ax.text(LAYER_X[-1] + 0.4, positions[-1][0], "log\nconsumption", ha="left", va="center", fontsize=8.5)

# Annotate one hidden neuron with its computation
annotate_x, annotate_y = LAYER_X[1], positions[1][1]
ax.annotate(
    r"$z = w^\top x + b$" + "\n" + r"$h = \mathrm{ReLU}(z)$",
    xy=(annotate_x, annotate_y), xycoords="data",
    xytext=(annotate_x - 0.3, annotate_y - 2.3), textcoords="data",
    fontsize=10.5, ha="center", color="#264653",
    arrowprops=dict(arrowstyle="->", color="#264653", lw=1.2, connectionstyle="arc3,rad=0.2"),
)

ax.set_xlim(-1.6, 7.6)
ax.set_ylim(-3.2, 2.6)
ax.axis("off")
plt.tight_layout()
plt.savefig("neural_net_diagram.png", dpi=130)
