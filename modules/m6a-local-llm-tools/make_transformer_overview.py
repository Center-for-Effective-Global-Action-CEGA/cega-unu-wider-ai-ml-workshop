"""Generates transformer_overview.png: two panels illustrating the two ideas in the
"From neural networks to transformers and LLMs" text -- self-attention (left) and
stacked transformer blocks predicting the next token (right). The attention weights
and next-token probabilities are illustrative (hand-set to tell a clear, plausible
story), not pulled from a real model -- the point is the mechanism, not a real score.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"figure.dpi": 110})

TEAL, CORAL, GREY, YELLOW = "#2a9d8f", "#e76f51", "#8d99ae", "#e9c46a"

fig, (ax_attn, ax_stack) = plt.subplots(1, 2, figsize=(13, 5.2))

# ---- Left panel: self-attention ----
tokens = ["The", "household", "owns", "a", "radio"]
query_idx = 2  # "owns"
weights = {0: 0.05, 1: 0.35, 3: 0.05, 4: 0.45}  # attention from "owns" to each other token

xs = np.arange(len(tokens)).astype(float)
y0 = 0.0

for i, tok in enumerate(tokens):
    color = CORAL if i == query_idx else TEAL
    ax_attn.add_patch(FancyBboxPatch(
        (xs[i] - 0.33, y0 - 0.22), 0.66, 0.44,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=color, edgecolor="white", lw=1.2, zorder=3,
    ))
    ax_attn.text(xs[i], y0, tok, ha="center", va="center", fontsize=10.5, color="white", zorder=4)

for i, w in weights.items():
    x0, x1 = xs[query_idx], xs[i]
    height = 0.55 + 0.45 * abs(x1 - x0) / (len(tokens) - 1)
    t = np.linspace(0, 1, 60)
    cx = (x0 + x1) / 2
    xs_arc = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    ys_arc = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * (y0 + height) + t ** 2 * y0
    ax_attn.plot(xs_arc, ys_arc, color="#264653", lw=0.6 + 5 * w, alpha=0.35 + 0.55 * w, zorder=2)
    ax_attn.text(cx, y0 + height + 0.06, f"{w:.2f}", ha="center", fontsize=8.5, color="#264653")

ax_attn.set_xlim(-0.8, len(tokens) - 0.2)
ax_attn.set_ylim(-0.5, 1.9)
ax_attn.set_title("Self-attention: \"owns\" weighing every other token", fontsize=11.5)
ax_attn.axis("off")

# ---- Right panel: stacked transformer blocks -> next-token probabilities ----
box_w, box_h = 2.2, 0.55
n_blocks = 4
block_xs = 0.0
block_ys = np.arange(n_blocks) * (box_h + 0.25) + 0.3

for i, by in enumerate(block_ys):
    ax_stack.add_patch(FancyBboxPatch(
        (block_xs - box_w / 2, by), box_w, box_h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=TEAL, edgecolor="white", lw=1.2, zorder=3,
    ))
    ax_stack.text(block_xs, by + box_h / 2, "Transformer block", ha="center", va="center",
                  fontsize=9.5, color="white", zorder=4)

ax_stack.annotate("", xy=(block_xs + box_w / 2 + 0.75, block_ys[0] + box_h / 2),
                   xytext=(block_xs + box_w / 2 + 0.15, block_ys[0] + box_h / 2),
                   arrowprops=dict(arrowstyle="-"), zorder=2)
ax_stack.text(block_xs + box_w / 2 + 0.85, block_ys[0] + box_h / 2, f"repeated\n$\\times N$",
              ha="left", va="center", fontsize=9, color="#264653")

# input tokens at the bottom (box widths sized to each token's text length)
input_y = block_ys[0] - 0.55
widths = [0.11 * len(tok) + 0.14 for tok in tokens]
gap = 0.07
total_w = sum(widths) + gap * (len(tokens) - 1)
cursor = block_xs - total_w / 2
for tok, w in zip(tokens, widths):
    tx = cursor + w / 2
    ax_stack.add_patch(FancyBboxPatch(
        (cursor, input_y - 0.16), w, 0.32,
        boxstyle="round,pad=0.01,rounding_size=0.05",
        facecolor=GREY, edgecolor="white", lw=1.0, zorder=3,
    ))
    ax_stack.text(tx, input_y, tok, ha="center", va="center", fontsize=7.5, color="white", zorder=4)
    cursor += w + gap
ax_stack.add_patch(FancyArrowPatch((block_xs, input_y + 0.2), (block_xs, block_ys[0] - 0.03),
                                   color="#264653", arrowstyle="-|>", mutation_scale=14, lw=1.3, zorder=2))

# next-token probability bars at the top
top_y = block_ys[-1] + box_h + 0.35
ax_stack.add_patch(FancyArrowPatch((block_xs, top_y - 0.28), (block_xs, top_y - 0.02),
                                   color="#264653", arrowstyle="-|>", mutation_scale=14, lw=1.3, zorder=2))
ax_stack.text(block_xs, top_y + 0.02, "next-token probabilities", ha="center", fontsize=9.5, color="#264653")

candidates = ["radio", "motorbike", "bicycle", "(other)"]
probs = [0.52, 0.23, 0.15, 0.10]
bar_base_y = top_y + 0.35
for i, (cand, p) in enumerate(zip(candidates, probs)):
    by = bar_base_y + i * 0.3
    color = CORAL if i == 0 else GREY
    ax_stack.barh(by, p * 2.2, height=0.22, left=block_xs - 1.1, color=color, zorder=3)
    ax_stack.text(block_xs - 1.15, by, cand, ha="right", va="center", fontsize=8.5)
    ax_stack.text(block_xs - 1.1 + p * 2.2 + 0.05, by, f"{p:.0%}", ha="left", va="center", fontsize=8)

ax_stack.set_xlim(-2.6, 2.6)
ax_stack.set_ylim(input_y - 0.5, bar_base_y + len(candidates) * 0.3 + 0.2)
ax_stack.set_title("Stacked blocks predict the next token", fontsize=11.5)
ax_stack.axis("off")

plt.tight_layout()
plt.savefig("transformer_overview.png", dpi=130)
