"""Draws the Concealer architecture figure (Figure 3.2 of the thesis) into figures/paper/."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "paper")
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(-1, 22); ax.set_ylim(-3.8, 9.2); ax.axis("off")

C_IN, C_ENC, C_BR, C_DEC, C_OUT, C_GATE = "#e8eef7", "#cfe0f3", "#f3e3c2", "#d4ecd5", "#f7d9d9", "#ead7f2"

def box(x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=color, ec="#333333", lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(p, q, style="-|>", rad=0.0, color="#333333", lw=1.1, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

# encoder row (top), decoder row (bottom)
box(0.2, 6.4, 2.0, 1.6, "Input image\nx\n512×512×3", C_IN)
box(3.0, 6.4, 2.6, 1.6, "Down block 1\n3 conv + GroupNorm\nLeakyReLU, 32 ch", C_ENC, 8)
box(6.4, 6.4, 2.6, 1.6, "Down block 2\n64 ch", C_ENC, 8)
box(9.8, 6.4, 2.6, 1.6, "Down block 3\n128 ch", C_ENC, 8)
box(13.2, 6.4, 3.6, 1.6, "Dilated bridge\nrates 2, 4, 8, 16", C_BR, 8)
box(13.2, 3.4, 2.6, 1.6, "Up block 3\n128 ch", C_DEC, 8)
box(9.8, 3.4, 2.6, 1.6, "Up block 2\n64 ch", C_DEC, 8)
box(6.4, 3.4, 2.6, 1.6, "Up block 1\n32 ch", C_DEC, 8)
box(3.0, 3.4, 2.6, 1.6, "Output conv\n3 channels", C_DEC, 8)

for a, b in (((2.2, 7.2), (3.0, 7.2)), ((5.6, 7.2), (6.4, 7.2)), ((9.0, 7.2), (9.8, 7.2)), ((12.4, 7.2), (13.2, 7.2))):
    arrow(a, b)
arrow((15.0, 6.4), (14.5, 5.0))            # bridge -> up3
arrow((13.2, 4.2), (12.4, 4.2))
arrow((9.8, 4.2), (9.0, 4.2))
arrow((6.4, 4.2), (5.6, 4.2))
# skip connections
arrow((11.1, 6.4), (14.0, 5.0), rad=-0.25, color="#7a7a7a", ls="--")
arrow((7.7, 6.4), (11.0, 5.0), rad=-0.25, color="#7a7a7a", ls="--")
arrow((4.3, 6.4), (7.7, 5.0), rad=-0.25, color="#7a7a7a", ls="--")
ax.text(8.3, 5.75, "skip connections", fontsize=8, color="#555555", ha="center")

# output chain (bottom)
box(0.2, 0.5, 3.0, 1.6, "tanh(·) × ε\nε = 0.1\nperturbation G(x)", C_OUT, 8)
box(4.4, 0.5, 3.2, 1.6, "× forgery mask M\n(elementwise)", C_GATE, 9)
box(8.8, 0.5, 3.2, 1.6, "+ x, then clip to [0, 1]", C_OUT, 9)
box(13.2, 0.5, 3.4, 1.6, "Attacked image\nx_att = x + M ⊙ G(x)", C_IN, 9)
arrow((4.3, 3.4), (1.7, 2.1), rad=0.2)
arrow((3.2, 1.3), (4.4, 1.3)); arrow((7.6, 1.3), (8.8, 1.3)); arrow((12.0, 1.3), (13.2, 1.3))
# mask input (from below) and image bypass (routed along the bottom, no crossings)
box(4.9, -2.5, 2.2, 0.9, "Forgery mask M", C_GATE, 9)
arrow((6.0, -1.6), (6.0, 0.5), color="#7b4a9a")
ax.plot([0.2, -0.5, -0.5, 10.4], [7.2, 7.2, -3.1, -3.1], color="#777777", lw=1.0, ls=":", solid_capstyle="round")
arrow((10.4, -3.1), (10.4, 0.5), color="#777777", ls=":")
ax.text(3.0, -3.45, "x passes unchanged to the addition", fontsize=8, color="#555555")
ax.text(17.2, 4.6, "Pixels outside M cannot change:\nconfinement is built into\nthe architecture.", fontsize=9, color="#4a2a63",
        va="center")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_concealer_architecture.{ext}"), dpi=300, bbox_inches="tight")
print("saved")
