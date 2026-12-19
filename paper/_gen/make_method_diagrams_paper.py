"""Draws the four method diagrams of the study (Figures 3.2 to 3.5) at text width with readable type.

Usage (from the repository root):  python scripts/make_method_diagrams.py
Writes figures/thesis/fig1_pipeline, fig_concealer_architecture, fig_attribution_module, fig_detector_flow and fig_suppression_flow (png, pdf).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parents[1] / "figures_paper"
OUT.mkdir(parents=True, exist_ok=True)
W = 6.5
IN, ENC, BR, DEC, OUTC, GATE, GREY, GREEN, ORANGE = ("#e8eef7", "#cfe0f3", "#f3e3c2", "#d4ecd5", "#f7d9d9", "#ead7f2",
                                                     "#eeeeee", "#d4ecd5", "#fbe3c2")
FS = 8.5


class Canvas:
    def __init__(self, h):
        self.fig, self.ax = plt.subplots(figsize=(W, h))
        self.ax.set_xlim(0, W); self.ax.set_ylim(0, h); self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)

    def box(self, x, y, w, h, text, color, fs=FS, bold=False):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.07", fc=color, ec="#333333", lw=0.9))
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    def diamond(self, cx, cy, w, h, text, color=ORANGE, fs=FS):
        self.ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)], fc=color, ec="#333333", lw=0.9))
        self.ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def arrow(self, p, q, color="#333333", ls="-", rad=0.0):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=0.9, linestyle=ls,
                                          connectionstyle=f"arc3,rad={rad}"))

    def line(self, xs, ys, color="#333333", ls="-"):
        self.ax.plot(xs, ys, color=color, lw=0.9, ls=ls)

    def text(self, x, y, s, fs=FS - 0.5, color="#444444", ha="center", va="center"):
        self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va)

    def save(self, name):
        for ext in ("png", "pdf"):
            self.fig.savefig(OUT / f"{name}.{ext}", dpi=300)
        plt.close(self.fig)
        print("wrote", name)


def concealer():
    c = Canvas(4.9)
    w, g, h = 1.4, 0.2, 0.62
    X = [0.1 + i * (w + g) for i in range(4)]
    yA, yB, yC, yD = 3.0, 2.0, 1.0, 0.1
    c.box(X[0], 4.2, w, 0.5, "Input image x", IN)
    c.arrow((X[0] + w / 2, 4.2), (X[0] + w / 2, yA + h))
    c.box(X[0], yA, w, h, "Down block 1\n32 channels", ENC)
    c.box(X[1], yA, w, h, "Down block 2\n64 channels", ENC)
    c.box(X[2], yA, w, h, "Down block 3\n128 channels", ENC)
    c.box(X[3], yA, w, h, "Dilated bridge\nrates 2, 4, 8, 16", BR)
    for i in range(3):
        c.arrow((X[i] + w, yA + h / 2), (X[i + 1], yA + h / 2))
    c.box(X[2], yB, w, h, "Up block 3\n128 channels", DEC)
    c.box(X[1], yB, w, h, "Up block 2\n64 channels", DEC)
    c.box(X[0], yB, w, h, "Up block 1\n32 channels", DEC)
    c.arrow((X[3] + 0.2, yA), (X[2] + w, yB + h * 0.75), rad=0.0)
    c.arrow((X[2], yB + h / 2), (X[1] + w, yB + h / 2))
    c.arrow((X[1], yB + h / 2), (X[0] + w, yB + h / 2))
    for i in range(3):
        c.arrow((X[i] + w / 2, yA), (X[i] + w / 2, yB + h), color="#888888", ls="--")
    c.text(X[3] + w / 2, yB + h / 2, "dashed: skip\nconnections", fs=FS - 0.5)
    c.box(X[0], yC, w, h, "Output conv\n3 channels", DEC)
    c.arrow((X[0] + w / 2, yB), (X[0] + w / 2, yC + h))
    c.box(X[1], yC, w, h, "G(x) = 0.1 \u00d7 tanh(\u00b7)", OUTC)
    c.box(X[2], yC, w, h, "\u00d7 forgery mask M", GATE)
    c.box(X[3], yC, w, h, "+ x, clip to [0, 1]", OUTC)
    for i in range(3):
        c.arrow((X[i] + w, yC + h / 2), (X[i + 1], yC + h / 2))
    c.box(X[2], yD, w, 0.45, "Forgery mask M", GATE)
    c.arrow((X[2] + w / 2, yD + 0.45), (X[2] + w / 2, yC))
    c.box(X[3] + 0.3, yD, w - 0.3, 0.45, "Attacked image\nx + M \u2299 G(x)", IN)
    c.arrow((X[3] + 0.3 + (w - 0.3) / 2, yC), (X[3] + 0.3 + (w - 0.3) / 2, yD + 0.45))
    # x bypass (dotted) along the left edge to the addition
    c.line([X[0] + 0.02, 0.02, 0.02], [4.45, 4.45, 0.0], color="#777777", ls=":")
    c.line([0.02, X[3] + 0.1], [0.0, 0.0], color="#777777", ls=":")
    c.arrow((X[3] + 0.1, 0.0), (X[3] + 0.1, yC), color="#777777", ls=":")
    c.text(X[1] + w / 2, 0.30, "x passes unchanged\nto the addition", fs=FS - 0.5)
    c.save("fig_concealer_architecture")


def attribution():
    c = Canvas(5.0)
    L, R = 0.15, 3.45
    w = 2.9
    rows = [(4.35, "Clean forgery x", "Attacked image x\u2032"),
            (3.55, "Target localiser S(x)\npredicted region R", "Target localiser S(x\u2032), predicted\nregion R\u2032 (R if R\u2032 is empty)"),
            (2.7, "Grad-CAM, last decoder block\nscore = sum of S(x) over R", "Grad-CAM, last decoder block\nscore = sum of S(x\u2032) over R\u2032")]
    for y, a, b in rows:
        h = 0.5 if y > 4 else 0.62
        c.box(L, y, w, h, a, IN if y > 4 else (GREY if y > 3 else ENC))
        c.box(R, y, w, h, b, IN if y > 4 else (GREY if y > 3 else ENC))
    for xx in (L + w / 2, R + w / 2):
        c.arrow((xx, 4.35), (xx, 4.17)); c.arrow((xx, 3.55), (xx, 3.32))
        c.box(L, 1.95, w, 0.45, "Map H_A (before the attack)", ENC)
    c.box(R, 1.95, w, 0.45, "Map H_B (after the attack)", ENC)
    for xx in (L + w / 2, R + w / 2):
        c.arrow((xx, 2.7), (xx, 2.4))
    cx = W / 2
    c.box(cx - 1.45, 1.1, 2.9, 0.5, "Attention-shift map\nL_attr = |H_A \u2212 H_B|", GREEN, bold=True)
    c.arrow((L + w / 2, 1.95), (cx - 0.6, 1.6), rad=0.0)
    c.arrow((R + w / 2, 1.95), (cx + 0.6, 1.6), rad=0.0)
    c.box(L + 0.5, 0.2, 2.2, 0.55, "Spatial entropy H\n(how concentrated)", GREEN)
    c.box(R + 0.2, 0.2, 2.2, 0.55, "Mean magnitude\n(how strong)", GREEN)
    c.arrow((cx - 0.5, 1.1), (L + 1.6, 0.75)); c.arrow((cx + 0.5, 1.1), (R + 1.3, 0.75))
    c.save("fig_attribution_module")


def pipeline():
    c = Canvas(3.5)
    w, h, g = 1.4, 0.8, 0.2
    X = [0.1 + i * (w + g) for i in range(4)]
    y1, y2 = 2.4, 0.6
    c.box(X[0], y1, w, h, "Forged image x\nand forgery mask M", GREY)
    c.box(X[1], y1, w, h, "Concealer G\nx_att = x + M \u2299 G(x)", ENC)
    c.box(X[2], y1, w, h, "Target localiser S\n(forgery localiser)", ORANGE)
    c.box(X[3], y1, w, h, "Predicted\nforgery mask", GREY)
    for i in range(3):
        c.arrow((X[i] + w, y1 + h / 2), (X[i + 1], y1 + h / 2))
    c.box(X[3], y2, w, h, "Grad-CAM on\nx and x_att", GREEN)
    c.box(X[2], y2, w, h, "Attention-shift map\nL_attr = |H_A \u2212 H_B|", GREEN)
    c.box(X[1], y2, w, h, "Attack-type\ndetector", "#f3e3f2")
    c.box(X[0], y2, w, h, "Region-aware\nsuppression", "#f3e3f2")
    c.arrow((X[2] + w / 2, y1), (X[3] + w / 2, y2 + h), rad=0.0)
    for i in (3, 2, 1):
        c.arrow((X[i], y2 + h / 2), (X[i - 1] + w, y2 + h / 2))
    c.text(X[1] + w / 2, 1.9, "no pixel outside M can change", fs=FS - 0.5, color="#0072B2")
    c.save("fig1_pipeline")


ENC = "#cfe0f3"


def detector():
    c = Canvas(4.1)
    cx = W / 2
    c.box(cx - 1.4, 3.5, 2.8, 0.45, "Attribution map L_attr", IN)
    c.box(0.5, 2.55, 2.5, 0.6, "Spatial entropy H\nhow concentrated the map is", GREEN)
    c.box(W - 3.0, 2.55, 2.5, 0.6, "Mean magnitude\nhow strong the map is", GREEN)
    c.arrow((cx - 0.6, 3.5), (1.75, 3.15)); c.arrow((cx + 0.6, 3.5), (W - 1.75, 3.15))
    c.box(cx - 1.6, 1.6, 3.2, 0.6, "Logistic regression on the two\nfeatures (standardised)", GREEN, bold=True)
    c.arrow((1.75, 2.55), (cx - 0.8, 2.2)); c.arrow((W - 1.75, 2.55), (cx + 0.8, 2.2))
    c.box(0.1, 0.25, 1.9, 0.6, "Clean:\npass through", GREY)
    c.box(2.3, 0.25, 1.9, 0.6, "Local attack:\nsuppress region", ORANGE)
    c.box(4.5, 0.25, 1.9, 0.6, "Global attack:\nsuppress region", ORANGE)
    c.arrow((cx - 0.9, 1.6), (1.05, 0.85)); c.arrow((cx, 1.6), (3.25, 0.85)); c.arrow((cx + 0.9, 1.6), (5.45, 0.85))
    c.text(cx, 1.15, "predicted class", fs=FS - 1)
    c.save("fig_detector_flow")


def suppression():
    c = Canvas(4.6)
    c.box(0.15, 3.95, 1.9, 0.45, "Attacked image x\u2032", IN)
    c.box(2.3, 3.95, 1.9, 0.45, "Attribution map L_attr", IN)
    c.box(4.45, 3.95, 1.9, 0.45, "Detector class", ORANGE)
    c.arrow((5.4, 3.95), (4.6, 3.4))
    c.diamond(4.0, 3.1, 1.9, 0.75, "class = clean?")
    c.line([3.05, 0.9], [3.1, 3.1]); c.text(2.0, 3.25, "yes: no change, x\u2033 = x\u2032", fs=FS - 1)
    c.arrow((0.9, 3.1), (0.9, 0.67))
    c.arrow((4.0, 2.72), (4.0, 2.4)); c.text(4.45, 2.55, "no", fs=FS - 1, ha="left")
    c.box(2.9, 1.75, 2.2, 0.62, "Threshold L_attr\n\u2192 region mask R", ORANGE)
    c.arrow((4.0, 1.75), (4.0, 1.5))
    c.box(2.9, 0.9, 2.2, 0.6, "Average-pool x\u2032\nwithin R, kernel k", ORANGE)
    c.arrow((4.0, 0.9), (4.0, 0.7))
    c.box(2.2, 0.15, 3.6, 0.5, "x\u2033 = x\u2032 (1 \u2212 R) + pooled \u00b7 R", ORANGE)
    c.arrow((2.2, 0.4), (1.5, 0.4))
    c.box(0.3, 0.15, 1.2, 0.5, "Target localiser\nS(x\u2033)", GREY)
    c.text(0.75, 0.0, "", fs=1)
    c.save("fig_suppression_flow")


if __name__ == "__main__":
    concealer(); attribution(); detector(); suppression(); pipeline()
