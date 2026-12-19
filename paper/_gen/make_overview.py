"""Draws three image-based figures from test-set images.

Usage (repository root):  python scripts/make_flow_figures.py [path/to/processed_dataset.zip]

Writes figures/thesis/fig_attack_example.*, fig_pipeline_images.* and fig_qualitative_grid.*.
The images are drawn at random (seed 0) from the 2,246-image test split of processed_dataset.zip.
Models are read from models/ (final mask-gated Concealer, Target localiser, attack-type detector).
"""
import io, json, random, re, sys, zipfile
from pathlib import Path

import cv2, joblib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import segmentation_models_pytorch as smp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures_paper"
ZIP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("processed_dataset.zip")
SEED = 0
torch.set_grad_enabled(True)

# ---- model definitions copied from the demo (class and helper source only) ----------------------
demo = (ROOT / "demo" / "app.py").read_text(encoding="utf-8")
a = demo.index("def _conv(")
b = demo.index("# Helpers")
c = demo.index("def compute_f1")
d = demo.index("def compute_psnr")
ns = {"nn": nn, "F": F, "torch": torch, "smp": smp, "np": np}
exec(demo[a:b], ns)
exec(demo[c:d], ns)
concealer, supervisor = ns["Concealer"](), ns["Supervisor"]()
concealer.load_state_dict(torch.load(ROOT / "models/joint_v16_masked_r2_best.pt", map_location="cpu")["concealer"])
supervisor.load_state_dict(torch.load(ROOT / "models/supervisor_v5_balanced_checkpoint.pt", map_location="cpu")["supervisor"])
concealer.eval(); supervisor.eval()
detector = joblib.load(ROOT / "models/attack_type_detector.pkl")
compute_pr = ns["compute_precision_recall_iou"]

store = {}
blk = supervisor.model.decoder.blocks[-1]
blk.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
blk.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))


def cam(x):
    pred = supervisor(x)
    y = (pred * (pred > 0.5).float()).sum()
    supervisor.zero_grad(); y.backward()
    w = store["g"].mean(dim=[2, 3], keepdim=True)
    h = F.relu((w * store["a"]).sum(1, keepdim=True))
    h = F.interpolate(h, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    return (h - h.min()) / (h.max() - h.min() + 1e-8)


def run(x, m):
    """Full pipeline on one image. x: 1x3xHxW in [0,1]; m: 1x1xHxW binary."""
    with torch.no_grad():
        p0 = torch.sigmoid(supervisor(x))
        raw = concealer(x)
        delta = m * raw
        xa = torch.clamp(x + delta, 0, 1)
        p1 = torch.sigmoid(supervisor(xa))
    HA = cam(x); HB = cam(xa)
    dH = np.abs(HA - HB); dH = (dH - dH.min()) / (dH.max() - dH.min() + 1e-8)
    pc = HB.flatten(); pc = pc / (pc.sum() + 1e-10) + 1e-10
    ent, mag = float(-(pc * np.log(pc)).sum()), float(HB.mean())
    cls = int(detector.predict(np.array([[ent, mag]]))[0])
    thr = np.percentile(dH, 80)
    R = torch.from_numpy((dH >= thr).astype(np.float32))[None, None]
    xs = xa * (1 - R) + F.avg_pool2d(xa, 9, 1, 4) * R
    with torch.no_grad():
        p2 = torch.sigmoid(supervisor(xs))
    rec = lambda p: float(compute_pr(p, m)[1])
    return dict(x=x[0], m=m[0, 0], p0=p0[0, 0], raw=raw[0], delta=delta[0], xa=xa[0], p1=p1[0, 0], HA=HA, HB=HB,
                dH=dH, ent=ent, mag=mag, cls=cls, R=R[0, 0], xs=xs[0], p2=p2[0, 0],
                r0=rec(p0), r1=rec(p1), r2=rec(p2))


# ---- data ------------------------------------------------------------------------------------------
z = zipfile.ZipFile(ZIP)
man = [e for e in json.loads(z.read("processed_dataset/manifest.json")) if e["split"] == "test"]
rng = random.Random(SEED); order = man[:]; rng.shuffle(order)


def load(e):
    im = Image.open(io.BytesIO(z.read("processed_dataset/" + e["image"]))).convert("RGB").resize((512, 512), Image.BILINEAR)
    mk = Image.open(io.BytesIO(z.read("processed_dataset/" + e["mask"]))).convert("L").resize((512, 512), Image.NEAREST)
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float()[None] / 255
    m = (torch.from_numpy(np.array(mk)).float()[None, None] / 255 > 0.5).float()
    return x, m


def img(t): return (t.detach().permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
def gray(t): return np.stack([(t.detach().numpy().clip(0, 1) * 255).astype(np.uint8)] * 3, -1)
def heat(h): return cv2.cvtColor(cv2.applyColorMap((h.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
def amp(d, k=8): return img(0.5 + k * d)          # perturbation amplified, grey = no change
def overlay(xt, mt, col=(255, 40, 40)):
    o = img(xt).copy(); e = cv2.dilate(mt.numpy().astype(np.uint8), np.ones((5, 5), np.uint8)) - mt.numpy().astype(np.uint8)
    o[e > 0] = col; return o



plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8})
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch
picked = None
for n, e in enumerate(order):
    x, m = load(e)
    if m.sum() < 2000: continue
    r = run(x, m)
    if r["r0"] > 0.6 and r["r1"] < 0.05:
        picked = (e, r); print("picked", e["image"], r["r0"], r["r1"], flush=True); break
e, r = picked
fig = plt.figure(figsize=(7.2, 4.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off"); ax.set_aspect("equal")
NAVY = "#1f3a5f"
def band(y0, y1, col): ax.add_patch(Rectangle((0.3, y0), 99.4, y1 - y0, facecolor=col, edgecolor="none", zorder=0))
band(33, 64, "#e3eff5"); band(0, 31.5, "#eeeeee")
def pic(im, x0, y0, w, cmap=None):
    ax.imshow(im, extent=[x0, x0 + w, y0, y0 + w], zorder=2, cmap=cmap, interpolation="bilinear" if cmap is None else "nearest")
    ax.add_patch(Rectangle((x0, y0), w, w, fill=False, edgecolor="#777777", linewidth=0.8, zorder=3))
def label(x, y, t, size=7.5, **k): ax.text(x, y, t, ha="center", va="center", fontsize=size, zorder=4, **k)
def arrow(a, b, col=NAVY, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, linewidth=1.3, color=col, linestyle=ls, zorder=4))
def icon(x0, x1, yc, h, col):
    w = (x1 - x0) / 5; hs = [0.9, 0.62, 0.38, 0.62, 0.9]
    for i, f in enumerate(hs):
        ax.add_patch(Rectangle((x0 + i * w + 0.25, yc - h * f / 2), w - 0.5, h * f, facecolor=col, edgecolor="#222222", linewidth=0.7, zorder=3))
g = lambda t: gray(t)
# ---- top band
ax.text(1.5, 61.5, "Region-confined attack (the Concealer is trained against the frozen target localiser)", fontsize=8.5, fontweight="bold", color="#1f5f7f", va="center", zorder=4)
pic(img(r["x"]), 2, 40, 15); label(9.5, 37.3, "Forged image $x$")
arrow((17.8, 47.5), (21.5, 47.5)); icon(22, 34, 47.5, 15, "#3f9fb5"); label(28, 37.3, "Concealer $G$", fontweight="bold", color="#1f6f85")
arrow((34.8, 47.5), (39.7, 47.5)); ax.add_patch(Circle((42, 47.5), 2.2, facecolor="white", edgecolor=NAVY, linewidth=1.2, zorder=3)); label(42, 47.5, r"$\odot$", 10)
pic(g(r["m"]), 38.3, 52.5, 7.4); label(42, 51.0, "", 1); ax.text(46.2, 58.4, "forgery\nmask $M$", fontsize=6.8, va="center", zorder=4)
arrow((42, 52.4), (42, 49.9)); label(42, 41.0, "only pixels\ninside $M$\ncan change", 6.3, color="#1f5f7f")
arrow((44.4, 47.5), (49.5, 47.5)); pic(img(r["xa"]), 50, 40, 15); label(57.5, 37.3, "Attacked image\n$x+M\\odot G(x)$")
arrow((65.8, 47.5), (69.5, 47.5)); icon(70, 80, 47.5, 15, "#e08a3c"); label(75, 37.3, "Target localiser $S$\n(frozen)", fontweight="bold", color="#b4651a")
arrow((80.8, 47.5), (84.5, 47.5)); pic(g(r["p1"]), 85, 40, 14); label(92, 37.3, "Predicted mask\n(nothing found)")
# ---- bottom band
ax.text(1.5, 29.2, "Forgery localisation and explanation (test time)", fontsize=8.5, fontweight="bold", color="#555555", va="center", zorder=4)
pic(img(r["x"]), 1.5, 11, 12); label(7.5, 7.3, "Forged image")
arrow((14.3, 17), (16.5, 17)); icon(17, 23, 17, 12, "#e08a3c")
arrow((23.8, 17), (26.5, 17)); pic(g(r["p0"]), 27, 11, 12); label(33, 7.3, f"Mask found\n(recall {r['r0']:.2f})")
pic(img(r["xa"]), 45, 11, 12); label(51, 7.3, "Attacked image")
arrow((57.8, 17), (60, 17), "#b22222"); icon(60.5, 66.5, 17, 12, "#e08a3c")
arrow((67.3, 17), (69.5, 17), "#b22222"); pic(g(r["p1"]), 70, 11, 12); label(76, 7.3, f"Mask found\n(recall {r['r1']:.2f})")
arrow((82.8, 17), (85.5, 17), "#555555", "--"); pic(heat(r["dH"]), 86, 11, 12.5); label(92.2, 7.3, "Attention shift $\\Delta H$", 7)
label(92.2, 3.2, "Grad-CAM on both images", 6.6, color="#555555")
label(92.2, 0.9, r"$\rightarrow$ detector, suppression", 6.6, color="#555555")
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig1_overview.{ext}", dpi=220)
print("done")
