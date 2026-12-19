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


results, picks = {}, {"localised": [], "random": []}
cand = None
for n, e in enumerate(order):
    if n > 400 or (len(picks["localised"]) >= 3 and len(picks["random"]) >= 6 and cand):
        break
    x, m = load(e)
    if m.sum() < 400:
        continue
    r = run(x, m); r["e"] = e; k = e["image"]
    want = False
    if r["r0"] > 0.4 and len(picks["localised"]) < 3:
        picks["localised"].append(k); want = True
    srcs = [results[j]["e"]["source"] for j in picks["random"]]
    if srcs.count(e["source"]) < 2 and len(picks["random"]) < 6:
        picks["random"].append(k); want = True
    if cand is None and r["r0"] > 0.4 and r["cls"] == 1 and float(r["R"].mean()) < 0.6:
        cand = k; want = True
    if want:
        results[k] = r
    print(k, e["source"], f"recall clean {r['r0']:.2f} attacked {r['r1']:.2f} class {r['cls']} suppressed {r['r2']:.2f} mag {r['mag']:.4f}", flush=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "figure.dpi": 200})
NAVY, GREY = "#1f3a5f", "#555555"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def box(ax, text, w=0.8, h=0.5, fc="#dfe9f5", ec=NAVY, fs=7.5):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.5 - w / 2, 0.5 - h / 2), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=fs, color=NAVY, fontweight="bold")


def arrow(fig, a_ax, b_ax, label=None, dy=0.0):
    pa, pb = a_ax.get_position(), b_ax.get_position()
    x0, x1, y = pa.x1 + 0.002, pb.x0 - 0.002, (pa.y0 + pa.y1) / 2 + dy
    fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
                                                      mutation_scale=9, lw=1.1, color=NAVY))
    if label:
        fig.text((x0 + x1) / 2, y + 0.012, label, ha="center", va="bottom", fontsize=5.6, color=NAVY, fontweight="bold")


# ======================= Figure A: what the attack does ============================================
cols = ["Forged image", "Target localiser on\nforged image", "Attacked image", "Target localiser on\nattacked image", "True forgery\nmask"]
fig, axs = plt.subplots(3, 5, figsize=(6.5, 4.5), gridspec_kw={"wspace": 0.5, "hspace": 0.08})
for i, k in enumerate(picks["localised"]):
    r = results[k]
    panels = [img(r["x"]), gray(r["p0"]), img(r["xa"]), gray(r["p1"]), gray(r["m"])]
    for j, p in enumerate(panels):
        ax = axs[i, j]; ax.imshow(p); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#999999")
        if i == 0: ax.set_title(cols[j], fontsize=7.5, pad=3)
    axs[i, 1].set_xlabel(f"forged pixels found {r['r0']:.2f}", fontsize=6.5, labelpad=2)
    axs[i, 3].set_xlabel(f"forged pixels found {r['r1']:.2f}", fontsize=6.5, labelpad=2)
fig.canvas.draw()
for i in range(3):
    arrow(fig, axs[i, 0], axs[i, 1], "Localiser" if i == 0 else None)
    arrow(fig, axs[i, 1], axs[i, 2], "Concealer" if i == 0 else None)
    arrow(fig, axs[i, 2], axs[i, 3], "Localiser" if i == 0 else None)
save(fig, "fig_attack_example")

# ======================= Figure B: pipeline with images ============================================
kp = cand or picks["localised"][0]
r = results[kp]
fig = plt.figure(figsize=(6.5, 6.6))
gs = fig.add_gridspec(3, 5, wspace=0.55, hspace=0.62, left=0.02, right=0.98, top=0.93, bottom=0.07)
A = [[fig.add_subplot(gs[i, j]) for j in range(5)] for i in range(3)]


def show(ax, p, cap, border=True):
    ax.imshow(p); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#999999")
    ax.set_xlabel(cap, fontsize=6.8, labelpad=2)


show(A[0][0], img(r["x"]), "forged image $x$")
show(A[0][1], amp(r["raw"], 8), "network output\n$G(x)$ (×8)")
show(A[0][2], gray(r["m"]), "forgery mask $M$")
show(A[0][3], amp(r["delta"], 8), "perturbation\n$\\delta=M\\odot G(x)$ (×8)")
show(A[0][4], img(r["xa"]), "attacked image\n$x'=x+\\delta$")
show(A[1][0], gray(r["p0"]), f"Target localiser on $x$\nrecall {r['r0']:.2f}")
show(A[1][1], heat(r["HA"]), "Grad-CAM $H_A$")
show(A[1][2], gray(r["p1"]), f"Target localiser on $x'$\nrecall {r['r1']:.2f}")
show(A[1][3], heat(r["HB"]), "Grad-CAM $H_B$")
show(A[1][4], heat(r["dH"]), "attention shift\n$\\Delta H=|H_A-H_B|$")
show(A[2][0], heat(r["HB"]), "Grad-CAM $H_B$ of the\nattacked image")
names = {0: "clean", 1: "local attack", 2: "global attack"}
box(A[2][1], f"Detector\n(entropy and mean\nof $H_B$)\n→ {names[r['cls']]}", w=0.92, h=0.7, fs=6.3)
show(A[2][2], gray(r["R"]), "suppression region $R$\n(top 20% of $\\Delta H$)")
show(A[2][3], img(r["xs"]), "smoothed image")
show(A[2][4], gray(r["p2"]), f"Target localiser on smoothed\nimage, recall {r['r2']:.2f}")
fig.canvas.draw()
arrow(fig, A[0][0], A[0][1], "Concealer"); arrow(fig, A[0][1], A[0][2], "multiply"); arrow(fig, A[0][2], A[0][3], "gives")
arrow(fig, A[0][3], A[0][4], "add")
arrow(fig, A[1][0], A[1][1], "Grad-CAM"); arrow(fig, A[1][2], A[1][3], "Grad-CAM"); arrow(fig, A[1][3], A[1][4], "compare")
arrow(fig, A[2][0], A[2][1]); arrow(fig, A[2][1], A[2][2], "if attack"); arrow(fig, A[2][2], A[2][3], "smooth"); arrow(fig, A[2][3], A[2][4], "Target localiser")
for i, t in enumerate(["1  Attack", "2  Explanation (two passes of the Target localiser)", "3  Detection and suppression"]):
    p = A[i][0].get_position()
    fig.text(0.02, p.y1 + 0.052, t, fontsize=8.5, fontweight="bold", color=NAVY, ha="left")
save(fig, "fig_pipeline_images")

# ======================= Figure C: qualitative grid ================================================
rows = ["Forged image", "True mask", "Target localiser,\nclean", "Attacked\nimage", "Perturbation\n(×8)", "Target localiser,\nattacked", "Attention shift\n$\\Delta H$"]
ks = picks["random"]
fig, axs = plt.subplots(7, len(ks), figsize=(6.5, 8.2), gridspec_kw={"wspace": 0.04, "hspace": 0.05, "left": 0.16})
for j, k in enumerate(ks):
    r = results[k]
    ps = [img(r["x"]), gray(r["m"]), gray(r["p0"]), img(r["xa"]), amp(r["delta"], 8), gray(r["p1"]), heat(r["dH"])]
    for i, p in enumerate(ps):
        ax = axs[i, j]; ax.imshow(p); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_linewidth(0.5); s.set_color("#999999")
        if i == 0: ax.set_title({"casia2": "CASIA v2.0", "defacto_copymove": "DEFACTO\ncopy-move", "defacto_inpainting": "DEFACTO\ninpainting"}[r["e"]["source"]], fontsize=6.8, pad=3)
        if j == 0: ax.set_ylabel(rows[i], fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
        if i in (2, 5):
            ax.text(0.04, 0.04, f"{r['r0' if i == 2 else 'r1']:.2f}", transform=ax.transAxes, fontsize=6.5, color="yellow", fontweight="bold", va="bottom")
save(fig, "fig_qualitative_grid")
json.dump({"seed": SEED, "localised": [results[k]["e"]["image"] for k in picks["localised"]],
           "pipeline": kp,
           "random": [results[k]["e"]["image"] for k in picks["random"]],
           "recall": {k: [results[k]["r0"], results[k]["r1"], results[k]["r2"]] for k in results}},
          open(ROOT / "results" / "flow_figure_images.json", "w"), indent=1)
print("done")

