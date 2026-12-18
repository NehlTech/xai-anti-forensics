"""Regenerate the paper and thesis figures from the saved result files.

Usage (from the repository root):  python scripts/make_figures.py
Reads results/*.json, writes figures/paper/*.pdf and *.png (300 dpi) plus captions.txt.
The example figure (fig2) also needs models/joint_v16_masked_r2_best.pt and
models/supervisor_v5_balanced_checkpoint.pt; it is skipped if they are absent.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES, OUT, MODELS = ROOT / "results", ROOT / "figures" / "paper", ROOT / "models"
OUT.mkdir(parents=True, exist_ok=True)

COL1, COL2 = 3.5, 7.16  # IEEE single and double column widths in inches
BLUE, ORANGE, GREEN, RED, PURPLE, GREY, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F", "#56B4E9"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
CAPTIONS = {}


def load(name):
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name, caption):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    CAPTIONS[name] = caption
    print("wrote", name)


def boot(values, n=1000, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    r = np.random.RandomState(seed)
    means = [v[r.randint(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# ---------------------------------------------------------------- 1. pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(COL2, 2.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, text, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    linewidth=1.0, edgecolor=colour, facecolor=colour + "22"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, linewidth=0.9, color="#333333"))

    box(0.5, 25, 15.5, 11, "Forged image $x$\nand mask $M$", GREY)
    box(20, 25, 18, 11, "Concealer $G$\n(U-Net, GroupNorm)", BLUE)
    box(44, 25, 19, 11, "Mask gate\n$x_{att}=x+M\\odot G(x)$", BLUE)
    box(69, 25, 16, 11, "Supervisor\n(forgery localiser)", ORANGE)
    box(88.5, 25, 11, 11, "Predicted\nmask", GREY)
    box(69, 7, 16, 11, "Grad-CAM\non $x$ and $x_{att}$", GREEN)
    box(44, 7, 19, 11, "Attention-shift map\n$\\Delta H=|H_x-H_{att}|$", GREEN)
    box(20, 7, 18, 11, "Attack-type detector\n(entropy, mean)", PURPLE)
    box(0.5, 7, 14, 11, "Region\nsuppression", PURPLE)
    for a, b in [((16.3, 30.5), (19.6, 30.5)), ((38.3, 30.5), (43.6, 30.5)), ((63.3, 30.5), (68.6, 30.5)),
                 ((85.3, 30.5), (88.2, 30.5)), ((77, 24.6), (77, 18.4)), ((68.6, 12.5), (63.4, 12.5)),
                 ((43.6, 12.5), (38.4, 12.5)), ((19.6, 12.5), (14.9, 12.5))]:
        arrow(a, b)
    ax.text(53.5, 38.5, "no pixel outside $M$ can change", ha="center", fontsize=6.5, color=BLUE)
    save(fig, "fig1_pipeline",
         "TRACE pipeline. The Concealer's output is multiplied by the forgery mask, so only pixels inside the forged "
         "region can change. Grad-CAM on the clean and attacked images gives the attention-shift map used for "
         "explanation, attack-type detection and suppression.")


# ---------------------------------------------------------------- 2. examples (needs checkpoints)
def fig_examples():
    ckpt = MODELS / "joint_v16_masked_r2_best.pt"
    sup_ckpt = MODELS / "supervisor_v5_balanced_checkpoint.pt"
    if not (ckpt.exists() and sup_ckpt.exists() and (ROOT / "demo_images" / "manifest.json").exists()):
        print("skipped fig2_examples: needs the two checkpoints in models/ and the sample images in demo_images/")
        return
    import segmentation_models_pytorch as smp
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image

    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert sha.startswith("96aa778a"), "Concealer checkpoint does not match REPRODUCIBILITY.md"

    def conv(i, o, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(8, o))

    class VGG(nn.Module):
        def __init__(s, i, o):
            super().__init__(); s.conv1, s.conv2, s.conv3, s.relu = conv(i, o), conv(o, o), conv(o, o), nn.LeakyReLU(0.1)
        def forward(s, x):
            return s.relu(s.conv3(s.relu(s.conv2(s.relu(s.conv1(x))))))

    class Down(nn.Module):
        def __init__(s, i, o):
            super().__init__(); s.vgg, s.pool = VGG(i, o), nn.MaxPool2d(2)
        def forward(s, x):
            f = s.vgg(x); return s.pool(f), f

    class Up(nn.Module):
        def __init__(s, i, o):
            super().__init__(); s.conv, s.relu = conv(i, o), nn.LeakyReLU(0.1)
        def forward(s, x):
            return s.relu(s.conv(F.interpolate(x, scale_factor=2, mode="nearest")))

    class Bridge(nn.Module):
        def __init__(s, c):
            super().__init__(); s.convs, s.relu = nn.ModuleList([conv(c, c, r) for r in (2, 4, 8, 16)]), nn.LeakyReLU(0.1)
        def forward(s, x):
            for layer in s.convs:
                x = s.relu(layer(x))
            return x

    class Concealer(nn.Module):
        def __init__(s, c=32, eps=0.1):
            super().__init__()
            s.eps = eps
            s.down1, s.down2, s.down3, s.bridge = Down(3, c), Down(c, 2 * c), Down(2 * c, 4 * c), Bridge(4 * c)
            s.up3, s.up2, s.up1 = Up(4 * c, 4 * c), Up(8 * c, 2 * c), Up(4 * c, c)
            s.out_conv = nn.Conv2d(2 * c, 3, 3, padding=1)
        def forward(s, x):
            d1, s1 = s.down1(x); d2, s2 = s.down2(d1); d3, s3 = s.down3(d2)
            u3 = torch.cat([s.up3(s.bridge(d3)), s3], 1); u2 = torch.cat([s.up2(u3), s2], 1)
            return torch.tanh(s.out_conv(torch.cat([s.up1(u2), s1], 1))) * s.eps

    class Supervisor(nn.Module):
        def __init__(s):
            super().__init__(); s.model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
        def forward(s, x):
            return s.model(x)

    g = Concealer(); g.load_state_dict(torch.load(ckpt, map_location="cpu")["concealer"]); g.eval()
    sup = Supervisor(); sup.load_state_dict(torch.load(sup_ckpt, map_location="cpu")["supervisor"]); sup.eval()
    demo = ROOT / "demo_images"
    entries = json.loads((demo / "manifest.json").read_text(encoding="utf-8-sig"))[:3]
    titles = ["Forged image", "True forgery mask", "Detected (clean)", "Attacked image", "Change $\\times$8", "Detected (attacked)"]
    fig, axes = plt.subplots(len(entries), 6, figsize=(COL2, 1.25 * len(entries)))
    for row, e in enumerate(entries):
        x = torch.from_numpy(np.array(Image.open(demo / e["image"]).convert("RGB"))).permute(2, 0, 1).float()[None] / 255
        m = torch.from_numpy((np.array(Image.open(demo / e["mask"]).convert("L")) > 127).astype(np.float32))[None, None]
        with torch.no_grad():
            xa = torch.clamp(x + m * g(x), 0, 1)
            p0, p1 = (torch.sigmoid(sup(x)) > 0.5)[0, 0], (torch.sigmoid(sup(xa)) > 0.5)[0, 0]
        img = lambda t: t[0].permute(1, 2, 0).numpy()
        panels = [img(x), m[0, 0].numpy(), p0.numpy(), img(xa), np.clip(0.5 + 8 * (img(xa) - img(x)), 0, 1), p1.numpy()]
        for col, (ax, panel) in enumerate(zip(axes[row], panels)):
            ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[col], fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "fig2_examples",
         "Test-set examples. Columns: forged image, true forgery mask, the target localiser's prediction on the clean image, "
         "attacked image, pixel change amplified 8 times (grey means no change), and prediction after the attack.")


# ---------------------------------------------------------------- 3. attack comparison
def fig_attacks():
    d = load("fair_attack_comparison.json")
    first = next(iter(d["results"].values()))["rows"]
    clean_rec = 100 * np.mean([r["recall_clean"] for r in first])
    clean_fa = 100 * np.mean([r["fa_clean"] for r in first])
    short = [("Ours, one pass", BLUE, "*"), ("FGSM global", RED, "o"), ("BIM global", RED, "s"), ("MIM global", RED, "^"),
             ("FGSM masked 0.03", ORANGE, "o"), ("BIM masked 0.03", ORANGE, "s"), ("MIM masked 0.03", ORANGE, "^"),
             ("FGSM masked 0.10", GREEN, "o"), ("BIM masked 0.10", GREEN, "s"), ("MIM masked 0.10", GREEN, "^"),
             ("PGD per image 0.10", PURPLE, "D")]
    fig, ax = plt.subplots(figsize=(COL2, 2.9))
    for (label, colour, marker), (name, s) in zip(short, d["summary"].items()):
        y, (lo, hi) = 100 * s["recall_att"], (100 * np.array(s["recall_ci95"]))
        x = 100 * s["fa_att"]
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=marker, color=colour, markersize=11 if marker == "*" else 5.5,
                    capsize=2, linewidth=0.8, label=f"{label} ({s['psnr']:.1f} dB)")
    ax.set_xscale("log")
    ax.axvline(clean_fa, color=GREY, linestyle="--", linewidth=0.8)
    ax.text(clean_fa * 1.04, 30, f"clean false alarms {clean_fa:.2f}%", rotation=90, fontsize=6, color=GREY, va="top")
    ax.set_xlabel("Background flagged as forged after attack (%, log scale)")
    ax.set_ylabel("Forged region still detected (%)")
    ax.set_ylim(-1, 32)
    ax.text(0.01, 0.98, f"clean: {clean_rec:.1f}% of forged region detected", transform=ax.transAxes, fontsize=6.5, va="top")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, title="Attack (PSNR)", title_fontsize=7)
    save(fig, "fig3_attack_comparison",
         f"Attack comparison on {d['n']} test images against the target localiser. Lower is a stronger attack and further left means "
         "fewer false alarms; bars are bootstrap 95% confidence intervals on recall. Global BIM and MIM lower F1 mainly by "
         "flagging background as forged.")


# ---------------------------------------------------------------- 4. permutation control
def fig_permutation():
    d = load("explanation_detector_suppression.json")
    rows = d["rows"]
    metrics = [("af", "AF"), ("pcs", "PCS"), ("ess", "ESS"), ("agp", "AGP"), ("iou_gt", "IoU with\nforgery")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw={"width_ratios": [4, 1.2]})
    x = np.arange(len(metrics))
    for off, prefix, colour, label in ((-0.19, "", BLUE, "real pairing"), (0.19, "perm_", GREY, "shuffled pairing")):
        stats = [boot([r[prefix + k] for r in rows]) for k, _ in metrics]
        mean = np.array([s[0] for s in stats])
        err = [mean - [s[1] for s in stats], np.array([s[2] for s in stats]) - mean]
        a.bar(x + off, mean, 0.36, yerr=err, color=colour, label=label, capsize=2, error_kw={"linewidth": 0.8})
    a.set_xticks(x); a.set_xticklabels([m[1] for m in metrics]); a.set_ylabel("Mean per-image value"); a.legend(frameon=False)
    for i, (key, colour) in enumerate((("enrich", BLUE), ("perm_enrich", GREY))):
        mean, lo, hi = boot([r[key] for r in rows])
        b.bar(i, mean, 0.7, yerr=[[mean - lo], [hi - mean]], color=colour, capsize=2, error_kw={"linewidth": 0.8})
    b.axhline(1, color="black", linestyle=":", linewidth=0.8)
    b.set_xticks([0, 1]); b.set_xticklabels(["real", "shuffled"])
    b.set_title("Shift inside forgery\n(mass share / area share)")
    fig.tight_layout()
    save(fig, "fig4_permutation_control",
         f"Permutation control on {d['n']} test images: each attention-shift map is paired with its own perturbation and mask "
         "(real) or with another image's (shuffled). A metric measures per-image correspondence only if real is well above "
         "shuffled. ESS separates weakly because most of it does not depend on the pairing. The dotted line marks chance.")


# ---------------------------------------------------------------- 5. defence
def fig_defence():
    foot = load("defence_footprint_test.json")["full"]
    dfc = load("retrained_defence_results.json")["full"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    conds = [("1 perturbation in TRUE region", "true\nregion"), ("2 perturbation in ANOTHER image's region", "another\nregion"),
             ("3 perturbation in TRUE region SHIFTED away", "shifted\nregion"), ("4 random sign noise in another region", "random\nnoise")]
    x = np.arange(len(conds))
    series = [("undefended", "rec_pert", GREY, "undefended: perturbed region"), ("control", "rec_pert", SKY, "control: perturbed region"),
              ("defended", "rec_pert", RED, "defended: perturbed region"), ("defended", "rec_true", ORANGE, "defended: real forgery")]
    for i, (model, key, colour, label) in enumerate(series):
        a.bar(x + (i - 1.5) * 0.2, [100 * foot[f"{c} | {model}"][key] for c, _ in conds], 0.2, color=colour, label=label)
    a.set_xticks(x); a.set_xticklabels([c[1] for c in conds]); a.set_ylabel("Region flagged (%)"); a.set_ylim(0, 128)
    a.legend(frameon=False, ncol=2, loc="upper center", fontsize=6)
    a.set_title("(a) Where the perturbation goes, the defence looks")
    attacks = [("clean", "clean"), ("Concealer v16 (masked, fixed generator)", "our\nattack"), ("BIM eps0.10 masked", "BIM\nmasked"),
               ("PGD-conceal masked, crafted vs undefended", "PGD\ntransfer"), ("ADAPTIVE: PGD-conceal masked, crafted vs defended", "PGD\nadaptive")]
    x = np.arange(len(attacks))
    for i, (model, colour) in enumerate((("undefended", GREY), ("defended", RED), ("control", SKY))):
        vals = [100 * dfc[f"{a_} | {model}"]["recall"] if f"{a_} | {model}" in dfc else np.nan for a_, _ in attacks]
        b.bar(x + (i - 1) * 0.27, vals, 0.27, color=colour, label=model)
    b.set_xticks(x); b.set_xticklabels([c[1] for c in attacks]); b.set_ylabel("Forged region detected (%)"); b.set_ylim(0, 118)
    b.legend(frameon=False, ncol=3, loc="upper center", fontsize=6)
    adaptive = 100 * dfc["ADAPTIVE: PGD-conceal masked, crafted vs defended | defended"]["recall"]
    b.text(x[-1], adaptive + 2, f"{adaptive:.1f}%", ha="center", fontsize=6, color=RED)
    b.set_title("(b) Retrained defence")
    fig.tight_layout()
    save(fig, "fig5_defence",
         "Adversarial fine-tuning. (a) When the Concealer's perturbation is placed in the wrong region, the defended model "
         "flags that region rather than the real forgery; undefended and no-attack control models do not. (b) Detection "
         "recovers only against the fixed Concealer and collapses against an attack crafted against the defended model "
         "(adaptive PGD is evaluated on the defended model only).")


# ---------------------------------------------------------------- 6. seeds and training
def fig_seeds():
    runs = [("seed 1", ["joint_v16_masked_history.json", "joint_v16_masked_r2_history.json"], "joint_v16_masked_r2_test_results.json", BLUE),
            ("seed 2", ["concealer_seed2_p1_history.json", "concealer_seed2_p2_history.json"], "concealer_seed2_test_results.json", ORANGE),
            ("seed 3", ["concealer_seed3_p1_history.json", "concealer_seed3_p2_history.json"], "concealer_seed3_test_results.json", GREEN)]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(COL2, 2.0), gridspec_kw={"width_ratios": [2.4, 1, 1]})
    tests = []
    for label, hists, test, colour in runs:
        h1, h2 = load(hists[0]), load(hists[1])
        curve = [h1["baseline"]["recall_attacked"]] + [e["recall_attacked"] for e in h1["epochs"] + h2["epochs"]]
        a.plot(range(len(curve)), 100 * np.array(curve), color=colour, linewidth=1, label=label)
        tests.append(load(test)["summary_v5"])
    a.axvline(10, color=GREY, linestyle="--", linewidth=0.8)
    a.text(10.3, 70, "stage 2\n(lower LR)", fontsize=6, color=GREY)
    a.set_xticks(range(0, 21, 5))
    a.set_xlabel("Epoch"); a.set_ylabel("Forged region detected\non validation (%)"); a.legend(frameon=False)
    for ax, key, title in ((b, "recall_attacked", "Test: still\ndetected (%)"), (c, "false_alarm_attacked", "Test: false\nalarms (%)")):
        vals = 100 * np.array([t[key] for t in tests])
        for i, (v, run) in enumerate(zip(vals, runs)):
            ax.plot(i, v, "o", color=run[3])
        ax.axhline(vals.mean(), color="black", linewidth=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(["1", "2", "3"]); ax.set_xlabel("Seed"); ax.set_title(title)
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, vals.max() * 1.4)
    fig.tight_layout()
    save(fig, "fig6_seeds_training",
         "Reproducibility over three seeds. Left: validation recall by epoch (each seed also uses a different validation "
         "split). Right: test-set recall and false alarms of each seed's final model; the line is the mean.")


# ---------------------------------------------------------------- thesis extra: why v11 was retracted
def fig_retraction():
    re = load("reeval_v3_vs_v5_results.json")["records"]
    new = load("joint_v16_masked_r2_test_results.json")["rows_v5"]
    groups = [("loss-constrained\nfirst localiser", re["v3"]["vanilla"]), ("loss-constrained\ntarget localiser", re["v5"]["vanilla"]),
              ("mask-gated (ours)\ntarget localiser", new)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.1))
    x = np.arange(len(groups))
    for ax, before, after, title in ((a, "recall_clean", "recall_attacked", "Forged region detected (%)"),
                                     (b, "false_alarm_clean", "false_alarm_attacked", "Background flagged (%)")):
        ax.bar(x - 0.18, [100 * np.mean([r[before] for r in g]) for _, g in groups], 0.36, color=GREY, label="clean")
        ax.bar(x + 0.18, [100 * np.mean([r[after] for r in g]) for _, g in groups], 0.36, color=RED, label="attacked")
        ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups]); ax.set_title(title)
    a.legend(frameon=False)
    fig.tight_layout()
    save(fig, "thesis_rejected_design",
         "Why the loss-constrained design was rejected: after its attack the detector finds more of the forged region and flags "
         "far more background, so its F1 drop came from false alarms. The mask-gated Concealer hides the forgery without them.")


# ---------------------------------------------------------------- 7. ablations
def fig_ablation():
    arms = [("full", "full model\n(stage 1)", BLUE), ("no_mask_gate", "no mask gate", RED), ("no_groupnorm", "no GroupNorm", ORANGE),
            ("no_false_alarm_term", "no false-alarm\nterm", GREY), ("no_size_penalty", "no size penalty", GREY),
            ("no_saturation_penalty", "no saturation\npenalty", ORANGE), ("budget_0.05", "budget 0.05", GREEN), ("budget_0.03", "budget 0.03", GREEN)]
    data = {a: load(f"ablation_{a}_test_results.json")["summary_v5"] for a, _, _ in arms}
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    for key, label, colour in arms:
        d = data[key]
        a.scatter(d["psnr"], 100 * d["recall_attacked"], s=60 if key == "full" else 38, color=colour, marker="*" if key == "full" else "o", zorder=3)
        dx, dy = {"no_mask_gate": (0.3, 0.7), "no_groupnorm": (0.3, 0.5), "no_saturation_penalty": (0.3, 0.2), "no_size_penalty": (-2.6, -0.95),
                  "no_false_alarm_term": (0.4, -0.95), "budget_0.05": (-0.4, 0.95), "budget_0.03": (-1.8, 1.25), "full": (-1.4, 1.35)}[key]
        text = "full model" if key == "full" else label.replace("\n", " ")
        a.annotate(text, (d["psnr"], 100 * d["recall_attacked"]), (d["psnr"] + dx, 100 * d["recall_attacked"] + dy), fontsize=6)
    a.set_xlabel("PSNR (dB), higher is less visible"); a.set_ylabel("Forged region still detected (%)")
    a.set_title("(a) Strength against visibility")
    x = np.arange(len(arms))
    out = [1000 * data[k]["change_outside"] for k, _, _ in arms]
    b.bar(x, out, color=[c for _, _, c in arms])
    b.set_xticks(x); b.set_xticklabels([l for _, l, _ in arms], rotation=60, ha="right", fontsize=6)
    b.set_ylabel("Mean change outside the\nforged region ($\\times10^{-3}$)")
    b.set_title("(b) Confinement")
    fig.tight_layout()
    save(fig, "fig7_ablations",
         "Ablations, each trained for stage 1 only with one change (single seed) and scored on the full test set. (a) Detection "
         "of the forged region against PSNR; the star is the full model. Removing the saturation penalty or GroupNorm weakens the "
         "attack; the budget can be reduced with little loss of strength. (b) Without the mask gate, change appears outside the forged "
         "region (by construction it is exactly zero otherwise).")


# ---------------------------------------------------------------- 8. transfer
def fig_transfer():
    d = load("transfer_results.json")["summary"]
    locs = [("target_unet_r34", "Target\n(U-Net, ResNet-34)"), ("deeplabv3plus_r50", "DeepLabV3+\n(ResNet-50)"),
            ("segformer_b2", "SegFormer\n(transformer)"), ("fpn_effb3", "FPN\n(EfficientNet-B3)")]
    bars = [("ours", "ours (mean of 3 seeds)", BLUE), ("bim_masked_0.10", "masked BIM", ORANGE), ("pgd_conceal_masked_0.10", "per-image PGD", PURPLE),
            ("fgsm_global_0.03", "global FGSM (30.6 dB)", RED), ("bim_global_0.03", "global BIM (36.4 dB)", "#8B3A3A"), ("random_noise_masked", "random noise in mask", GREY)]
    fig, ax = plt.subplots(figsize=(COL2, 2.7))
    w = 0.13
    for i, (key, label, colour) in enumerate(bars):
        vals, lo, hi = [], [], []
        for loc, _ in locs:
            if key == "ours":
                seeds = [100 * d[f"{loc} | ours_seed{s}"]["relative_recall_drop"] for s in (1, 2, 3)]
                vals.append(np.mean(seeds)); lo.append(np.mean(seeds) - min(seeds)); hi.append(max(seeds) - np.mean(seeds))
            else:
                vals.append(100 * d[f"{loc} | {key}"]["relative_recall_drop"]); lo.append(0); hi.append(0)
        ax.bar(np.arange(len(locs)) + (i - 2.5) * w, vals, w, color=colour, label=label, yerr=[lo, hi] if key == "ours" else None,
               capsize=1.5, error_kw={"linewidth": 0.7})
    ax.set_xticks(np.arange(len(locs))); ax.set_xticklabels([l for _, l in locs])
    ax.set_ylabel("Drop in forged region detected (%)"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=6)
    save(fig, "fig8_transfer",
         "Transfer to other localisers. Every attack was built using only the target. Bars show the drop in the share of the forged "
         "region detected, relative to each localiser's clean figure; error bars for our attack span the three seeds. Among attacks "
         "confined to the forged region, ours transfers best; global attacks transfer well but alter the whole image.")


if __name__ == "__main__":
    for make in (fig_pipeline, fig_examples, fig_attacks, fig_permutation, fig_defence, fig_seeds, fig_ablation, fig_transfer, fig_retraction):
        make()
    (OUT / "captions.txt").write_text("".join(f"{k}\n{v}\n\n" for k, v in CAPTIONS.items()), encoding="utf-8")
    print("figures and captions in", OUT)
