"""Paper version of the rejected-design figure: target localiser only (two groups)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GREY, RED = "#7F7F7F", "#D55E00"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
re = json.load(open(RES / "reeval_v3_vs_v5_results.json", encoding="utf-8"))["records"]
new = json.load(open(RES / "joint_v16_masked_r2_test_results.json", encoding="utf-8"))["rows_v5"]
groups = [("loss-constrained", re["v5"]["vanilla"]), ("mask-gated (ours)", new)]
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 2.1))
x = np.arange(len(groups))
for ax, before, after, title in ((a, "recall_clean", "recall_attacked", "Forged region\ndetected (%)"),
                                 (b, "false_alarm_clean", "false_alarm_attacked", "Background\nflagged (%)")):
    ax.bar(x - 0.18, [100 * np.mean([r[before] for r in g]) for _, g in groups], 0.36, color=GREY, label="clean")
    ax.bar(x + 0.18, [100 * np.mean([r[after] for r in g]) for _, g in groups], 0.36, color=RED, label="attacked")
    ax.set_xticks(x); ax.set_xticklabels([g[0].replace(" ", "\n") for g in groups]); ax.set_title(title)
a.legend(frameon=False)
fig.tight_layout()
out = Path(__file__).parent / "figures_paper"
for ext in ("pdf", "png"):
    fig.savefig(out / f"paper_rejected_design.{ext}", dpi=300)
for lab, g in groups:
    print(lab, [round(float(np.mean([r[k] for r in g])), 4) for k in ("recall_clean", "recall_attacked", "false_alarm_clean", "false_alarm_attacked")])
