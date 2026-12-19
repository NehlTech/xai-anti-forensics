"""Draws the thesis versions of the result figures: text-width, larger type.

Usage (from the repository root):  python scripts/make_figures_thesis.py
Runs scripts/make_figures.py with the page width set to 6.5 in, fonts scaled up and heights increased,
and writes figures/thesis/*.png and *.pdf.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SF, HS = 1.2, 1.4
src = (ROOT / "scripts" / "make_figures.py").read_text(encoding="utf-8")
src = src.replace("COL1, COL2 = 3.5, 7.16", "COL1, COL2 = 3.2, 6.5")
src = src.replace('OUT.mkdir(parents=True, exist_ok=True)', 'OUT = ROOT / "figures" / "thesis"\nOUT.mkdir(parents=True, exist_ok=True)')
src = src.replace('ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, title="Attack (PSNR)", title_fontsize=7)',
                  'ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, title="Attack (PSNR)", title_fontsize=7)')
src = re.sub(r"    b\.bar\(x, out, color=\[c for _, _, c in arms\]\)\n.*?\n    b\.set_ylabel\([^\n]*\)\n",
             '    b.barh(x, out, color=[c for _, _, c in arms]); b.invert_yaxis()\\n'
             '    b.set_yticks(x); b.set_yticklabels([l.replace(chr(10), " ") for _, l, _ in arms], fontsize=6.5)\\n'
             '    b.set_xlabel("Change outside mask (×10⁻³)")\\n', src, flags=re.S)
src = src.replace('"budget_0.05": (-0.4, 0.95)', '"budget_0.05": (0.3, 0.35)')
src = src.replace('"no_size_penalty": (-2.6, -0.95)', '"no_size_penalty": (-3.6, -0.7)').replace('"no_false_alarm_term": (0.4, -0.95)', '"no_false_alarm_term": (0.5, -0.55)')
src = src.replace('"PGD\\ntransfer"', '"PGD\\nfixed"')
src = src.replace('a.legend(frameon=False, ncol=2, loc="upper center", fontsize=6)', 'a.legend(frameon=False, ncol=1, loc="upper right", fontsize=6)')
src = src.replace('a.set_ylim(0, 128)', 'a.set_ylim(0, 150)')
src = src.replace('gridspec_kw={"width_ratios": [1.15, 1]})\n    conds', 'gridspec_kw={"width_ratios": [1, 1]})\n    conds')
src = src.replace('b.legend(frameon=False, ncol=3, loc="upper center", fontsize=6)', 'b.legend(frameon=False, ncol=1, loc="upper right", fontsize=6)')
src = src.replace('"loss-constrained\\nfirst localiser"', '"loss-\\nconstrained\\n(other\\nlocaliser)"')
src = src.replace('"loss-constrained\\ntarget localiser"', '"loss-\\nconstrained\\n(Supervisor)"')
src = src.replace('"mask-gated (ours)\\ntarget localiser"', '"mask-\\ngated\\n(Supervisor)"')
src = src.replace('titles = ["Forged image", "True forgery mask", "Detected (clean)", "Attacked image", "Change $\\\\times$8", "Detected (attacked)"]',
                  'titles = ["Forged\\nimage", "True\\nmask", "Detected\\n(clean)", "Attacked\\nimage", "Change\\n$\\\\times$8", "Detected\\n(attacked)"]')
src = re.sub(r"fontsize=(\d+(?:\.\d+)?)", lambda m: f"fontsize={float(m.group(1)) * SF:.1f}", src)
src = re.sub(r"figsize=\(COL2, ([^)]+)\)", lambda m: f"figsize=(COL2, ({m.group(1)}) * {HS})", src)
src = src.replace("CAPTIONS = {}", "for _k in ('font.size','axes.labelsize','axes.titlesize','legend.fontsize','xtick.labelsize','ytick.labelsize'):\n    plt.rcParams[_k] = plt.rcParams[_k] * %s\nCAPTIONS = {}" % SF)
src = src.replace("__file__", repr(str(ROOT / "scripts" / "make_figures.py")))
exec(compile(src, "make_figures_thesis", "exec"), {"__name__": "__main__"})
