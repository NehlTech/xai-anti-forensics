"""Recompute the headline test result locally and compare it with the saved result file.

Runs the final masked Concealer (models/joint_v16_masked_r2_best.pt, seed 1) against the target localiser
(models/supervisor_v5_balanced_checkpoint.pt) on the test split of the processed dataset, with the same metric
code as notebooks/colab_eval_v16_test.ipynb, and compares with results/joint_v16_masked_r2_test_results.json
(full test, N=2,246).

Usage:
  python scripts/reproduce_headline.py PATH/TO/processed_dataset.zip [--limit N] [--device cpu|cuda]

Needs the two checkpoints in models/. They are not published; retrain them with the notebooks listed in REPRODUCIBILITY.md section 3 and pass --skip-hash-check. The SHA-256 values of the files used for the reported numbers are in REPRODUCIBILITY.md section 2; with those exact files the script reproduces the saved result to four decimals.
CPU takes about 80 minutes for the full test split. GPU and CPU differ in the last digits, so the check
passes if every mean is within 0.003 (PSNR within 0.2 dB) of the saved value.
"""
import argparse, hashlib, io, json, os, sys, zipfile
import numpy as np
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from trace_models import Concealer, Supervisor, attack, f1_score, recall_inside, false_alarm_area, psnr_from  # noqa: E402

SHA = {"joint_v16_masked_r2_best.pt": "96aa778a11ad51031553bfbd6780615268d15c1878c980f282a6458401d8db35",
       "supervisor_v5_balanced_checkpoint.pt": "edae78236e11f4e38b6b69179c9d5ef9f6e2e0c92b0c3eb413ad3c22c43a80b2"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-hash-check", action="store_true", help="use your own retrained checkpoints; numbers then match only within the seed spread")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)

    for name, want in SHA.items():
        p = os.path.join(ROOT, "models", name)
        got = sha256(p)
        print(f"{name}: {'OK' if got == want else 'HASH MISMATCH ' + got}")
        if got != want and not a.skip_hash_check:
            sys.exit("checkpoint does not match the one used for the reported numbers (use --skip-hash-check for retrained files)")

    z = zipfile.ZipFile(a.zip)
    mname = next(n for n in z.namelist() if n.endswith("manifest.json"))
    base = mname[: -len("manifest.json")]
    manifest = json.loads(z.read(mname))
    ref = json.load(open(os.path.join(ROOT, "results", "joint_v16_masked_r2_test_results.json")))
    test = [e for e in manifest if e.get("split") == "test"]
    if [e["image"] for e in test] != ref["test_ids"]:
        print("WARNING: test images or their order differ from the saved run; numbers will not be comparable")

    con = Concealer(eps=0.1).to(dev)
    con.load_state_dict(torch.load(os.path.join(ROOT, "models", "joint_v16_masked_r2_best.pt"), map_location=dev)["concealer"])
    con.eval()
    sup = Supervisor().to(dev)
    sup.load_state_dict(torch.load(os.path.join(ROOT, "models", "supervisor_v5_balanced_checkpoint.pt"), map_location=dev)["supervisor"])
    sup.eval()

    rows = []
    entries = test[: a.limit] if a.limit else test
    for i, e in enumerate(entries):
        x = torch.from_numpy(np.array(Image.open(io.BytesIO(z.read(base + e["image"]))).convert("RGB"))).permute(2, 0, 1).float().div(255)[None].to(dev)
        m = (torch.from_numpy(np.array(Image.open(io.BytesIO(z.read(base + e["mask"]))).convert("L"))).float().div(255)[None, None] > 0.5).float().to(dev)
        xa, _ = attack(con, x, m)
        pc, pa = torch.sigmoid(sup(x)), torch.sigmoid(sup(xa))
        diff = (xa - x).abs()
        dm = diff.mean(dim=1, keepdim=True)
        rows.append({"f1_clean": f1_score(pc, m), "f1_attacked": f1_score(pa, m),
                     "recall_clean": recall_inside(pc, m), "recall_attacked": recall_inside(pa, m),
                     "false_alarm_clean": false_alarm_area(pc, m), "false_alarm_attacked": false_alarm_area(pa, m),
                     "change_inside": float((dm * m).sum() / (m.sum() + 1e-8)),
                     "change_outside": float((dm * (1 - m)).sum() / ((1 - m).sum() + 1e-8)),
                     "linf": float(diff.max()), "psnr": psnr_from(diff)})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(entries)}", flush=True)

    if os.environ.get("TRACE_PERIMAGE"):
        for r, s in zip(rows, ref["rows_v5"]):
            print("  per-image max abs diff", max(abs(r[k] - s[k]) for k in r))
    mine = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    saved = ref["summary_v5"]
    print(f"\nN = {len(rows)} (saved run N = {saved['n']})")
    print(f"{'metric':22s}{'this run':>12s}{'saved':>12s}{'diff':>10s}")
    ok = True
    for k, v in mine.items():
        tol = 0.2 if k == "psnr" else 0.003
        d = v - saved[k]
        flag = "" if abs(d) <= tol else "  <-- outside tolerance"
        ok &= abs(d) <= tol
        print(f"{k:22s}{v:12.4f}{saved[k]:12.4f}{d:10.4f}{flag}")
    if a.limit:
        print("\n--limit used: means are over a subset, so differences are expected.")
    else:
        print("\nREPRODUCED within tolerance" if ok else "\nNOT reproduced within tolerance")


if __name__ == "__main__":
    main()
