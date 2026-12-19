"""
Diagnose why the Supervisor detector performs well on CASIA2 splicing (~75% F1) but
poorly on DEFACTO copy-move/inpainting (~9-10% F1) on CLEAN (unattacked) images.

This only needs the Supervisor + manifest -- no Concealer, no attack, no Grad-CAM.
It isolates whether the weakness is:
  (a) a mask-size effect (DEFACTO forged regions are just much smaller, which
      mechanically hurts pixel-F1 even for a "good" detector),
  (b) a genuine blindness (the detector assigns low probability everywhere on
      DEFACTO images, inside and outside the forged region alike), or
  (c) a threshold-calibration issue (the detector DOES separate forged from clean
      pixels on DEFACTO, just not at the standard 0.5 cutoff -- in which case the
      per-image best-threshold F1 and pixel-level AUROC will look much better than
      the F1@0.5 numbers already on record).

Usage
-----
    python scripts/diagnose_weak_detector.py --n 2246
    python scripts/diagnose_weak_detector.py --n 300 --data-root E:\\processed_dataset
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from PIL import Image
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(REPO_ROOT, "models")


class Supervisor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1,
            activation=None,
        )

    def forward(self, x):
        return self.model(x)


def load_manifest(data_root):
    with open(os.path.join(data_root, "manifest.json")) as f:
        entries = json.load(f)
    for e in entries:
        e["image_path"] = os.path.join(data_root, e["image"])
        e["mask_path"] = os.path.join(data_root, e["mask"])
    return entries


def compute_f1_at(pred_np, mask_np, threshold):
    pred_bin = pred_np > threshold
    tp = float((pred_bin & (mask_np > 0.5)).sum())
    fp = float((pred_bin & (mask_np <= 0.5)).sum())
    fn = float((~pred_bin & (mask_np > 0.5)).sum())
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return f1, prec, rec


def best_threshold_f1(pred_np, mask_np, thresholds=np.linspace(0.05, 0.95, 19)):
    best_f1, best_t, best_prec, best_rec = 0.0, 0.5, 0.0, 0.0
    for t in thresholds:
        f1, prec, rec = compute_f1_at(pred_np, mask_np, t)
        if f1 > best_f1:
            best_f1, best_t, best_prec, best_rec = f1, t, prec, rec
    return best_f1, best_t, best_prec, best_rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2246)
    parser.add_argument("--data-root", default=r"E:\processed_dataset")
    args = parser.parse_args()

    device = torch.device("cpu")
    to_tensor = T.ToTensor()

    print("Loading Supervisor...")
    supervisor = Supervisor().to(device)
    ckpt = torch.load(os.path.join(MODELS_DIR, "supervisor_v3_checkpoint.pt"), map_location=device)
    supervisor.load_state_dict(ckpt["supervisor"])
    supervisor.eval()
    print("Loaded.")

    manifest = load_manifest(args.data_root)
    test_entries = [e for e in manifest if e.get("split") == "test"]
    n = min(args.n, len(test_entries))
    batch = test_entries[:n]
    print(f"Evaluating {n} / {len(test_entries)} test images (clean, no attack, CPU)...")

    records = []
    with torch.no_grad():
        for i, entry in enumerate(batch):
            img = np.array(Image.open(entry["image_path"]).convert("RGB"))
            mask_t = to_tensor(Image.open(entry["mask_path"]).convert("L"))
            x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            m = (mask_t > 0.5).float().unsqueeze(0)

            pred = torch.sigmoid(supervisor(x))
            pred_np = pred[0, 0].cpu().numpy()
            mask_np = m[0, 0].cpu().numpy()

            mask_frac = float(mask_np.mean())
            f1_default, prec_default, rec_default = compute_f1_at(pred_np, mask_np, 0.5)
            f1_best, t_best, prec_best, rec_best = best_threshold_f1(pred_np, mask_np)

            mean_inside = float(pred_np[mask_np > 0.5].mean()) if mask_frac > 0 else float("nan")
            mean_outside = float(pred_np[mask_np <= 0.5].mean())

            try:
                auroc = float(roc_auc_score(mask_np.flatten() > 0.5, pred_np.flatten()))
            except ValueError:
                auroc = float("nan")

            records.append({
                "forgery_type": entry.get("forgery_type", "unknown"),
                "source": entry.get("source", "unknown"),
                "mask_frac": mask_frac,
                "f1_default": f1_default,
                "prec_default": prec_default,
                "rec_default": rec_default,
                "f1_best": f1_best,
                "t_best": t_best,
                "prec_best": prec_best,
                "rec_best": rec_best,
                "mean_pred_inside": mean_inside,
                "mean_pred_outside": mean_outside,
                "auroc": auroc,
            })

            if (i + 1) % 100 == 0 or (i + 1) == n:
                print(f"  [{i + 1}/{n}] processed")

    def summarize(title, rows):
        print("\n" + "=" * 90)
        print(title, f"(N={len(rows)})")
        print("=" * 90)
        keys = ["mask_frac", "f1_default", "prec_default", "rec_default",
                "f1_best", "t_best", "mean_pred_inside", "mean_pred_outside", "auroc"]
        print(f"{'Metric':<20}{'Mean':>12}{'Std':>12}")
        for key in keys:
            arr = np.array([r[key] for r in rows if not np.isnan(r[key])])
            if len(arr) == 0:
                continue
            print(f"{key:<20}{arr.mean():>12.4f}{arr.std():>12.4f}")

    summarize("OVERALL", records)
    for group_field in ("forgery_type", "source"):
        for g in sorted(set(r[group_field] for r in records)):
            rows = [r for r in records if r[group_field] == g]
            summarize(f"Breakdown by {group_field} = '{g}'", rows)

    out_path = os.path.join(REPO_ROOT, "results", "weak_detector_diagnosis_raw.json")
    with open(out_path, "w") as f:
        json.dump(records, f)
    print(f"\nRaw per-image records saved to {out_path}")


if __name__ == "__main__":
    main()
