"""
Batch evaluation of the TRACE pipeline (Supervisor -> Concealer -> Supervisor ->
Grad-CAM attention shift -> suppression) over N images from a held-out test split.

Model code (Concealer, Supervisor, GradCAMHook, compute_heatmap, compute_f1, suppress,
compute_psnr, compute_linf) is copied verbatim from demo/app.py rather than imported,
because importing demo/app.py directly would also build and (on run) launch the full
Gradio UI as a side effect of module import.

Dataset
-------
E:\\processed_dataset\\manifest.json holds 8,981 entries (casia2 + defacto_copymove +
defacto_inpainting) each with an explicit "split": "train" | "test" field. This script
loads that manifest and draws the batch from the entries where split == "test"
(2,246 available), in manifest order, so results are reproducible and use the real
held-out split rather than an improvised one.

Usage
-----
    python scripts/batch_eval.py --n 100
    python scripts/batch_eval.py --n 100 --data-root E:\\processed_dataset
"""
import argparse
import json
import os

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image
import torchvision.transforms as T
from scipy.stats import spearmanr
from scipy.spatial.distance import jensenshannon

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(REPO_ROOT, "models")


# ---------------------------------------------------------------------------
# Concealer / Supervisor / Grad-CAM — copied from demo/app.py
# ---------------------------------------------------------------------------
class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv3 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv3(self.relu(self.conv2(self.relu(self.conv1(x))))))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.vgg = VGGBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feat = self.vgg(x)
        return self.pool(feat), feat


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.relu(self.conv(x))


class DilatedConvGroup(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(channels, channels, 3, padding=r, dilation=r) for r in [2, 4, 8, 16]]
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        for conv in self.convs:
            x = self.relu(conv(x))
        return x


class Concealer(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        self.down1 = DownBlock(3, base_ch)
        self.down2 = DownBlock(base_ch, base_ch * 2)
        self.down3 = DownBlock(base_ch * 2, base_ch * 4)
        self.bridge = DilatedConvGroup(base_ch * 4)
        self.up3 = UpBlock(base_ch * 4, base_ch * 4)
        self.up2 = UpBlock(base_ch * 8, base_ch * 2)
        self.up1 = UpBlock(base_ch * 4, base_ch)
        self.out_conv = nn.Conv2d(base_ch * 2, 3, 3, padding=1)

    def forward(self, x):
        d1, s1 = self.down1(x)
        d2, s2 = self.down2(d1)
        d3, s3 = self.down3(d2)
        b = self.bridge(d3)
        u3 = torch.cat([self.up3(b), s3], dim=1)
        u2 = torch.cat([self.up2(u3), s2], dim=1)
        u1 = torch.cat([self.up1(u2), s1], dim=1)
        return torch.tanh(self.out_conv(u1)) * 0.1


class Supervisor(nn.Module):
    """Wrapper matching supervisor_v3_checkpoint.pt["supervisor"]."""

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


class GradCAMHook:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        target = model.model.decoder.blocks[-1]
        target.register_forward_hook(self._save_acts)
        target.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inp, out):
        self.activations = out

    def _save_grads(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]


def _normalize_cam(cam, image):
    cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def compute_heatmaps(supervisor, gradcam_hook, image, roi_threshold=0.5):
    """Computes attention maps from a single backward pass, two ways:

    - vanilla Grad-CAM: one global-average-pooled weight per channel (Selvaraju et al., 2017)
    - LayerCAM: a per-pixel weight from the gradient at each location, no pooling
      (Jiang et al., 2021) -- this is the one that should actually be sharper, since
      decoder.blocks[-1] is already full image resolution (512x512), so there's no
      finer layer to borrow detail from; the fix is a better weighting scheme on the
      layer we already have, not a different layer.

    Both are derived from the exact same gradients/activations, so this costs no
    extra backward passes over the original single-variant version.
    """
    pred = supervisor(image)
    roi_mask = (pred > roi_threshold).float()
    y_R = (pred * roi_mask).sum()

    supervisor.zero_grad()
    y_R.backward(retain_graph=True)

    grads = gradcam_hook.gradients
    acts = gradcam_hook.activations

    gap_weights = grads.mean(dim=[2, 3], keepdim=True)
    cam_vanilla = F.relu((gap_weights * acts).sum(dim=1, keepdim=True))

    pixel_weights = F.relu(grads)
    cam_layercam = F.relu((pixel_weights * acts).sum(dim=1, keepdim=True))

    return _normalize_cam(cam_vanilla, image), _normalize_cam(cam_layercam, image), pred


def suppress(x_attacked, attribution):
    """avg_pool2d within the top-20% attribution region (same as demo/app.py)."""
    threshold = np.percentile(attribution, 80)
    R = torch.from_numpy((attribution >= threshold).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    pooled = F.avg_pool2d(x_attacked, kernel_size=9, stride=1, padding=4)
    return x_attacked * (1 - R) + pooled * R


def compute_f1(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    fn = ((1 - pred_bin) * target).sum()
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    return (2 * prec * rec / (prec + rec + 1e-8)).item()


# ---------------------------------------------------------------------------
# Manifest loader — E:\processed_dataset\manifest.json (has a real "split" field)
# ---------------------------------------------------------------------------
def load_manifest(data_root):
    manifest_path = os.path.join(data_root, "manifest.json")
    with open(manifest_path) as f:
        entries = json.load(f)
    for e in entries:
        e["image_path"] = os.path.join(data_root, e["image"])
        e["mask_path"] = os.path.join(data_root, e["mask"])
    return entries


def test_split(manifest):
    return [e for e in manifest if e.get("split") == "test"]


# ---------------------------------------------------------------------------
# Per-image metrics — copied verbatim from demo/app.py so numbers match the
# exact formulas in demo/app.py (ESS/PCS/AGP/SRR definitions).
# ---------------------------------------------------------------------------
def compute_bdf(H_A, H_B, x, x_att, f1_clean, f1_attacked,
                 alpha=0.4, beta=0.35, gamma=0.25):
    """ESS = alpha*DeltaF1_norm + beta*AF + gamma*SC (see thesis Sec 2.6.1)."""
    delta_f1_norm = abs(f1_clean - f1_attacked) / (f1_clean + 1e-8)
    delta_f1_norm = min(delta_f1_norm, 1.0)

    attr_shift = np.abs(H_A - H_B)
    pert_map = (x - x_att).abs().mean(dim=1, keepdim=True)
    pert_2d = pert_map[0, 0].detach().cpu().numpy()
    if pert_2d.shape != H_A.shape:
        pert_2d = cv2.resize(pert_2d, (H_A.shape[1], H_A.shape[0]), interpolation=cv2.INTER_LINEAR)
    pert_smooth = cv2.GaussianBlur(pert_2d, (7, 7), sigmaX=3.0)
    attr_flat = attr_shift.flatten()
    pert_flat = pert_smooth.flatten()
    if attr_flat.std() < 1e-10 or pert_flat.std() < 1e-10:
        af = 0.0
    else:
        corr, _ = spearmanr(attr_flat, pert_flat)
        af = max(float(corr), 0.0)

    attr_diff = np.abs(H_A - H_B)
    attr_uint8 = (attr_diff / (attr_diff.max() + 1e-8) * 255).astype(np.uint8)
    _, binary = cv2.threshold(attr_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if binary_clean.sum() < 1.0:
        binary_clean = binary
    total_area = binary_clean.sum() / 255.0
    if total_area < 1.0:
        sc = 0.0
    else:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_clean, connectivity=8)
        if num_labels <= 1:
            sc = 0.0
        else:
            component_areas = stats[1:, cv2.CC_STAT_AREA]
            sc = float(component_areas.max()) / total_area

    bdf = alpha * delta_f1_norm + beta * af + gamma * sc
    return min(max(bdf, 0.0), 1.0)


def compute_pcs(H_A, x, x_att):
    """PCS = 1 - JSD_norm(P_pert || P_attn)."""
    delta = (x - x_att).abs().mean(dim=1, keepdim=True)
    delta_np = delta[0, 0].detach().cpu().numpy()
    if delta_np.shape != H_A.shape:
        delta_np = cv2.resize(delta_np, (H_A.shape[1], H_A.shape[0]), interpolation=cv2.INTER_LINEAR)
    delta_smooth = cv2.GaussianBlur(delta_np, (7, 7), sigmaX=3.0)
    delta_flat = delta_smooth.flatten().astype(np.float64) + 1e-10
    attn_flat = H_A.flatten().astype(np.float64) + 1e-10
    P_pert = delta_flat / delta_flat.sum()
    P_attn = attn_flat / attn_flat.sum()
    jsd_val = float(jensenshannon(P_pert, P_attn, base=2.0) ** 2)
    return min(max(1.0 - jsd_val, 0.0), 1.0)


def compute_agp(H_A, H_B, x, x_att):
    """AGP = |Otsu(|H_A-H_B|) ∩ Otsu(|x-x_att|)| / |union|  (IoU, no GT mask involved)."""
    attr_diff = np.abs(H_A - H_B)
    attr_uint8 = (attr_diff / (attr_diff.max() + 1e-8) * 255).astype(np.uint8)
    _, attr_bin = cv2.threshold(attr_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    attr_mask = attr_bin > 0

    pert_map = (x - x_att).abs().mean(dim=1, keepdim=True)
    pert_np = pert_map[0, 0].detach().cpu().numpy()
    if pert_np.shape != H_A.shape:
        pert_np = cv2.resize(pert_np, (H_A.shape[1], H_A.shape[0]), interpolation=cv2.INTER_LINEAR)
    pert_uint8 = (pert_np / (pert_np.max() + 1e-8) * 255).astype(np.uint8)
    _, pert_bin = cv2.threshold(pert_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pert_mask = pert_bin > 0

    intersection = float((attr_mask & pert_mask).sum())
    union = float((attr_mask | pert_mask).sum())
    return intersection / (union + 1e-8)


def compute_srr(f1_clean, f1_attacked, f1_suppressed):
    """SRR = clamp((F1_supp - F1_att) / (F1_clean - F1_att + eps), 0, 1)."""
    denom = f1_clean - f1_attacked + 1e-8
    srr = (f1_suppressed - f1_attacked) / denom
    return float(min(max(srr, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Main batch loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="number of test images to evaluate")
    parser.add_argument(
        "--data-root",
        default=r"E:\processed_dataset",
        help="folder containing manifest.json plus the casia2/defacto_* subfolders",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    to_tensor = T.ToTensor()

    print("Loading models...")
    concealer = Concealer().to(device)
    joint_ckpt = torch.load(os.path.join(MODELS_DIR, "joint_v11_checkpoint.pt"), map_location=device)
    concealer.load_state_dict(joint_ckpt["concealer"])
    concealer.eval()

    supervisor = Supervisor().to(device)
    sup_ckpt = torch.load(os.path.join(MODELS_DIR, "supervisor_v3_checkpoint.pt"), map_location=device)
    supervisor.load_state_dict(sup_ckpt["supervisor"])
    supervisor.eval()
    gradcam_hook = GradCAMHook(supervisor)
    print("Models loaded.")

    manifest = load_manifest(args.data_root)
    test_entries = test_split(manifest)
    n = min(args.n, len(test_entries))
    if n < args.n:
        print(f"Warning: test split only has {len(test_entries)} images; evaluating {n} instead of {args.n}.")
    print(f"Test split: {len(test_entries)} images available; evaluating first {n}.")
    batch = test_entries[:n]

    metric_keys = ["f1_clean", "f1_attacked", "pcs", "ess", "agp", "srr"]
    variants = ["vanilla", "layercam"]
    # records[variant] = list of per-image dicts (forgery_type/source + that variant's metrics)
    records = {v: [] for v in variants}

    for i, entry in enumerate(batch):
        img = np.array(Image.open(entry["image_path"]).convert("RGB"))
        mask_t = to_tensor(Image.open(entry["mask_path"]).convert("L"))

        x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        m = (mask_t > 0.5).float().unsqueeze(0).to(device)

        # --- Clean pass (shared across variants; only the attribution map differs) ---
        clean_pred = torch.sigmoid(supervisor(x))
        f1_clean = compute_f1(clean_pred, m)
        H_before_vanilla, H_before_layercam, _ = compute_heatmaps(supervisor, gradcam_hook, x)

        # --- Attack pass ---
        with torch.no_grad():
            x_att = torch.clamp(x + concealer(x), 0, 1)
        att_pred = torch.sigmoid(supervisor(x_att))
        f1_att = compute_f1(att_pred, m)
        H_after_vanilla, H_after_layercam, _ = compute_heatmaps(supervisor, gradcam_hook, x_att)

        for variant, H_before, H_after in (
            ("vanilla", H_before_vanilla, H_after_vanilla),
            ("layercam", H_before_layercam, H_after_layercam),
        ):
            dH = np.abs(H_after - H_before)

            # --- Suppression pass (for SRR) — uses this variant's own attribution map ---
            with torch.no_grad():
                sup_pred = torch.sigmoid(supervisor(suppress(x_att, dH)))
            f1_supp = compute_f1(sup_pred, m)

            record = {
                "forgery_type": entry.get("forgery_type", "unknown"),
                "source": entry.get("source", "unknown"),
                "f1_clean": f1_clean,
                "f1_attacked": f1_att,
                "pcs": compute_pcs(H_before, x, x_att),
                "ess": compute_bdf(H_before, H_after, x, x_att, f1_clean, f1_att),
                "agp": compute_agp(H_before, H_after, x, x_att),
                "srr": compute_srr(f1_clean, f1_att, f1_supp),
            }
            records[variant].append(record)

        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f"  [{i + 1}/{n}] processed")

    def print_summary(title, rows, keys=metric_keys):
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)
        print(f"{'Metric':<20}{'Mean':>12}{'Std':>12}")
        for key in keys:
            arr = np.array([r[key] for r in rows])
            print(f"{key:<20}{arr.mean():>12.4f}{arr.std():>12.4f}")

    for variant in variants:
        print_summary(
            f"[{variant}] Overall batch evaluation summary (N={n} images, real manifest test split)",
            records[variant],
        )

    for variant in variants:
        for group_field in ("forgery_type", "source"):
            groups = sorted(set(r[group_field] for r in records[variant]))
            for g in groups:
                group_rows = [r for r in records[variant] if r[group_field] == g]
                print_summary(
                    f"[{variant}] Breakdown by {group_field} = '{g}' (N={len(group_rows)})", group_rows
                )


if __name__ == "__main__":
    main()
