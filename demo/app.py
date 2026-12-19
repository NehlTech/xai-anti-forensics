import json
import os

import cv2
import gradio as gr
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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO_IMAGES = os.path.join(REPO_ROOT, "demo_images")
MODELS_DIR = os.path.join(REPO_ROOT, "models")


# ---------------------------------------------------------------------------
# Concealer
# ---------------------------------------------------------------------------
def _conv(in_ch, out_ch, dilation=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation),
                         nn.GroupNorm(8, out_ch))

class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = _conv(in_ch, out_ch)
        self.conv2 = _conv(out_ch, out_ch)
        self.conv3 = _conv(out_ch, out_ch)
        self.relu  = nn.LeakyReLU(0.1)
    def forward(self, x):
        return self.relu(self.conv3(self.relu(self.conv2(self.relu(self.conv1(x))))))

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.vgg  = VGGBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        feat = self.vgg(x)
        return self.pool(feat), feat

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = _conv(in_ch, out_ch)
        self.relu = nn.LeakyReLU(0.1)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.relu(self.conv(x))

class DilatedConvGroup(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.convs = nn.ModuleList([_conv(channels, channels, dilation=r) for r in [2, 4, 8, 16]])
        self.relu = nn.LeakyReLU(0.1)
    def forward(self, x):
        for conv in self.convs:
            x = self.relu(conv(x))
        return x

class Concealer(nn.Module):
    """Mask-gated Concealer. The network outputs a bounded perturbation; the attack
    multiplies it by the forgery mask (x_att = x + M * G(x)), so nothing outside the
    forged region can change."""
    def __init__(self, base_ch=32, eps=0.1):
        super().__init__()
        self.eps = eps
        self.down1    = DownBlock(3, base_ch)
        self.down2    = DownBlock(base_ch, base_ch * 2)
        self.down3    = DownBlock(base_ch * 2, base_ch * 4)
        self.bridge   = DilatedConvGroup(base_ch * 4)
        self.up3      = UpBlock(base_ch * 4, base_ch * 4)
        self.up2      = UpBlock(base_ch * 8, base_ch * 2)
        self.up1      = UpBlock(base_ch * 4, base_ch)
        self.out_conv = nn.Conv2d(base_ch * 2, 3, 3, padding=1)
    def forward(self, x):
        d1, s1 = self.down1(x)
        d2, s2 = self.down2(d1)
        d3, s3 = self.down3(d2)
        b  = self.bridge(d3)
        u3 = torch.cat([self.up3(b),  s3], dim=1)
        u2 = torch.cat([self.up2(u3), s2], dim=1)
        u1 = torch.cat([self.up1(u2), s1], dim=1)
        return torch.tanh(self.out_conv(u1)) * self.eps


class Supervisor(nn.Module):
    """
    The Supervisor (target localiser): U-Net with a ResNet-34 encoder.
    Keys are prefixed with 'model.*' — smp.Unet is stored under .model.
    """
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def compute_f1(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    fn = ((1 - pred_bin) * target).sum()
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    return (2 * prec * rec / (prec + rec + 1e-8)).item()


def compute_precision_recall_iou(pred, target, threshold=0.5):
    """Return pixel-level Precision, Recall, and IoU (Jaccard) for a binary mask prediction."""
    pred_bin = (pred > threshold).float()
    tp = (pred_bin * target).sum()
    fp = (pred_bin * (1 - target)).sum()
    fn = ((1 - pred_bin) * target).sum()
    prec = (tp / (tp + fp + 1e-8)).item()
    rec  = (tp / (tp + fn + 1e-8)).item()
    iou  = (tp / (tp + fp + fn + 1e-8)).item()
    return prec, rec, iou


def compute_psnr(original, attacked):
    """Peak Signal-to-Noise Ratio (dB) between two image tensors in [0, 1]."""
    mse = ((original - attacked) ** 2).mean().item()
    if mse < 1e-12:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def compute_linf(original, attacked):
    """L-inf (Chebyshev) distance — maximum per-pixel perturbation magnitude."""
    return (original - attacked).abs().max().item()


# ---------------------------------------------------------------------------
# XAI — Explainability Analysis Panel helpers
# ---------------------------------------------------------------------------
def compute_asi(H_A: np.ndarray, H_B: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compute the Attention Shift Index (ASI) from baseline (H_A) and post-attack (H_B) heatmaps.

    Steps:
      1. Compute the absolute pixel-wise difference: diff = |H_A − H_B|
      2. Normalise diff to [0, 1]: norm_diff = (diff − min) / (max − min + ε)
      3. ASI = mean(norm_diff)

    Returns:
        norm_diff : the normalised difference map (H × W, float32)
        asi       : the scalar Attention Shift Index in [0, 1]
    """
    diff = np.abs(H_A - H_B)
    norm_diff = (diff - diff.min()) / (diff.max() - diff.min() + 1e-8)
    asi = float(norm_diff.mean())
    return norm_diff, asi


def compute_asi_html(asi: float) -> str:
    """
    Build the Explainability Analysis card HTML from a pre-computed ASI value in [0, 1].

    Severity thresholds (per thesis spec):
        0.00 – 0.25  →  Low
        0.26 – 0.50  →  Moderate
        0.51 – 0.75  →  Significant
        0.76 – 1.00  →  Severe
    """
    asi_pct = asi * 100  # [0, 1] → percentage for display

    # ---- Severity classification ----
    if asi <= 0.25:
        severity    = "Low"
        badge_color = "#81c784"
        badge_bg    = "#1b3a1c"
        badge_emoji = " "
        insight = (
            "The AI's spotlight (attention) remained focused on the fake area. "
            "The attack failed to distract the AI."
        )
        conclusion = (
            "The fake object was not successfully hidden. "
            "The AI still successfully identified the forgery because its attention did not shift "
            "much (only a low shift of less than 25%)."
        )
    elif asi <= 0.50:
        severity    = "Moderate"
        badge_color = "#fff176"
        badge_bg    = "#3b2e00"
        badge_emoji = " "
        insight = (
            "The attack partially distracted the AI, moving its spotlight (attention) away from the fake area."
        )
        conclusion = (
            f"The attack successfully confused the AI. The AI's focus shifted by {asi_pct:.1f}% "
            "(which is a Moderate shift between 26% and 50%). Because the AI was looking at other "
            "parts of the image, it missed some of the fake area, dropping its accuracy."
        )
    elif asi <= 0.75:
        severity    = "Significant"
        badge_color = "#ffb74d"
        badge_bg    = "#3b1800"
        badge_emoji = " "
        insight = (
            "The attack heavily distracted the AI, moving its spotlight (attention) far away from the fake area."
        )
        conclusion = (
            f"The attack was highly effective. The AI's focus shifted by {asi_pct:.1f}% "
            "(which is a Significant shift between 51% and 75%). The AI looked at completely "
            "unrelated regions, causing it to miss the forgery almost entirely."
        )
    else:
        severity    = "Severe"
        badge_color = "#e57373"
        badge_bg    = "#3b0000"
        badge_emoji = " "
        insight = (
            "The attack completely blinded the AI, forcing its spotlight (attention) entirely off the fake area."
        )
        conclusion = (
            f"The attack was completely successful. The AI's focus shifted by {asi_pct:.1f}% "
            "(which is a Severe shift of over 75%). The AI was forced to look at irrelevant clean regions, "
            "completely hiding the fake object."
        )

    # ---- Map rating classification ----
    if asi <= 0.25:
        map_rating = "Low"
        map_color  = "#81c784"
        map_bg     = "#1b3a1c"
        map_emoji  = ""
    elif asi <= 0.50:
        map_rating = "Moderate"
        map_color  = "#fff176"
        map_bg     = "#3b2e00"
        map_emoji  = ""
    else:
        map_rating = "High"
        map_color  = "#e57373"
        map_bg     = "#3b0000"
        map_emoji  = ""

    html = f"""
<div style="border:1px solid #4a90d9;border-radius:10px;padding:18px 20px;
            background:linear-gradient(135deg,#0a1628 0%,#0d1f3c 100%);
            margin:10px 0 6px 0;">
  <!-- Title -->
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
    <strong style="color:#7ec8e3;font-size:15px;letter-spacing:.5px;">Explainability Analysis</strong>
  </div>

  <!-- Row 1: Attention-Shift Map -->
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;
              background:rgba(255,255,255,0.04);border-radius:8px;padding:10px 14px;">
    <div style="flex-grow:1; display:flex; justify-content:space-between; align-items:center;">
      <div>
        <div style="color:#90a4ae;font-size:11px;letter-spacing:.4px;text-transform:uppercase;
                    margin-bottom:2px;">Attention-Shift Map (Average Change)</div>
        <div style="color:#ffffff;font-size:18px;font-weight:700;letter-spacing:.5px;font-family:monospace;">
          |H_A − H_B| = {asi_pct:.1f}%
        </div>
        <div style="color:#90a4ae;font-size:10px;margin-top:4px;">
          Scale: Low (0%-25%) | Moderate (26%-50%) | High (>50%)
        </div>
      </div>
      <span style="display:inline-block;padding:4px 14px;border-radius:20px;
                   background:{map_bg};border:1px solid {map_color};
                   color:{map_color};font-size:13px;font-weight:700;">
        {map_rating}
      </span>
    </div>
  </div>

  <!-- Row 2: ASI -->
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;
              background:rgba(255,255,255,0.04);border-radius:8px;padding:10px 14px;">
    <div>
      <div style="color:#90a4ae;font-size:11px;letter-spacing:.4px;text-transform:uppercase;
                  margin-bottom:2px;">Attention Shift Index</div>
      <div style="color:#ffffff;font-size:22px;font-weight:700;letter-spacing:.5px;">
        {asi:.2f}
        <span style="color:#90a4ae;font-size:14px;font-weight:400;margin-left:8px;">({asi_pct:.1f}%)</span>
      </div>
    </div>
  </div>

  <!-- Row 3: Severity badge -->
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px;
              background:rgba(255,255,255,0.04);border-radius:8px;padding:10px 14px;">
    <div>
      <div style="color:#90a4ae;font-size:11px;letter-spacing:.4px;text-transform:uppercase;
                  margin-bottom:4px;">Attention Shift Severity</div>
      <span style="display:inline-block;padding:4px 14px;border-radius:20px;
                   background:{badge_bg};border:1px solid {badge_color};
                   color:{badge_color};font-size:13px;font-weight:700;">
        {severity}
      </span>
    </div>
  </div>

  <!-- Row 4: Insight -->
  <div style="background:rgba(255,255,255,0.04);border-radius:8px;padding:12px 14px;
              margin-bottom:12px;">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
      <strong style="color:#7ec8e3;font-size:12px;letter-spacing:.4px;
                     text-transform:uppercase;">Explainability Insight</strong>
    </div>
    <p style="color:#cfd8dc;font-size:13px;line-height:1.65;margin:0;">{insight}</p>
  </div>

  <!-- Row 5: Conclusion -->
  <div style="background:rgba(255,255,255,0.04);border-radius:8px;padding:12px 14px;">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
      <strong style="color:#7ec8e3;font-size:12px;letter-spacing:.4px;
                     text-transform:uppercase;">Explainability Conclusion</strong>
    </div>
    <p style="color:#cfd8dc;font-size:13px;line-height:1.65;margin:0;">
      <strong style="color:#a5d6a7;">Conclusion:</strong> {conclusion}
    </p>
  </div>
</div>
"""
    return html


# ---------------------------------------------------------------------------
# Explainability Metrics — computation functions
# ---------------------------------------------------------------------------
def compute_bdf(H_A: np.ndarray, H_B: np.ndarray,
                x: torch.Tensor, x_att: torch.Tensor,
                f1_clean: float, f1_attacked: float,
                alpha: float = 0.4, beta: float = 0.35, gamma: float = 0.25
                ) -> dict:
    """
    Black-Box Diagnostic Fidelity (BDF) — primary dynamic metric answering
    "How completely and faithfully did the framework explain the black-box AI detector's decision shift?"

    BDF = (α · ΔF1_norm + β · AF + γ · SC) × 100%

    Components:
        HOW (ΔF1_norm) : |F1_clean − F1_att| / F1_clean        (black-box deception magnitude)
        WHERE (AF)     : SpearmanCorr(|H_A−H_B|, GaussianBlur(|x−x_att|)) (spatial attention overlap)
        WHY (SC)       : |LCC(M_attr)| / |M_attr|               (attention spotlight coherence)

    Returns dict with BDF percentage, raw components, narrative text, and rating.
    """
    # --- Component 1: HOW (Deception Magnitude) ---
    delta_f1_norm = abs(f1_clean - f1_attacked) / (f1_clean + 1e-8)
    delta_f1_norm = min(delta_f1_norm, 1.0)

    # --- Component 2: WHERE (Attribution Fidelity via Gaussian Frequency Alignment) ---
    attr_shift = np.abs(H_A - H_B)
    pert_map = (x - x_att).abs().mean(dim=1, keepdim=True)
    pert_2d = pert_map[0, 0].detach().cpu().numpy()

    if pert_2d.shape != H_A.shape:
        pert_2d = cv2.resize(pert_2d, (H_A.shape[1], H_A.shape[0]),
                             interpolation=cv2.INTER_LINEAR)

    pert_smooth = cv2.GaussianBlur(pert_2d, (7, 7), sigmaX=3.0)
    attr_flat = attr_shift.flatten()
    pert_flat = pert_smooth.flatten()

    if attr_flat.std() < 1e-10 or pert_flat.std() < 1e-10:
        af = 0.0
    else:
        corr, _ = spearmanr(attr_flat, pert_flat)
        af = max(float(corr), 0.0)

    # --- Component 3: WHY (Spatial Coherence via Morphological Noise Suppression) ---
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
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary_clean, connectivity=8
        )
        if num_labels <= 1:
            sc = 0.0
        else:
            component_areas = stats[1:, cv2.CC_STAT_AREA]
            largest = float(component_areas.max())
            sc = largest / total_area

    # --- Composite BDF Score ---
    bdf = alpha * delta_f1_norm + beta * af + gamma * sc
    bdf = min(max(bdf, 0.0), 1.0)
    bdf_pct = bdf * 100.0

    # Rating
    if bdf_pct >= 76.0:
        rating, color, bg = "Excellent Fidelity", "#81c784", "#1b3a1c"
    elif bdf_pct >= 51.0:
        rating, color, bg = "Good Fidelity", "#7ec8e3", "#0d1f3c"
    elif bdf_pct >= 26.0:
        rating, color, bg = "Fair Fidelity", "#fff176", "#3b2e00"
    else:
        rating, color, bg = "Poor Fidelity", "#e57373", "#3b0000"

    # Natural Language Diagnostic Report Narrative
    narrative_how = f"The Concealer attack dropped black-box detector F1 accuracy from {f1_clean:.3f} to {f1_attacked:.3f} (Deception Magnitude: {delta_f1_norm*100:.1f}%)."
    narrative_where = f"The black-box model's spatial attention shifted away from the tampered region with {af*100:.1f}% spatial alignment between pixel edits and Grad-CAM heatmap shift."
    narrative_why = f"Invisible modifications forced the black-box model to treat tampered features as background, producing a spotlight coherence of {sc*100:.1f}%."

    return {
        "bdf": bdf, "bdf_pct": bdf_pct,
        "delta_f1_norm": delta_f1_norm, "af": af, "sc": sc,
        "rating": rating, "color": color, "bg": bg,
        "alpha": alpha, "beta": beta, "gamma": gamma,
        "narrative_how": narrative_how,
        "narrative_where": narrative_where,
        "narrative_why": narrative_why,
    }


def compute_pcs(H_A: np.ndarray, x: torch.Tensor, x_att: torch.Tensor) -> dict:
    """
    Perturbation Concentration Score (PCS) — answers
    "Were perturbations strategically placed where the detector pays attention?"

    PCS = 1 − JSD_norm(P_pert ‖ P_attn)
    """
    delta = (x - x_att).abs().mean(dim=1, keepdim=True)
    delta_np = delta[0, 0].detach().cpu().numpy()
    if delta_np.shape != H_A.shape:
        delta_np = cv2.resize(delta_np, (H_A.shape[1], H_A.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
    delta_smooth = cv2.GaussianBlur(delta_np, (7, 7), sigmaX=3.0)
    delta_flat = delta_smooth.flatten().astype(np.float64)
    attn_flat = H_A.flatten().astype(np.float64)

    eps = 1e-10
    delta_flat = delta_flat + eps
    attn_flat = attn_flat + eps
    P_pert = delta_flat / delta_flat.sum()
    P_attn = attn_flat / attn_flat.sum()

    jsd_sqrt = jensenshannon(P_pert, P_attn, base=2.0)
    jsd_val = float(jsd_sqrt ** 2)

    pcs = 1.0 - jsd_val
    pcs = min(max(pcs, 0.0), 1.0)

    if pcs >= 0.81:
        rating, color, bg = "Strategic", "#81c784", "#1b3a1c"
    elif pcs >= 0.61:
        rating, color, bg = "Focused", "#7ec8e3", "#0d1f3c"
    elif pcs >= 0.31:
        rating, color, bg = "Partial", "#fff176", "#3b2e00"
    else:
        rating, color, bg = "Random", "#e57373", "#3b0000"

    return {
        "pcs": pcs, "jsd": jsd_val,
        "rating": rating, "color": color, "bg": bg,
    }


def compute_agp(H_A: np.ndarray, H_B: np.ndarray,
                x: torch.Tensor, x_att: torch.Tensor) -> dict:
    """
    Attribution-Guided Precision (AGP) — novel metric answering
    "How precisely does the framework pinpoint WHERE the attack changed behaviour?"

    AGP = |P_attr ∩ P_pert| / |P_attr ∪ P_pert|     (IoU)
    """
    attr_diff = np.abs(H_A - H_B)
    attr_uint8 = (attr_diff / (attr_diff.max() + 1e-8) * 255).astype(np.uint8)
    _, attr_bin = cv2.threshold(attr_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    attr_mask = (attr_bin > 0)

    pert_map = (x - x_att).abs().mean(dim=1, keepdim=True)
    pert_np = pert_map[0, 0].detach().cpu().numpy()
    if pert_np.shape != H_A.shape:
        pert_np = cv2.resize(pert_np, (H_A.shape[1], H_A.shape[0]),
                             interpolation=cv2.INTER_LINEAR)
    pert_uint8 = (pert_np / (pert_np.max() + 1e-8) * 255).astype(np.uint8)
    _, pert_bin = cv2.threshold(pert_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pert_mask = (pert_bin > 0)

    intersection = float((attr_mask & pert_mask).sum())
    union = float((attr_mask | pert_mask).sum())
    agp = intersection / (union + 1e-8)

    if agp >= 0.60:
        rating, color, bg = "High", "#81c784", "#1b3a1c"
    elif agp >= 0.35:
        rating, color, bg = "Moderate", "#fff176", "#3b2e00"
    else:
        rating, color, bg = "Low", "#e57373", "#3b0000"

    return {"agp": agp, "rating": rating, "color": color, "bg": bg}


def compute_dcs(detector_model, features: np.ndarray) -> dict:
    """
    Detection Confidence Score (DCS) — novel metric answering
    "How confident is the spatial-concentration detector's classification?"

    DCS = max_k P(class = k | z)
    """
    class_labels = {0: "Clean", 1: "Local Attack", 2: "Global Attack"}
    proba = detector_model.predict_proba(features)[0]
    pred_class = int(np.argmax(proba))
    dcs = float(proba.max())

    if dcs >= 0.80:
        rating, color, bg = "High Confidence", "#81c784", "#1b3a1c"
    elif dcs >= 0.55:
        rating, color, bg = "Moderate Confidence", "#fff176", "#3b2e00"
    else:
        rating, color, bg = "Low Confidence", "#e57373", "#3b0000"

    return {
        "dcs": dcs,
        "pred_class": pred_class,
        "pred_label": class_labels.get(pred_class, "Unknown"),
        "proba": {class_labels[k]: float(proba[k]) for k in range(len(proba))},
        "rating": rating, "color": color, "bg": bg,
    }


def compute_srr(f1_clean: float, f1_attacked: float,
                f1_suppressed: float) -> dict:
    """
    Suppression Recovery Rate (SRR) — novel metric answering
    "How much detection accuracy lost to the attack does the framework recover?"

    SRR = (F1_suppressed − F1_attacked) / (F1_clean − F1_attacked + ε)
    """
    denominator = f1_clean - f1_attacked + 1e-8
    srr = (f1_suppressed - f1_attacked) / denominator
    srr = min(max(float(srr), 0.0), 1.0)

    if srr >= 0.60:
        rating, color, bg = "Strong Recovery", "#81c784", "#1b3a1c"
    elif srr >= 0.30:
        rating, color, bg = "Partial Recovery", "#fff176", "#3b2e00"
    else:
        rating, color, bg = "Minimal Recovery", "#e57373", "#3b0000"

    return {"srr": srr, "rating": rating, "color": color, "bg": bg}


# ---------------------------------------------------------------------------
# Explainability Metrics — HTML card builder
# ---------------------------------------------------------------------------
def _progress_bar(value, color, max_val=1.0):
    """Inline CSS progress bar for metric visualisation."""
    pct = min(value / max_val * 100, 100)
    return (
        f'<div style="background:rgba(255,255,255,0.08);border-radius:4px;height:8px;'
        f'margin-top:4px;overflow:hidden;">'
        f'<div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:4px;'
        f'transition:width 0.5s ease;"></div></div>'
    )


def _metric_row(label, value_str, value_num, color, show_bar=True):
    """A single metric row with label, value, optional progress bar."""
    bar = _progress_bar(value_num, color) if show_bar else ""
    return (
        f'<div style="background:rgba(255,255,255,0.04);border-radius:8px;'
        f'padding:10px 14px;margin-bottom:8px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="color:#90a4ae;font-size:11px;letter-spacing:.4px;'
        f'text-transform:uppercase;">{label}</span>'
        f'<span style="color:{color};font-size:16px;font-weight:700;'
        f'font-family:monospace;">{value_str}</span>'
        f'</div>{bar}</div>'
    )


def _badge(text, color, bg):
    """Coloured severity/rating badge."""
    return (
        f'<span style="display:inline-block;padding:4px 14px;border-radius:20px;'
        f'background:{bg};border:1px solid {color};color:{color};'
        f'font-size:12px;font-weight:700;">{text}</span>'
    )


def build_explainability_metrics_html(ess_data: dict, pcs_data: dict,
                                       agp_data: dict, dcs_data: dict,
                                       srr_data: dict | None) -> str:
    """
    Build the comprehensive Explainability Metrics HTML card displaying
    Explainability Success Score (ESS: Diagnostic Fidelity) followed by PCS, AGP, DCS, and SRR.
    """
    # --- ESS Section (Primary Dynamic Metric & Narrative Report) ---
    ess = ess_data
    ess_section = f"""
    <div style="margin-bottom:16px;background:rgba(179,157,219,0.06);border:1px solid rgba(179,157,219,0.25);border-radius:10px;padding:14px 16px;">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">
        <div style="display:flex;align-items:center;gap:10px;">
          <strong style="color:#b39ddb;font-size:14px;letter-spacing:.5px;">
            1. Explainability Success Score (ESS)</strong>
          {_badge(ess['rating'], ess['color'], ess['bg'])}
          <span style="font-size:9px;color:#b39ddb;background:rgba(179,157,219,0.15);
                padding:2px 8px;border-radius:10px;letter-spacing:.4px;">DIAGNOSTIC FIDELITY</span>
        </div>
        <div style="display:flex;align-items:center;gap:28px;">
          <div style="text-align:right;">
            <div style="font-size:14px;color:#90a4ae;text-transform:uppercase;letter-spacing:.4px;font-weight:700;">
              Mean ESS, all 2,246 test images</div>
            <div style="font-size:30px;font-weight:900;color:#90a4ae;font-family:monospace;">
              44.0%</div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:14px;color:#90a4ae;text-transform:uppercase;letter-spacing:.4px;font-weight:700;">
              Mean ESS, 772 images the Supervisor localised</div>
            <div style="font-size:30px;font-weight:900;color:#90a4ae;font-family:monospace;">
              89.2%</div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:14px;color:#b39ddb;text-transform:uppercase;letter-spacing:.4px;font-weight:700;">
              This Image</div>
            <span style="color:#b39ddb;font-size:34px;font-weight:900;font-family:monospace;">
              {ess['bdf_pct']:.1f}%
            </span>
          </div>
        </div>
      </div>
      {_metric_row('ESS (Diagnostic Fidelity Score)', f"{ess['bdf']:.4f} ({ess['bdf_pct']:.1f}%)", ess['bdf'], '#b39ddb')}

      <!-- 3-Component Breakdown Grid -->
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px;">
        <div style="background:rgba(255,255,255,0.04);border-radius:6px;padding:8px 10px;text-align:center;">
          <div style="color:#78909c;font-size:9px;text-transform:uppercase;letter-spacing:.3px;margin-bottom:2px;">
            HOW: Deception Magnitude (α={ess['alpha']})</div>
          <div style="color:#ef9a9a;font-size:14px;font-weight:700;font-family:monospace;">
            {ess['delta_f1_norm']*100:.1f}%</div>
          {_progress_bar(ess['delta_f1_norm'], '#ef9a9a')}
        </div>
        <div style="background:rgba(255,255,255,0.04);border-radius:6px;padding:8px 10px;text-align:center;">
          <div style="color:#78909c;font-size:9px;text-transform:uppercase;letter-spacing:.3px;margin-bottom:2px;">
            WHERE: Attention Overlap (β={ess['beta']})</div>
          <div style="color:#80deea;font-size:14px;font-weight:700;font-family:monospace;">
            {ess['af']*100:.1f}%</div>
          {_progress_bar(ess['af'], '#80deea')}
        </div>
        <div style="background:rgba(255,255,255,0.04);border-radius:6px;padding:8px 10px;text-align:center;">
          <div style="color:#78909c;font-size:9px;text-transform:uppercase;letter-spacing:.3px;margin-bottom:2px;">
            WHY: Spotlight Coherence (γ={ess['gamma']})</div>
          <div style="color:#a5d6a7;font-size:14px;font-weight:700;font-family:monospace;">
            {ess['sc']*100:.1f}%</div>
          {_progress_bar(ess['sc'], '#a5d6a7')}
        </div>
      </div>

      <!-- Natural Language Diagnostic Narrative Report -->
      <div style="background:rgba(255,255,255,0.03);border-radius:8px;padding:12px 14px;margin-top:10px;border-left:3px solid #b39ddb;">
        <div style="color:#7ec8e3;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.4px;margin-bottom:6px;">
          Black-Box Explanation
        </div>
        <div style="color:#cfd8dc;font-size:12px;line-height:1.6;margin-bottom:4px;">
          • <strong style="color:#ef9a9a;">HOW:</strong> {ess['narrative_how']}
        </div>
        <div style="color:#cfd8dc;font-size:12px;line-height:1.6;margin-bottom:4px;">
          • <strong style="color:#80deea;">WHERE:</strong> {ess['narrative_where']}
        </div>
        <div style="color:#cfd8dc;font-size:12px;line-height:1.6;">
          • <strong style="color:#a5d6a7;">WHY:</strong> {ess['narrative_why']}
        </div>
      </div>

      <div style="background:rgba(255,255,255,0.02);border-radius:6px;padding:8px 10px;margin-top:8px;">
        <div style="font-family:monospace;font-size:10px;color:#90a4ae;">
          ESS = (α·ΔF1<sub>norm</sub> + β·AF + γ·SC) × 100%
          &nbsp;&nbsp;|&nbsp;&nbsp;
          AF = SpearmanCorr(|H<sub>A</sub>−H<sub>B</sub>|, GaussianBlur(|x−x<sub>att</sub>|))
        </div>
      </div>
    </div>
    """

    # --- PCS Section ---
    pcs = pcs_data
    pcs_section = f"""
    <div style="margin-bottom:16px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
        <strong style="color:#80deea;font-size:13px;letter-spacing:.5px;">
          2. Perturbation Concentration Score (PCS)</strong>
        {_badge(pcs['rating'], pcs['color'], pcs['bg'])}
      </div>
      {_metric_row('PCS', f"{pcs['pcs']:.4f}", pcs['pcs'], '#80deea')}
      {_metric_row('JSD(P_pert ‖ P_attn)', f"{pcs['jsd']:.4f}", pcs['jsd'], '#f48fb1')}
      <div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:8px 10px;margin-top:4px;">
        <div style="font-family:monospace;font-size:10px;color:#90a4ae;">
          PCS = 1 − JSD<sub>norm</sub>(P<sub>pert</sub> ‖ P<sub>attn</sub>)
          &nbsp;&nbsp;|&nbsp;&nbsp;
          JSD = ½KL(P<sub>pert</sub>‖M) + ½KL(P<sub>attn</sub>‖M)
          &nbsp;&nbsp;|&nbsp;&nbsp;
          M = ½(P<sub>pert</sub> + P<sub>attn</sub>)
        </div>
      </div>
    </div>
    """

    # --- AGP Section (Novelty) ---
    agp = agp_data
    agp_section = f"""
    <div style="margin-bottom:16px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
        <strong style="color:#ffb74d;font-size:13px;letter-spacing:.5px;">
          3. Attribution-Guided Precision (AGP)</strong>
        {_badge(agp['rating'], agp['color'], agp['bg'])}
        <span style="font-size:9px;color:#ffb74d;background:rgba(255,183,77,0.15);
              padding:2px 8px;border-radius:10px;letter-spacing:.4px;">NOVEL</span>
      </div>
      {_metric_row('AGP (IoU)', f"{agp['agp']:.4f}", agp['agp'], '#ffb74d')}
      <div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:8px 10px;margin-top:4px;">
        <div style="font-family:monospace;font-size:10px;color:#90a4ae;">
          P<sub>attr</sub> = Otsu(|H<sub>A</sub>−H<sub>B</sub>|)
          &nbsp;&nbsp;|&nbsp;&nbsp;
          P<sub>pert</sub> = Otsu(|x−x<sub>att</sub>|)
          &nbsp;&nbsp;|&nbsp;&nbsp;
          AGP = |P<sub>attr</sub> ∩ P<sub>pert</sub>| / |P<sub>attr</sub> ∪ P<sub>pert</sub>|
        </div>
      </div>
    </div>
    """

    # --- DCS Section (Novelty) ---
    dcs = dcs_data
    proba_bars = ""
    for cls_name, prob in dcs["proba"].items():
        bar_color = "#81c784" if cls_name == dcs["pred_label"] else "#546e7a"
        proba_bars += (
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">'
            f'<span style="color:#90a4ae;font-size:10px;min-width:150px;">{cls_name}</span>'
            f'<div style="flex:1;background:rgba(255,255,255,0.08);border-radius:3px;height:6px;">'
            f'<div style="width:{prob*100:.1f}%;height:100%;background:{bar_color};'
            f'border-radius:3px;"></div></div>'
            f'<span style="color:#cfd8dc;font-size:11px;font-family:monospace;min-width:50px;'
            f'text-align:right;">{prob:.3f}</span></div>'
        )

    dcs_section = f"""
    <div style="margin-bottom:16px;">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
        <strong style="color:#ce93d8;font-size:13px;letter-spacing:.5px;">
          4. Detection Confidence Score (DCS)</strong>
        {_badge(dcs['rating'], dcs['color'], dcs['bg'])}
        <span style="font-size:9px;color:#ce93d8;background:rgba(206,147,216,0.15);
              padding:2px 8px;border-radius:10px;letter-spacing:.4px;">NOVEL</span>
      </div>
      {_metric_row('DCS (max P(k|z))', f"{dcs['dcs']:.4f}", dcs['dcs'], '#ce93d8')}
      <div style="background:rgba(255,255,255,0.04);border-radius:6px;padding:10px 12px;margin-top:4px;">
        <div style="color:#78909c;font-size:9px;text-transform:uppercase;letter-spacing:.3px;
                    margin-bottom:6px;">Class Probability Distribution</div>
        {proba_bars}
      </div>
      <div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:8px 10px;margin-top:4px;">
        <div style="font-family:monospace;font-size:10px;color:#90a4ae;">
          DCS = max<sub>k</sub> P(class=k | z)
          &nbsp;&nbsp;|&nbsp;&nbsp;
          z = [H(p), μ]
          &nbsp;&nbsp;|&nbsp;&nbsp;
          P(k|z) = softmax(W·z + b)<sub>k</sub>
        </div>
      </div>
    </div>
    """

    # --- SRR Section (Novelty) ---
    if srr_data is not None:
        srr = srr_data
        srr_section = f"""
        <div style="margin-bottom:4px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
            <strong style="color:#a5d6a7;font-size:13px;letter-spacing:.5px;">
              5. Suppression Recovery Rate (SRR)</strong>
            {_badge(srr['rating'], srr['color'], srr['bg'])}
            <span style="font-size:9px;color:#a5d6a7;background:rgba(165,214,167,0.15);
                  padding:2px 8px;border-radius:10px;letter-spacing:.4px;">NOVEL</span>
          </div>
          {_metric_row('SRR', f"{srr['srr']:.4f}", srr['srr'], '#a5d6a7')}
          <div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:8px 10px;margin-top:4px;">
            <div style="font-family:monospace;font-size:10px;color:#90a4ae;">
              SRR = (F1<sub>supp</sub> − F1<sub>att</sub>) / (F1<sub>clean</sub> − F1<sub>att</sub> + ε)
              &nbsp;&nbsp;|&nbsp;&nbsp;
              Clamped to [0, 1]
            </div>
          </div>
        </div>
        """
    else:
        srr_section = """
        <div style="margin-bottom:4px;">
          <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
            <strong style="color:#a5d6a7;font-size:13px;letter-spacing:.5px;">
              5. Suppression Recovery Rate (SRR)</strong>
            <span style="font-size:9px;color:#a5d6a7;background:rgba(165,214,167,0.15);
                  padding:2px 8px;border-radius:10px;letter-spacing:.4px;">NOVEL</span>
          </div>
          <div style="color:#78909c;font-size:12px;padding:6px 10px;">
            Not applicable — classified as clean (suppression not applied)
          </div>
        </div>
        """

    # --- Assemble full card ---
    html = f"""
<div style="border:1px solid #7c4dff;border-radius:10px;padding:18px 20px;
            background:linear-gradient(135deg,#0a0a1f 0%,#12103a 100%);
            margin:10px 0 6px 0;">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
    <strong style="color:#b39ddb;font-size:15px;letter-spacing:.5px;">
      Explainability Metrics Dashboard</strong>
    <span style="font-size:10px;color:#7c4dff;background:rgba(124,77,255,0.15);
          padding:3px 10px;border-radius:12px;letter-spacing:.4px;">5 METRICS</span>
  </div>
  {ess_section}
  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:12px 0;">
  {pcs_section}
  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:12px 0;">
  {agp_section}
  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:12px 0;">
  {dcs_section}
  <hr style="border:none;border-top:1px solid rgba(255,255,255,0.08);margin:12px 0;">
  {srr_section}
</div>
"""
    return html


# ---------------------------------------------------------------------------
# HTML metric card builders
# ---------------------------------------------------------------------------
def _metric_cell(label, value, color="#7ec8e3"):
    return (
        '<div style="background:rgba(255,255,255,0.05);border-radius:8px;padding:10px 12px;text-align:center;">'
        f'<div style="color:#90a4ae;font-size:10px;text-transform:uppercase;letter-spacing:.4px;margin-bottom:4px;">{label}</div>'
        f'<div style="color:{color};font-size:17px;font-weight:700;font-family:monospace;">{value}</div>'
        '</div>'
    )


def build_clean_metrics_html(f1, prec, rec, iou):
    cells = (
        _metric_cell("F1 Score", f"{f1:.4f}", "#7ec8e3")
        + _metric_cell("Precision", f"{prec:.4f}", "#80cbc4")
        + _metric_cell("Recall", f"{rec:.4f}", "#a5d6a7")
        + _metric_cell("IoU (Jaccard)", f"{iou:.4f}", "#b39ddb")
    )
    formulas = (
        '<div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:10px 12px;margin-top:10px;">'
        '<div style="color:#7ec8e3;font-size:10px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px;">'
        'Mathematical Definitions</div>'
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;">'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'F1 &nbsp;= 2TP / (2TP + FP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Precision = TP / (TP + FP)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Recall &nbsp;= TP / (TP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'IoU &nbsp;&nbsp;&nbsp;= TP / (TP + FP + FN)'
        '</div>'
        '</div>'
        '<div style="color:#78909c;font-size:10px;margin-top:5px;">'
        'TP=true positive pixels &nbsp;|&nbsp; FP=false positive pixels &nbsp;|&nbsp; FN=false negative pixels'
        '</div>'
        '</div>'
    )
    return (
        '<div style="border:1px solid #4a90d9;border-radius:8px;padding:14px 16px;'
        'background:linear-gradient(135deg,#0d1b2a 0%,#112240 100%);margin:6px 0 10px 0;">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">'
        '<strong style="color:#7ec8e3;font-size:13px;letter-spacing:.4px;">&#x2713; Clean Detection Metrics</strong>'
        '</div>'
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;">{cells}</div>'
        f'{formulas}'
        '</div>'
    )


def build_attacked_metrics_html(f1_att, f1_drop, prec_att, rec_att, iou_att, psnr, linf):
    drop_color = "#ef9a9a" if f1_drop > 50 else ("#fff176" if f1_drop > 20 else "#a5d6a7")
    psnr_str = f"{psnr:.1f} dB" if psnr != float("inf") else "inf dB"
    det_cells = (
        _metric_cell("F1 (Attacked)", f"{f1_att:.4f}", "#ef9a9a")
        + _metric_cell("F1 Drop", f"{f1_drop:.1f}%", drop_color)
        + _metric_cell("Precision", f"{prec_att:.4f}", "#ffb74d")
        + _metric_cell("Recall", f"{rec_att:.4f}", "#ff8a65")
        + _metric_cell("IoU (Jaccard)", f"{iou_att:.4f}", "#ce93d8")
    )
    imp_cells = (
        _metric_cell("PSNR", psnr_str, "#80deea")
        + _metric_cell("L-inf Perturbation", f"{linf:.5f}", "#f48fb1")
    )
    formulas = (
        '<div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:10px 12px;margin-top:10px;">'
        '<div style="color:#ef9a9a;font-size:10px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px;">'
        'Mathematical Definitions</div>'
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;">'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'F1 Drop% = (F1_clean - F1_att) / F1_clean &times; 100'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Precision = TP / (TP + FP)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Recall &nbsp;= TP / (TP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'IoU &nbsp;&nbsp;&nbsp;= TP / (TP + FP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'PSNR &nbsp;&nbsp;= 10 &middot; log&#x2081;&#x2080;(1 / MSE) &nbsp;[images in 0,1]'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'L&#x221E; &nbsp;&nbsp;&nbsp;= max&#x1D62;&#x2C7C; |x_att&#x1D62;&#x2C7C; - x&#x1D62;&#x2C7C;|'
        '</div>'
        '</div>'
        '<div style="color:#78909c;font-size:10px;margin-top:5px;">'
        'MSE = mean squared error &nbsp;|&nbsp; x = original pixel &nbsp;|&nbsp; x_att = attacked pixel'
        '</div>'
        '</div>'
    )
    return (
        '<div style="border:1px solid #e57373;border-radius:8px;padding:14px 16px;'
        'background:linear-gradient(135deg,#1c0a0a 0%,#2a1010 100%);margin:6px 0 10px 0;">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">'
        '<strong style="color:#ef9a9a;font-size:13px;letter-spacing:.4px;">&#x26A0; Attacked Detection Metrics</strong>'
        '</div>'
        f'<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-bottom:10px;">{det_cells}</div>'
        '<div style="color:#90a4ae;font-size:10px;text-transform:uppercase;letter-spacing:.4px;margin-bottom:6px;">Imperceptibility</div>'
        f'<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;">{imp_cells}</div>'
        f'{formulas}'
        '</div>'
    )


def build_detector_html(det_class, entropy, mean_mag):
    colors = {0: ("#a5d6a7", "#1b3a1c"), 1: ("#ef9a9a", "#3b0000"), 2: ("#ffb74d", "#3b1800")}
    color, bg = colors.get(det_class, ("#ffffff", "#1a1a2e"))
    label_text = ["Clean", "Local Attack", "Global Attack"][det_class]
    feat_cells = (
        _metric_cell("Spatial Entropy", f"{entropy:.4f}", "#80deea")
        + _metric_cell("Mean Magnitude", f"{mean_mag:.4f}", "#f48fb1")
    )
    formulas = (
        '<div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:10px 12px;margin-top:10px;">'
        '<div style="color:#80deea;font-size:10px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px;">'
        'Mathematical Definitions (Grad-CAM Features)</div>'
        '<div style="display:grid;grid-template-columns:1fr;gap:5px;">'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'H(p) = &minus;&sum; p&middot;log(p) &nbsp;&nbsp;'
        '[p = Grad-CAM of the image under test, normalised to sum to 1]'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        '&mu; &nbsp;= mean(H) &nbsp;&nbsp;'
        '[mean of the image\'s own Grad-CAM map]'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Input to LogReg classifier: [H(p), &mu;] &rarr; {Clean, Local, Global}'
        '</div>'
        '</div>'
        '<div style="color:#78909c;font-size:10px;margin-top:5px;">'
        'Single-pass detector: uses only the image under test (no clean reference needed). '
        'On held-out images its accuracy is 55.4% over three classes; it recognises few clean images.'
        '</div>'
        '</div>'
    )
    return (
        f'<div style="border:1px solid {color};border-radius:8px;padding:14px 16px;'
        'background:linear-gradient(135deg,#0d0d1a 0%,#12122a 100%);margin:6px 0 10px 0;">'
        '<div style="color:#90a4ae;font-size:10px;text-transform:uppercase;letter-spacing:.4px;margin-bottom:8px;">'
        'Spatial-Concentration Detector</div>'
        f'<span style="display:inline-block;padding:5px 16px;border-radius:20px;background:{bg};'
        f'border:1px solid {color};color:{color};font-size:14px;font-weight:700;margin-bottom:12px;">'
        f'{label_text}</span>'
        '<div style="color:#90a4ae;font-size:10px;text-transform:uppercase;letter-spacing:.4px;margin-bottom:6px;">'
        'Grad-CAM Features Used</div>'
        f'<div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px;">{feat_cells}</div>'
        f'{formulas}'
        '</div>'
    )


def build_suppression_html(info_text=None, f1_rec=None, prec_rec=None, rec_rec=None, iou_rec=None):
    if f1_rec is None:
        return (
            '<div style="border:1px solid #555;border-radius:8px;padding:14px 16px;'
            'background:rgba(255,255,255,0.03);margin:6px 0 10px 0;">'
            f'<div style="color:#90a4ae;font-size:13px;">{info_text}</div>'
            '</div>'
        )
    cells = (
        _metric_cell("Recovered F1", f"{f1_rec:.4f}", "#a5d6a7")
        + _metric_cell("Precision", f"{prec_rec:.4f}", "#80cbc4")
        + _metric_cell("Recall", f"{rec_rec:.4f}", "#c5e1a5")
        + _metric_cell("IoU (Jaccard)", f"{iou_rec:.4f}", "#b39ddb")
    )
    formulas = (
        '<div style="background:rgba(255,255,255,0.03);border-radius:6px;padding:10px 12px;margin-top:10px;">'
        '<div style="color:#a5d6a7;font-size:10px;text-transform:uppercase;letter-spacing:.5px;margin-bottom:6px;">'
        'Mathematical Definitions (Post-Suppression)</div>'
        '<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;">'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'F1 &nbsp;= 2TP / (2TP + FP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Precision = TP / (TP + FP)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'Recall &nbsp;= TP / (TP + FN)'
        '</div>'
        '<div style="font-family:monospace;font-size:11px;color:#cfd8dc;">'
        'IoU &nbsp;&nbsp;&nbsp;= TP / (TP + FP + FN)'
        '</div>'
        '</div>'
        '<div style="color:#78909c;font-size:10px;margin-top:5px;">'
        'Suppression: x&prime; = x_att &middot;(1&minus;R) + AvgPool(x_att) &middot;R &nbsp;&nbsp;'
        '[R = top-20% Grad-CAM region mask]'
        '</div>'
        '</div>'
    )
    return (
        '<div style="border:1px solid #66bb6a;border-radius:8px;padding:14px 16px;'
        'background:linear-gradient(135deg,#071a09 0%,#0e2b10 100%);margin:6px 0 10px 0;">'
        '<div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">'
        '<strong style="color:#a5d6a7;font-size:13px;letter-spacing:.4px;">&#x21BA; Suppression Recovery Metrics</strong>'
        '</div>'
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;">{cells}</div>'
        f'{formulas}'
        '</div>'
    )


def to_display(tensor_3hw):
    arr = tensor_3hw.detach().cpu().numpy().transpose(1, 2, 0)
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def mask_to_display(tensor):
    arr = tensor.detach().cpu()
    if arr.ndim == 3:
        arr = arr[0]
    arr8 = (np.clip(arr.numpy(), 0, 1) * 255).astype(np.uint8)
    return np.stack([arr8, arr8, arr8], axis=-1)


def heatmap_to_display(heatmap_hw):
    arr8 = (np.clip(heatmap_hw, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(arr8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
print("Loading models…")

concealer = Concealer()
joint_ckpt = torch.load(
    os.path.join(MODELS_DIR, "joint_v16_masked_r2_best.pt"), map_location="cpu"
)
concealer.load_state_dict(joint_ckpt["concealer"])
concealer.eval()

supervisor = Supervisor()
sup_ckpt = torch.load(
    os.path.join(MODELS_DIR, "supervisor_v5_balanced_checkpoint.pt"), map_location="cpu"
)
supervisor.load_state_dict(sup_ckpt["supervisor"])
supervisor.eval()

detector = joblib.load(os.path.join(MODELS_DIR, "attack_type_detector.pkl"))

print("All models loaded.")

# ---------------------------------------------------------------------------
# Manifest → dropdown choices
# ---------------------------------------------------------------------------
with open(os.path.join(DEMO_IMAGES, "manifest.json")) as f:
    MANIFEST = json.load(f)

CHOICES = [f"Image {entry['id'] + 1}" for entry in MANIFEST]


# ---------------------------------------------------------------------------
# Grad-CAM hook + two-pass Attention-Shift attribution
# hooks on supervisor.model.decoder.blocks[-1]
# ---------------------------------------------------------------------------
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


gradcam_hook = GradCAMHook(supervisor)


def compute_heatmap(supervisor, gradcam_hook, image, roi_threshold=0.5):
    """Computes a single Grad-CAM heatmap using an ROI-summed target."""
    pred = supervisor(image)
    roi_mask = (pred > roi_threshold).float()
    y_R = (pred * roi_mask).sum()

    supervisor.zero_grad()
    y_R.backward(retain_graph=True)

    weights = gradcam_hook.gradients.mean(dim=[2, 3], keepdim=True)
    cam = (weights * gradcam_hook.activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=image.shape[2:], mode='bilinear', align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, pred


# ---------------------------------------------------------------------------
# Suppression — avg_pool2d within top-20% attribution region
# ---------------------------------------------------------------------------
def suppress(x_attacked, attribution):
    threshold = np.percentile(attribution, 80)
    R = torch.from_numpy((attribution >= threshold).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    pooled = F.avg_pool2d(x_attacked, kernel_size=9, stride=1, padding=4)
    return x_attacked * (1 - R) + pooled * R


# ---------------------------------------------------------------------------
# Pipeline — split into Step 1 (baseline) / Step 2 (attack + explanation)
# ---------------------------------------------------------------------------
CLASS_LABELS = {0: "Clean", 1: "Local Attack", 2: "Global Attack"}
_to_tensor = T.ToTensor()


def _step1_tensors(x, m):
    """Step 1: clean detection + baseline heatmap. Returns (section_a_outputs, state)."""
    with torch.no_grad():
        clean_pred = torch.sigmoid(supervisor(x))

    f1_clean = compute_f1(clean_pred, m)
    prec_clean, rec_clean, iou_clean = compute_precision_recall_iou(clean_pred, m)

    H_A, _ = compute_heatmap(supervisor, gradcam_hook, x)

    state = {"x": x, "m": m, "H_A": H_A, "clean_pred": clean_pred}

    metrics_html = build_clean_metrics_html(f1_clean, prec_clean, rec_clean, iou_clean)

    section_a = (
        to_display(x[0]),
        mask_to_display(m[0]),
        mask_to_display(clean_pred[0]),
        metrics_html,
        heatmap_to_display(H_A),
    )
    return section_a, state


def step1_demo(choice):
    idx = int(choice.split()[-1]) - 1
    entry = MANIFEST[idx]

    img_np = np.array(Image.open(os.path.join(DEMO_IMAGES, entry["image"])).convert("RGB"))
    mask_t = _to_tensor(Image.open(os.path.join(DEMO_IMAGES, entry["mask"])).convert("L"))

    x = torch.from_numpy(img_np).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    m = (mask_t > 0.5).float().unsqueeze(0)

    section_a, state = _step1_tensors(x, m)
    return section_a + (None,) * 9 + (state, gr.update(interactive=True))


def step1_upload(image, mask):
    resize = T.Resize((512, 512))
    x = _to_tensor(resize(image)).unsqueeze(0)

    if mask is None:
        # The mask-gated Concealer needs the forged region. Without a mask, use the region the
        # Supervisor itself predicts; scores against it are not ground-truth scores.
        with torch.no_grad():
            m = (torch.sigmoid(supervisor(x)) > 0.5).float()
        if m.sum() < 1:
            raise gr.Error("The Supervisor finds no forged region in this image. Upload the forgery mask so the Concealer knows where to act.")
    else:
        mask_t = _to_tensor(resize(mask.convert("L")))
        m = (mask_t > 0.5).float().unsqueeze(0)

    section_a, state = _step1_tensors(x, m)
    return section_a + (None,) * 9 + (state, gr.update(interactive=True))


def _step2_tensors(state):
    """Step 2: Concealer attack + attention-shift + detection + suppression."""
    x, m, H_A, clean_pred = state["x"], state["m"], state["H_A"], state["clean_pred"]
    f1_clean = compute_f1(clean_pred, m)

    with torch.no_grad():
        x_att = torch.clamp(x + m * concealer(x), 0, 1)
        att_pred = torch.sigmoid(supervisor(x_att))

    f1_att  = compute_f1(att_pred, m)
    f1_drop = (f1_clean - f1_att) / (f1_clean + 1e-8) * 100
    prec_att, rec_att, iou_att = compute_precision_recall_iou(att_pred, m)

    # Imperceptibility metrics
    psnr = compute_psnr(x, x_att)
    linf = compute_linf(x, x_att)

    H_B, _ = compute_heatmap(supervisor, gradcam_hook, x_att)
    attr_map = np.abs(H_A - H_B)
    attr_map = (attr_map - attr_map.min()) / (attr_map.max() - attr_map.min() + 1e-8)

    # Single-pass (deployable) detector: features of the attacked image's own Grad-CAM
    p_cam    = H_B.flatten(); p_cam = p_cam / (p_cam.sum() + 1e-10) + 1e-10
    entropy  = float(-(p_cam * np.log(p_cam)).sum())
    mean_mag = float(H_B.mean())
    features = np.array([[entropy, mean_mag]])
    det_class = int(detector.predict(features)[0])

    # Build rich HTML cards
    attacked_html = build_attacked_metrics_html(
        f1_att, f1_drop, prec_att, rec_att, iou_att, psnr, linf
    )
    detector_html = build_detector_html(det_class, entropy, mean_mag)
    xai_html      = compute_asi_html(float(attr_map.mean()))

    # --- Compute Explainability Metrics ---
    bdf_data = compute_bdf(H_A, H_B, x, x_att, f1_clean, f1_att)
    pcs_data = compute_pcs(H_A, x, x_att)
    agp_data = compute_agp(H_A, H_B, x, x_att)
    dcs_data = compute_dcs(detector, features)

    if det_class == 0:
        s4_img  = None
        s4_html = build_suppression_html("Not applied — classified as clean")
        srr_data = None
    else:
        with torch.no_grad():
            sup_pred = torch.sigmoid(supervisor(suppress(x_att, attr_map)))
        f1_rec               = compute_f1(sup_pred, m)
        prec_rec, rec_rec, iou_rec = compute_precision_recall_iou(sup_pred, m)
        s4_img  = mask_to_display(sup_pred[0])
        s4_html = build_suppression_html(None, f1_rec, prec_rec, rec_rec, iou_rec)
        srr_data = compute_srr(f1_clean, f1_att, f1_rec)

    xai_metrics_html = build_explainability_metrics_html(
        bdf_data, pcs_data, agp_data, dcs_data, srr_data
    )

    return (
        to_display(x_att[0]),
        mask_to_display(att_pred[0]),
        attacked_html,
        heatmap_to_display(attr_map),
        xai_html,
        detector_html,
        s4_img,
        s4_html,
        xai_metrics_html,
    )



def step2_run(state):
    if state is None:
        raise gr.Error("Run Step 1 first.")
    return _step2_tensors(state)


def reset_section():
    """Clears Section A + Section B outputs, the State, and disables Button 2."""
    return (None,) * 14 + (None, gr.update(interactive=False))


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def _section_a_b(prefix):
    """Builds a Step 1 / Step 2 block. Must be called inside a `with gr.Tab(...)` context."""
    gr.Markdown("---\n## Step 1: Baseline Detection")
    step1_btn = gr.Button("Step 1 — Show Clean Detection", variant="primary")
    with gr.Row():
        a_orig = gr.Image(label="Original Image", type="numpy")
        a_gt   = gr.Image(label="Ground Truth Mask", type="numpy")
        a_pred = gr.Image(label="Supervisor Prediction (Clean)", type="numpy")
    gr.HTML("""
    <div style="border:1px solid #4a90d9;border-radius:8px;padding:12px 16px;background:linear-gradient(135deg,#0d1b2a 0%,#112240 100%);margin:6px 0 10px 0;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
        <strong style="color:#7ec8e3;font-size:14px;letter-spacing:.4px;">Prediction Legend</strong>
      </div>
      <div style="display:flex;gap:18px;flex-wrap:wrap;margin-bottom:8px;">
        <span style="display:flex;align-items:center;gap:6px;">
          <span style="display:inline-block;width:16px;height:16px;background:#fff;border:1px solid #555;border-radius:3px;"></span>
          <span style="color:#ffffff;font-size:13px;"><strong style='color:#ffffff;'>White Pixels</strong> — Predicted <em style='color:#ffffff;'>tampered</em> (forged)</span>
        </span>
        <span style="display:flex;align-items:center;gap:6px;">
          <span style="display:inline-block;width:16px;height:16px;background:#111;border:1px solid #555;border-radius:3px;"></span>
          <span style="color:#ffffff;font-size:13px;"><strong style='color:#ffffff;'>Black Pixels</strong> — Predicted <em style='color:#ffffff;'>authentic</em> (not tampered)</span>
        </span>
      </div>
      <p style="color:#90a4ae;font-size:12px;margin:0;">A clean baseline prediction closely matching the ground truth mask indicates the detector correctly localises the forgery before any attack.</p>
    </div>
    """)
    a_metrics = gr.HTML(value="")
    a_heat = gr.Image(label="Before Attack Heatmap (H_A)", type="numpy")

    gr.Markdown(
        """
---
### Heatmap Legend
*Applies to **Before Attack Heatmap**, **After Attack Heatmap**, and **Attention-Shift Map**.*

| Colour | Meaning |
|--------|---------|
| **Red** | High Detector Attention |
| **Orange** | Moderate-High Attention |
| **Yellow** | Moderate Attention |
| **Green** | Low Attention |
| **Blue** | Minimal or No Attention |
"""
    )

    gr.Markdown("---\n## Step 2: Attack and Explanation")
    step2_btn = gr.Button(
        "Step 2 — Run Attack and Reveal Attention Shift",
        variant="primary",
        interactive=False,
    )
    with gr.Row():
        b_att  = gr.Image(label="Anti-Forensic Image", type="numpy")
        b_pred = gr.Image(label="Attacked Prediction", type="numpy")
    b_info = gr.HTML(value="")
    gr.HTML("""
    <div style="border:1px solid #e57373;border-radius:8px;padding:12px 16px;background:linear-gradient(135deg,#1c0a0a 0%,#2a1010 100%);margin:6px 0 10px 0;">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
        <strong style="color:#ef9a9a;font-size:14px;letter-spacing:.4px;">Attacked Prediction — Explanation</strong>
      </div>
      <div style="display:flex;gap:18px;flex-wrap:wrap;margin-bottom:10px;">
        <span style="display:flex;align-items:center;gap:6px;">
          <span style="display:inline-block;width:16px;height:16px;background:#fff;border:1px solid #555;border-radius:3px;"></span>
          <span style="color:#ffffff;font-size:13px;"><strong style='color:#ffffff;'>White Pixels</strong> — Detector still flags as <em style='color:#ffffff;'>tampered</em></span>
        </span>
        <span style="display:flex;align-items:center;gap:6px;">
          <span style="display:inline-block;width:16px;height:16px;background:#111;border:1px solid #555;border-radius:3px;"></span>
          <span style="color:#ffffff;font-size:13px;"><strong style='color:#ffffff;'>Black Pixels</strong> — Forgery hidden from detector</span>
        </span>
      </div>
      <ul style="margin:0;padding-left:18px;line-height:1.7;">
        <li style="color:#ffffff;font-size:12px;">Large <strong style='color:#ffffff;'>black regions</strong> over the actual forged area indicate the adversarial attack has <strong style='color:#ef9a9a;'>successfully hidden</strong> the manipulation.</li>
        <li style="color:#ffffff;font-size:12px;"><strong style='color:#ffffff;'>Scattered white pixels</strong> outside the ground truth indicate detector confusion caused by the perturbation.</li>
        <li style="color:#ffffff;font-size:12px;">The accompanying <strong style='color:#ffffff;'>F1 Score &amp; Drop</strong> quantifies how much the attack degraded detection accuracy.</li>
      </ul>
    </div>
    """)
    with gr.Row():
        with gr.Column():
            gr.Markdown(
                """
#### Attention-Shift Legend
| Colour | Meaning |
|--------|---------|
| **Red** | Large Attention Change |
| **Yellow** | Moderate Attention Change |
| **Blue** | Little or No Attention Change |
"""
            )
            b_heat = gr.Image(label="Attention-Shift Map (|H_A − H_B|)", type="numpy")
            b_xai  = gr.HTML(value="")
        with gr.Column():
            b_det  = gr.HTML(value="")
    with gr.Row():
        with gr.Column():
            b_supp_img  = gr.Image(label="Post-Attack Evaluation", type="numpy")
            gr.HTML("""
            <div style="border:1px solid #66bb6a;border-radius:8px;padding:12px 16px;background:linear-gradient(135deg,#071a09 0%,#0e2b10 100%);margin:6px 0 10px 0;">
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <strong style="color:#a5d6a7;font-size:14px;letter-spacing:.4px;">Post-Attack Evaluation — Explanation</strong>
              </div>
              <div style="display:flex;gap:18px;flex-wrap:wrap;margin-bottom:10px;">
                <span style="display:flex;align-items:center;gap:6px;">
                  <span style="display:inline-block;width:16px;height:16px;background:#fff;border:1px solid #555;border-radius:3px;"></span>
                  <span style="color:#cfd8dc;font-size:13px;"><strong style='color:#ffffff;'>White Pixels</strong> — Regions re-identified as <em style='color:#cfd8dc;'>tampered</em> after suppression</span>
                </span>
                <span style="display:flex;align-items:center;gap:6px;">
                  <span style="display:inline-block;width:16px;height:16px;background:#111;border:1px solid #555;border-radius:3px;"></span>
                  <span style="color:#cfd8dc;font-size:13px;"><strong style='color:#ffffff;'>Black Pixels</strong> — Still below detection threshold</span>
                </span>
              </div>
              <ul style="margin:0;padding-left:18px;line-height:1.7;">
                <li style="color:#cfd8dc;font-size:12px;">A prediction that <strong style='color:#ffffff;'>closely matches the ground truth</strong> indicates successful forgery re-localisation.</li>
                <li style="color:#cfd8dc;font-size:12px;">Suppression blurs the high-attribution region identified by the Attention-Shift Map, disrupting the adversarial perturbation pattern.</li>
                <li style="color:#cfd8dc;font-size:12px;">The <strong style='color:#ffffff;'>Recovered F1 Score</strong> quantifies how well the suppression restored detection accuracy relative to the clean baseline.</li>
              </ul>
            </div>
            """)
        with gr.Column():
            b_supp_info = gr.HTML(value="")

    gr.Markdown("---\n## Explainability Metrics")
    b_xai_metrics = gr.HTML(value="")

    state = gr.State(value=None)
    section_a = [a_orig, a_gt, a_pred, a_metrics, a_heat]
    section_b = [b_att, b_pred, b_info, b_heat, b_xai, b_det, b_supp_img, b_supp_info, b_xai_metrics]
    return step1_btn, step2_btn, section_a, section_b, state


with gr.Blocks(title="TRACE — XAI Anti-Forensics Demo") as demo:
    gr.Markdown("# TRACE — XAI Anti-Forensics Demo")
    gr.Markdown(
        "Run TRACE in two steps: first reveal the clean baseline detection, then trigger the "
        "mask-gated Concealer attack and watch the attention shift, detection, and suppression unfold."
    )
    gr.Markdown(
        "**Results on the 2,246-image test set (3 seeds):** the share of forged pixels the Supervisor finds "
        "falls from 0.329 to 0.0144 with no pixels changed outside the forged region (PSNR 46.8 dB). "
        "Mean ESS is 0.440 on all test images and 0.892 on the 772 images where the Supervisor "
        "localised the forgery before the attack."
    )
    with gr.Tabs():
        with gr.Tab("Pre-loaded Examples"):
            dropdown = gr.Dropdown(choices=CHOICES, value=CHOICES[0], label="Select Image")
            step1_demo_btn, step2_demo_btn, section_a_demo, section_b_demo, demo_state = _section_a_b("demo")

        with gr.Tab("Upload Your Own"):
            with gr.Row():
                upload_img  = gr.Image(type="pil", label="Upload a forged image")
                upload_mask = gr.Image(type="pil", label="Upload its mask (optional)")
            gr.Markdown(
                "The Concealer acts only inside the forged region, so it needs the forgery mask. "
                "If no mask is uploaded, the region the Supervisor predicts is used instead, and the "
                "F1 scores are then measured against that region, not against the true forgery."
            )
            step1_up_btn, step2_up_btn, section_a_up, section_b_up, upload_state = _section_a_b("upload")

    step1_demo_btn.click(
        fn=step1_demo,
        inputs=[dropdown],
        outputs=section_a_demo + section_b_demo + [demo_state, step2_demo_btn],
    )
    step2_demo_btn.click(fn=step2_run, inputs=[demo_state], outputs=section_b_demo)
    dropdown.change(
        fn=reset_section,
        inputs=[],
        outputs=section_a_demo + section_b_demo + [demo_state, step2_demo_btn],
    )

    step1_up_btn.click(
        fn=step1_upload,
        inputs=[upload_img, upload_mask],
        outputs=section_a_up + section_b_up + [upload_state, step2_up_btn],
    )
    step2_up_btn.click(fn=step2_run, inputs=[upload_state], outputs=section_b_up)
    upload_img.change(
        fn=reset_section,
        inputs=[],
        outputs=section_a_up + section_b_up + [upload_state, step2_up_btn],
    )
    upload_mask.change(
        fn=reset_section,
        inputs=[],
        outputs=section_a_up + section_b_up + [upload_state, step2_up_btn],
    )

if __name__ == "__main__":
    demo.launch(server_port=7860, share=True)
