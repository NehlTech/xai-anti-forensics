# XAI Anti-Forensics

MPhil thesis implementation — Enhancing Robustness and Transparency in Pixel-Level Anti-Forensics: An Explainable AI Approach to Adversarial Forgery Evasion in Digital Image Forensics.

## Structure
- `data/` — `manifest.json` (the 8,981 image names with their train/test split); the images themselves are not in the repo
- `models/` — saved model checkpoints (excluded from Git, lives on Drive)
- `figures/` — all thesis figures (PNG, 300 DPI)
- `results/` — JSON results files from each notebook
- `notebooks/` — numbered Colab notebooks
- `src/` — `trace_models.py`: Concealer, target localiser and metric definitions used by `scripts/reproduce_headline.py`
- `scripts/` — dataset build, headline check, figure scripts
- `demo/` — interactive Gradio pipeline demonstration

## Reproducing the results

`REPRODUCIBILITY.md` maps every reported number to its notebook, settings, result file and checkpoint hash.

1. **Environment.** `pip install -r requirements.txt` (Python 3.11 or newer).
2. **Data.** Download CASIA v2.0 and the DEFACTO copy-move and inpainting sets from Kaggle (links in `scripts/build_dataset.py`), then run `python scripts/build_dataset.py RAW_DIR OUT_DIR`. The split used for the reported numbers is listed in `data/manifest.json`. The build script sorts directory listings, so the DEFACTO sample it draws can differ from the one used for the reported numbers. For a like-for-like check, use the `processed_dataset.zip` from the study (not redistributed here, because of the source datasets' licences; available from the author on request).
3. **Checkpoints.** The trained checkpoints are not published. Retrain the target localiser (`notebooks/colab_retrain_supervisor.ipynb`) and the Concealer (`notebooks/colab_retrain_concealer_masked.ipynb`, then `..._round2.ipynb`) with the seeds and settings in the notebooks. The SHA-256 values of the files used for the reported numbers are in `REPRODUCIBILITY.md` section 2.
4. **Headline check.** With your retrained files in `models/`, run `python scripts/reproduce_headline.py path/to/processed_dataset.zip --skip-hash-check`. It recomputes the full-test result (N = 2,246) and prints it beside the saved values, which agree within the spread between seeds, not to the last digit. On the original checkpoints a CPU run (about 80 minutes) matched the saved values to four decimals, with per-image differences under 0.0003. The per-image results of the saved run are in `results/joint_v16_masked_r2_test_results.json`.
5. **Everything else.** Run the notebooks in `notebooks/` on a Colab GPU in the order given in `REPRODUCIBILITY.md` section 3. Training is not bit-for-bit repeatable (cuDNN is not forced deterministic). Across the three seeds, recall after attack is 0.0144 ± 0.0040.

## Pipeline
00 — GitHub/Drive setup (this notebook)  
01 — Environment, datasets (Columbia, COVERAGE, CASIA v1/v2, IMD2020)  
02 — Concealer (SEAR reproduction)  
03 — Attribution module (perturbation map + supervisor Grad-CAM)  
04 — Spatial-concentration detector  
05 — Region-aware suppression  
06 — Full pipeline integration  
07 — Baselines (FGSM, BIM, MIM, AdvGAN, SEAR vs SATFL/Mantra-Net/SPAN/ANSM/ForensicsSAM)  
08 — Benchmark evaluation (white-box, black-box, retrained-defense, foundation-model-defense)  
09 — Ablation study  
10 — Final results and figures  

---

## 🎨 Color Coding & Visual Guide

The framework and demonstration interface use standardized color encodings:

### 1. Heatmaps & Attention Shift Maps (JET Colormap Gradient)
Used in **Baseline Grad-CAM ($H_A$)**, **Post-Attack Grad-CAM ($H_B$)**, and **Attention-Shift Map ($|H_A - H_B|$)**:
- 🔴 **Red**: High Detector Attention / High Attention Shift
- 🟠 **Orange**: Moderate-High Attention
- 🟡 **Yellow**: Moderate Attention / Moderate Attention Shift
- 🟢 **Green**: Low Attention
- 🔵 **Blue**: Minimal or No Detector Attention / No Attention Shift

### 2. Binary Prediction Mask Displays
- ⬜ **White Pixels (Value 1.0)**: Predicted as **Tampered / Forged** by the supervisor detector.
- ⬛ **Black Pixels (Value 0.0)**: Predicted as **Authentic / Clean** by the supervisor detector.

### 3. Metric Ratings & Severity Badges
- 🟢 **Green Badge (`#81c784` / `#a5d6a7`)**: Low Attack Severity ($\le 25\%$), Strategic Perturbation (PCS $\ge 0.81$), High AGP ($\ge 0.60$), Excellent ESS ($\ge 0.76$), Strong Recovery (SRR $\ge 0.60$), Clean State.
- 🟡 **Yellow Badge (`#fff176`)**: Moderate Attack Severity ($26\%\text{--}50\%$), Fair ESS, Partial Recovery (SRR $0.30\text{--}0.59$), Moderate AGP.
- 🟠 **Orange Badge (`#ffb74d`)**: Significant Attack Severity ($51\%\text{--}75\%$), Global Attack Signature.
- 🔴 **Red Badge (`#e57373` / `#ef9a9a`)**: Severe Attack Shift ($>75\%$), High F1 Drop ($>50\%$), Local Attack Signature, Poor ESS ($<0.26$), Low AGP ($<0.35$).
- 🔵 **Cyan / Teal Badge (`#7ec8e3` / `#80deea`)**: Baseline Detection Metrics, Good ESS, Focused PCS, High PSNR Imperceptibility ($>40$ dB).
- 🟣 **Purple / Violet Badge (`#b39ddb` / `#ce93d8`)**: Composite Metric Headers, IoU (Jaccard Index), Detection Confidence Score (DCS).

---

## 📐 Mathematical Formulas

### Core Explainability Metrics (TRACE Dashboard)

1. **Explainability Success Score (ESS)**:
   $$\text{ESS} = \alpha \cdot \Delta\text{F1}_{\text{norm}} + \beta \cdot \text{AF} + \gamma \cdot \text{SC}$$
   Default weights $\alpha=0.4, \beta=0.35, \gamma=0.25$.
   - **Attribution Fidelity (AF)**: $\text{AF} = \text{SpearmanCorr}(|H_A - H_B|, \, \text{GaussianBlur}(|x - x_{\text{att}}|))$
   - **Spatial Coherence (SC)**: $\text{SC} = \frac{|\text{LCC}(M_{\text{attr}})|}{|M_{\text{attr}}|}$, where $M_{\text{attr}} = \text{MorphOpen}(\text{Otsu}(\Delta H))$

2. **Perturbation Concentration Score (PCS)**:
   $$\text{PCS} = 1 - \text{JSD}_{\text{norm}}(P_{\text{pert}} \parallel P_{\text{attn}})$$
   $$\text{JSD}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}(P \parallel M) + \frac{1}{2} D_{\text{KL}}(Q \parallel M), \quad M = \frac{1}{2}(P + Q)$$

3. **Attribution-Guided Precision (AGP)** *(Novel)*:
   $$\text{AGP} = \frac{|P_{\text{attr}} \cap P_{\text{pert}}|}{|P_{\text{attr}} \cup P_{\text{pert}}|}$$
   where $P_{\text{attr}} = \text{Otsu}(|H_A - H_B|)$ and $P_{\text{pert}} = \text{Otsu}(|x - x_{\text{att}}|)$.

4. **Detection Confidence Score (DCS)** *(Novel)*:
   $$\text{DCS} = \max_k P(\text{class} = k \mid z), \quad z = [H(p), \mu], \quad P(k \mid z) = \text{softmax}(W \cdot z + b)_k$$
   where $H(p) = -\sum p \log(p + \varepsilon)$ is spatial entropy and $\mu = \text{mean}(|H_A - H_B|)$.

5. **Suppression Recovery Rate (SRR)** *(Novel)*:
   $$\text{SRR} = \text{clamp}\left(\frac{\text{F1}_{\text{supp}} - \text{F1}_{\text{att}}}{\text{F1}_{\text{clean}} - \text{F1}_{\text{att}} + \varepsilon}, 0, 1\right)$$

### Detection & Imperceptibility Metrics
- **F1 Score**: $\text{F1} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}$
- **IoU (Jaccard)**: $\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}$
- **Peak Signal-to-Noise Ratio (PSNR)**: $\text{PSNR} = 10 \cdot \log_{10}\left(\frac{1}{\text{MSE}}\right)$
- **Chebyshev Perturbation Magnitude**: $L_\infty = \max_{i,j} |x_{\text{att},i,j} - x_{i,j}|$

