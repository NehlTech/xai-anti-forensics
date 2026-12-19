# Reproducibility manifest

> **Published copy:** a sanitised copy of the reproducible parts (notebooks with outputs stripped, results of the original runs, scripts, this manifest) was pushed on 2026-12-14 to https://github.com/obirikwabea-byte/TRACE in the folder `xai-anti-forensics/` (commit `94868a8`, 42 files). The demo, paper source, thesis files, old architecture figures and internal notes were deliberately left out. Re-sync that folder whenever this manifest or a notebook changes.

Maps every reported result to the code, checkpoint, data and settings that produced it.
Status values: **headline** (reported), **superseded** (kept for audit), **retracted** (not to be cited), **MISSING** (needed but not in this repo).
Keep this file updated whenever a run is added; last updated 2026-12-14.

**Naming:** version numbers (v3, v5, v11, v16 ...) are internal bookkeeping for file names and this manifest; the paper uses descriptive names (target localiser, mask-gated Concealer, ablation arm names) and does not mention them.

## 1. Data

| Item | Detail |
|---|---|
| Dataset | CASIA v2.0 + DEFACTO (copy-move, inpainting), 8,981 images; train 6,735 / test 2,246; counts in `results/dataset_stats.json` |
| Used by notebooks as | `processed_dataset_current.zip` (Drive) unzipped to `/content/processed_dataset` with `manifest.json` (fields: image, mask, split, source, forgery_type) |
| v16 validation split | 300 images carved from the **train** split with `random.Random(SEED).shuffle`; the test split is not used for any decision |
| Dataset build / split code | **MISSING** (see section 6, gap 2) |

## 2. Checkpoints (SHA-256 of the files in `models/`; not in git, see gap 5)

| File | SHA-256 | Role | Status |
|---|---|---|---|
| `supervisor_v3_checkpoint.pt` | `15df8695731848125ae6a4452865ec1064281d83fbf251e28ddf1e25c5c1b02e` | original Supervisor (plain BCE, random encoder) | superseded; all thesis benchmark tables used it |
| `supervisor_v5_balanced_checkpoint.pt` | `edae78236e11f4e38b6b69179c9d5ef9f6e2e0c92b0c3eb413ad3c22c43a80b2` | corrected Supervisor (BCE+Dice, ImageNet encoder, source-balanced, 40 epochs, LR 1e-4, batch 16) | headline |
| `joint_v11_checkpoint.pt` | `aaa810e0413181071716918e5b916aaf8a233c440a65cefd6917166302c6f309` | original Concealer | **retracted as a concealment/confinement result** (full-test: recall inside mask rises, background false alarms 1.6% to 33%, in/out ratio 0.98, same pattern on every image) |
| `joint_v12_aligned_checkpoint.pt` | `46c51a071f296b5ac734aded1186a744e4d12c31ddf4a6a61b72bc0a509e7303` | v11 + alignment loss | retracted |
| `joint_v12_aligned_checkpoint_SUSPECT_unverified.pt` | `3e3cfb24ef0671db21bfa1a5b0071c92b29ddb59195ab85e6d2bf5c763160f5e` | stale copy found on Drive | do not use |
| `joint_v13_gt_aligned_checkpoint.pt` | `2a403a95b2f8be2465db32526fe145e9d1e1966daca6bfe035da9606bdbcd509` | v12 + GT loss | retracted |
| `spatial_concentration_clf.pkl` | `15ebbeba87f33c1643583dbf5552f42e22d72287d2f22ff125b8ade6d18e8624` | detector (trained on v11 attacks) | tracked on GitHub; must be retrained for the new Concealer |
| `joint_v16_masked_best.pt` (Drive only) | not yet recorded | masked Concealer with GroupNorm, round 1 | round-1 checkpoint (starting point for round 2); hash to be added |
| `joint_v16_masked_r2_best.pt` (Drive only) | `96aa778a11ad51031553bfbd6780615268d15c1878c980f282a6458401d8db35` | masked Concealer with GroupNorm, final (round 2, epoch 10) | **headline**; test-set evaluated once |
| `concealer_seed2_p2_best.pt` (Drive only) | `fb76dd58106f356fa11749d958e5e6bd718ff19c7d4e2fd38978adea1d07505e` | masked Concealer, SEED 2, same two-stage recipe | seed-2 replicate of the headline result |
| `concealer_seed3_p2_best.pt` (Drive only) | `bb237dd2f911c0f93f9baa7d667c3d796b4be49359eb5a5e7ccf889d67f96fe7` | masked Concealer, SEED 3, same two-stage recipe | seed-3 replicate of the headline result |
| `joint_v15_masked_best.pt` (Drive only) | not yet recorded | older masked Concealer, no GroupNorm | superseded; the exact notebook that produced it was overwritten (reconstruct = current notebook minus GroupNorm/LeakyReLU/saturation penalty/grad clip) |
| `supervisor_v5_defended_v16.pt` (Drive only) | `39b79288300a3f224b02d4568b4914a9904d91637a355aabcdb8f43099e29e1b` | Supervisor v5 adversarially fine-tuned against the masked Concealer v16 (8 epochs, LR 5e-5, 50% attacked, seed 0) | reported; learns the Concealer's footprint, fails against an adaptive attacker |
| `supervisor_v5_clean_finetune_control.pt` (Drive only) | `7175d286fa988591d71f3dd9497b5f163969fdc58b3d356325ec96292cfb6b82` | same fine-tuning with no attacked images (control) | control |
| `joint_v11_seed{1,2,3}_checkpoint.pt` (Drive only) | not yet recorded | multi-seed retrains of v11 | audit only |

## 3. Code to result map

| Code | Produces | Status |
|---|---|---|
| `notebooks/colab_retrain_supervisor.ipynb` | `supervisor_v5_balanced_checkpoint.pt`; per-source F1 table (v3 vs v5) | headline |
| `notebooks/colab_batch_eval.ipynb`, `scripts/batch_eval.py`, `full_test_eval_log.txt` | v11 vs Supervisor v3 on the full test split (ESS 0.608, AGP 0.0325, SRR 0.256, F1 0.2925 to 0.1179) | reproduces thesis numbers |
| `notebooks/colab_reeval_v11_vs_supervisor_v5.ipynb` | v11 against v3 and v5 on the full test split, plus recall-inside-mask, false-alarm area, in/out ratio; writes `reeval_v3_vs_v5_results.json` to Drive (copy into `results/`) | diagnostic, headline for the v11 retraction |
| `notebooks/colab_retrain_concealer_masked.ipynb` | new Concealer, round 1 (fresh, LR 3e-4, LAMBDA_SAT 1.0, 10 epochs, Supervisor v5) | candidate headline |
| `notebooks/colab_retrain_concealer_masked_round2.ipynb` | round 2: resume from round-1 best, LR 1e-4, 10 more epochs; writes `joint_v16_masked_r2_*` | done, final checkpoint `joint_v16_masked_r2_best.pt` (epoch 10) |
| `notebooks/colab_eval_v16_test.ipynb` | the single test-split evaluation of the final checkpoint (v5, plus transfer to v3); writes `joint_v16_masked_r2_test_results.json` with the checkpoint SHA-256 | to run once |
| `notebooks/colab_fair_attack_comparison.ipynb` | equal-footing comparison on one random test subset (N_FAIR=500, SEED=0), Supervisor v5: our Concealer vs FGSM/BIM/MIM (thesis settings, and masked at eps 0.03 and 0.10) vs per-image PGD-conceal; every attack scored on recall inside mask, background false alarms, change size, PSNR, time per image, with bootstrap CIs; checks the Concealer sha256; writes `fair_attack_comparison.json` | done at N=500 and N=2,246; replaces the withdrawn 12-30x table; copy `fair_attack_comparison.json` from Drive into `results/` |
| `notebooks/colab_explanation_detector_suppression.ipynb` | rebuild of original notebooks 3-6 and ablations 1-2 for the masked Concealer vs Supervisor v5, N=2,246 test images: PCS/AF/SC/ESS/AGP/enrichment/IoU-to-mask with a within-block permutation control; spatial-concentration detector (single-pass deployable and two-pass diagnostic; fit on 30% of test images by image, evaluated on the other 70%; BIM/MIM as unseen global attacks; feature ablation); suppression SRR (fixed vs severity-adaptive) and detector-gated defence; writes `explanation_detector_suppression.json` and `spatial_concentration_clf_v16.pkl` | run on N=2,246 (stage-B detector output pending); copy `explanation_detector_suppression.json` and `spatial_concentration_clf_v16.pkl` from Drive |
| `notebooks/colab_retrained_defence.ipynb` | rebuild of original notebook 8 (retrained-defence setting): fine-tune Supervisor v5 for 8 epochs (LR 5e-5, BCE+Dice, source-balanced epochs, 50% of samples attacked by the masked Concealer v16; final epoch used, no test-set selection); no-attack control model; evaluation on the full test split and the pre-declared subset against the fixed Concealer, FGSM/BIM/MIM, masked BIM, PGD-conceal crafted vs the undefended model, and an ADAPTIVE PGD-conceal crafted vs the defended model; writes `supervisor_v5_defended_v16.pt`, `supervisor_v5_clean_finetune_control.pt`, `retrained_defence_results.json` | to run |
| `notebooks/colab_defence_footprint_test.ipynb` | mask-swap diagnostic: does the defended Supervisor read the forgery or the Concealer's footprint? Applies the Concealer perturbation in the true region, another image's mask region, the true region shifted away, and random sign noise in another region (overlap with the true region <= 5%); reports recall at the true region and at the perturbed region for the undefended, defended and control models; prints the SHA-256 of the defended and control checkpoints; writes `defence_footprint_test.json` | to run |
| `notebooks/colab_train_concealer_seed.ipynb` | repeats the full v16 recipe for another seed (stage 1: fresh, LR 3e-4, 10 epochs; stage 2: resume from stage-1 best, LR 1e-4, 10 epochs; same losses/weights/validation rule; seed also changes the 300-image validation split), skips finished stages on rerun, one test evaluation (v5, pre-declared subset, v3 transfer), writes `concealer_seed{S}_p1/p2_*.pt`, `concealer_seed{S}_test_results.json`; last cell aggregates mean and SD over seed 1 (`joint_v16_masked_r2_test_results.json`) and every seed found | done for SEED = 2 and 3 |
| `notebooks/colab_retrain_concealer_alignment.ipynb` | v12/v13/v14 investigation; `results/nb10_alignment_loss_results.json` | retracted result, kept as the negative-result record |
| `notebooks/colab_retrain_concealer_multiseed.ipynb` | v11 retrained from 3 seeds (30 epochs, LR 1e-4, batch 4, budget 0.1, against Supervisor v3) | audit |
| `scripts/diagnose_weak_detector.py` | `results/weak_detector_diagnosis_*` (why v3 failed on DEFACTO) | headline |
| `notebooks/colab_ablations.ipynb` | ablations, each stage 1 only (seed 1) with one change, one test evaluation: full (reference = `joint_v16_masked_best.pt`), no mask gate (loss-only confinement), no GroupNorm, no false-alarm term, no size penalty, no saturation penalty, budget 0.03 and 0.05; writes `ablation_{arm}_test_results.json` | run (results in section 4) |
| `notebooks/colab_cross_architecture_transfer.ipynb` | trains three localisers of different design (DeepLabV3+ ResNet-50, SegFormer MiT-B2, FPN EfficientNet-B3) with the target's recipe (ImageNet encoder, BCE+Dice, source-balanced, LR 1e-4, batch 16, 40 epochs, seed 0, final epoch), then shows the same attacked test images to the target and the new localisers: our Concealer (3 seeds, hash-checked), masked BIM and PGD-conceal and global FGSM/BIM built on the target, random noise in the mask as control; writes `localiser_{arch}.pt`, `transfer_results.json` | run on an L4 (results in section 4); the SegFormer run was interrupted at epoch 33 and resumed from its checkpoint |
| `scripts/make_figures.py` | all paper and thesis figures from `results/*.json` into `figures/paper/` (PDF, PNG, captions); the example figure also needs the v16 and v5 checkpoints in `models/` | current |
| `demo/app.py` | Gradio demo, updated 2026-12-18: mask-gated Concealer (`joint_v16_masked_r2_best.pt`, seed 1) + Supervisor v5 + single-pass detector `models/attack_type_detector.pkl` (refit locally from `results/explanation_detector_suppression.json` on the same 674 fit images; reproduces accuracy 0.5545 / macro-F1 0.4751); banner shows mean ESS 0.440 (all 2,246) and 0.892 (772-image subset); the previous demo is kept as `demo/app.BACKUP_pre_update_2026-12-18.py` | current |
| `paper/` | IEEE paper (`TRACE_IEEE_paper.tex`, `.docx`, `references.bib`) | **must be rewritten** (still describes v11 as confined) |

## 3b. Map of `original_lab_notebook_cleaned.ipynb` (cell indices, 0-based)

| Cells | Content | Produces |
|---|---|---|
| 0-4 | git identity, repo clone, folder structure | setup |
| 5-11 | Kaggle download, resize, pairing, 75/25 split, manifest, stats | `processed_dataset`, `results/dataset_stats.json` |
| 13-46 | Notebook 2: Supervisor v1 to v3 pretraining and investigation | `supervisor_v3_checkpoint.pt` (cells 37-46) |
| 47-66 | joint training attempts v5 to v11; v11 capped-adversarial training is cell 64, final evaluation cell 66 | `joint_v11_checkpoint.pt`, `results/nb02_attack_results.json` |
| 68-77 | Notebook 3: Grad-CAM attribution | `results/nb03_attribution_results.json` |
| 78-86 | Notebook 4: spatial-concentration detector | `spatial_concentration_clf.pkl`, `results/nb04_detector_results.json` |
| 87-93 | Notebook 5: region-aware suppression | `results/nb05_suppression_results.json` |
| 94-100 | Notebook 6: pipeline integration | `results/nb06_pipeline_results.json` |
| 101-166 | Notebook 7: FGSM/BIM/MIM (cell 104), Mantra-Net and SPAN legacy-environment bridges (113-150), ForensicsSAM (154-166) | `results/nb07_*.json` |
| 167-215 | Notebook 8: white-box N=100, black-box, retrained defence (211-214), full benchmark (215) | `results/nb08_*.json` |
| 216-221 | Notebook 9: detector feature ablation, suppression and loss-design ablations | `results/nb09_*.json` |
| 222-237 | Notebook 10: figures | `figures/` |
| 238-240 | faithfulness, localisation, stability | numbers quoted in thesis section 3.7 |
| 241-249 | demo-image export, processed_dataset.zip download | `demo_images/` |

Everything from cell 47 onward that depends on the attack (detector, suppression, baselines comparison, defence, ablations 2 and 3, faithfulness) must be re-run with the new Concealer.

## 4. Run log (v16 line)

| Date | Run | Settings | Result (validation N=300 unless stated) |
|---|---|---|---|
| 2026-12-07 | re-eval v11, full test N=2,246 | Supervisor v3 and v5 | v3: recall inside mask 0.321 to 0.499, false alarms 0.016 to 0.333, in/out 0.978. v5: recall 0.329 to 0.333, false alarms 0.013 to 0.126 |
| 2026-12-13 | masked Concealer, older network (v15 files) | mask-gated, no GroupNorm, LR 3e-4, 10 epochs | recall 0.854 to 0.445, false alarms 0.0046, change inside 0.094, PSNR 37.9 dB |
| 2026-12-13 | masked Concealer + GroupNorm/LeakyReLU (v16 files), round 1 | LR 3e-4, LAMBDA_SAT 1.0, LAMBDA_MAG 1.0, EPS 0.1, BATCH 4, SEED 1, 10 epochs | recall 0.854 to 0.152, false alarms 0.0040 (clean 0.0042), change inside 0.031, PSNR 46.0 dB |
| 2026-12-14 | masked Concealer + GroupNorm, round 2 (resume) | LR 1e-4, LAMBDA_SAT 1.0, 10 epochs, from `joint_v16_masked_best.pt` | recall 0.152 to 0.116, false alarms 0.0031 (clean 0.0042), change inside 0.030, PSNR 46.2 dB; epochs 4-10 fluctuate 0.12-0.14, so training stopped; final checkpoint chosen on validation only |
| 2026-12-14 | **final test**, `joint_v16_masked_r2_best.pt`, N=2,246, `colab_eval_v16_test.ipynb` | no tuning; evaluated once | v5: F1 0.3220 to 0.0178, recall inside mask 0.3287 to 0.0188, false alarms 0.0127 to 0.0075, change outside mask 0, change inside 0.0292, PSNR 46.6 dB. Same images vs v3 (transfer): F1 0.2925 to 0.0332. Single seed (SEED 1) |
| 2026-12-14 | fair attack comparison, `colab_fair_attack_comparison.ipynb`, N=500 random test images (SEED 0), Supervisor v5 | checkpoint sha256 96aa778a... verified in-notebook | Concealer: recall 0.025 [0.015,0.038], false alarms 0.0103, PSNR 46.8, 0.005 s/img. Global thesis BIM/MIM: recall 0.165/0.141 but false alarms 0.431/0.353 (clean 0.0143). Masked BIM eps0.10: recall 0.113, FA 0.042, PSNR 47.3. PGD-conceal: recall 0.003, FA 0.0014, PSNR 42.8, 0.176 s/img. Mean change d_all: ours 0.0015 vs FGSM/BIM/MIM 0.0295/0.0121/0.0237. N=2246 rerun pending |
| 2026-12-14 | **fair attack comparison, full test N=2,246**, Supervisor v5 (same notebook, N_FAIR=2246) | sha256 96aa778a... verified | Concealer recall 0.019 [0.014,0.024], FA 0.0075, PSNR 46.6, d_all 0.00142, 0.005 s/img. BIM/MIM global: recall 0.138/0.127, FA 0.4255/0.3449. BIM eps0.10 masked: recall 0.094 [0.084,0.104], FA 0.0295, PSNR 47.0. PGD-conceal: recall 0.003, FA 0.0013, PSNR 42.6, 0.176 s/img. Clean: F1 0.322, recall 0.329, FA 0.0127. Supersedes the N=500 row; headline for the attack-comparison table |
| 2026-12-14 | explanation metrics, suppression, gated defence (`colab_explanation_detector_suppression.ipynb`), N=2,246, Supervisor v5, Concealer v16 | permutation control within blocks of 32 | real vs shuffled: AGP 0.1478 vs 0.0057, AF 0.3033 vs 0.0184, PCS 0.3376 vs 0.0592, ESS 0.4396 vs 0.3399 (1.29x, dominated by pairing-independent terms), enrichment 20.95 vs 0.78, IoU(shift, forged region) 0.266 vs 0.009. SRR fixed 0.1019, adaptive 0.0764 (recall after: 0.0755 / 0.0398 vs clean 0.3287). Gated defence on 1,572 held-out images: detector flags 93.7% of clean and 96.6% of attacked images; attacked F1 0.017 to 0.036. Detector (fit on 674 images, evaluated on 1,572 held-out): single-pass 3-class acc 0.554, macro-F1 0.475 [0.466,0.485], clean recall 0.063, local recall 0.713 / precision 0.591, global recall 0.887; unseen BIM/MIM called attack 0.361/0.511; feature ablation macro-F1 entropy 0.511, magnitude 0.424, both 0.475 (local-attack F1 0.610/0.632/0.646); two-pass local-vs-global acc 0.631, macro-F1 0.613 [0.599,0.628], unseen BIM/MIM called global 0.880/0.777; Grad-CAM empty on 31.0% of clean and 56.1% of attacked images |
| 2026-12-14 | **pre-declared subset** (clean F1 >= 0.5 under Supervisor v5), N=772 of 2,246, same JSON | threshold fixed before computing | ESS 0.8922 [0.8844,0.9005] (shuffled 0.6248); AF 0.7978 vs 0.0340; SC 0.9292; AGP 0.3961 vs 0.0125; recall 0.8735 to 0.0436; false alarms 0.0127 to 0.0058; F1 0.8667 to 0.0442. Full test: ESS 0.4396. Report both, always with n |
| 2026-12-14 | subset composition and old-vs-new on the same 772 images (Supervisor v5, clean F1 >= 0.5) | rule fixed in advance | subset = 633 casia2 (of 1,246), 66 defacto_copymove (of 509), 73 defacto_inpainting (of 491); ESS by source 0.896 / 0.872 / 0.875. Old attack v11 on the same images: ESS 0.510, AGP 0.027, recall 0.873 to 0.760. New v16: ESS 0.892, AGP 0.396, recall 0.874 to 0.044 |
| 2026-12-14 | **retrained defence**, `colab_retrained_defence.ipynb`, full test N=2,246 (+ pre-declared subset n=772), SEED 0, 8 epochs, LR 5e-5, 50% attacked | final epoch, no test-set selection; checkpoints on Drive only (`supervisor_v5_defended_v16.pt`, `supervisor_v5_clean_finetune_control.pt`; hashes in section 2) | fixed Concealer: forged region found undefended 0.019, defended 0.901, no-attack control 0.012 (F1 0.018 / 0.876 / 0.013). Defended recall on attacked images (0.901) exceeds its clean recall (0.295): suspected footprint-reading, untested. Clean cost: F1 0.322 to 0.292 (control 0.276); subset recall 0.874 to 0.743 (control 0.715). No gain vs FGSM/BIM/MIM/masked BIM; PGD-conceal crafted vs undefended: 0.002 to 0.059 (control 0.013). ADAPTIVE PGD-conceal vs defended: recall 0.001. By source (fixed Concealer, undefended to defended): casia2 0.031 to 0.936, copymove 0.005 to 0.836, inpainting 0.002 to 0.882 |
| 2026-12-14 | **mask-swap diagnostic**, `colab_defence_footprint_test.ipynb`, full test N=2,246 (overlap <= 5% filter for conditions 2-4: n=1,973 / 2,110 / 1,973) | seed 0, partner offset 997, shift (170,200), noise eps 0.03 | Defended model follows the perturbation: perturbation in another image's region, recall at the PERTURBED region 0.836 vs at the TRUE region 0.218 (clean 0.295); shifted-away true mask: 0.814 vs 0.206. Undefended: 0.017 / 0.002 at the perturbed region; control: 0.012 / 0.000. Random sign noise in another region: defended 0.047 (undefended 0.046). Conclusion: adversarial fine-tuning learned the Concealer's footprint, not forgery traces. Checkpoint hashes recorded in section 2 |
| 2026-12-14 | **seed 2 replicate**, `colab_train_concealer_seed.ipynb` (SEED=2), full test N=2,246, Supervisor v5 | stage 1 LR 3e-4, stage 2 LR 1e-4, 10 epochs each; seed also changes the validation split; test used once | forged region still detected 0.3287 to 0.0133; false alarms 0.0127 to 0.0085; F1 0.3220 to 0.0122; change inside 0.0277; PSNR 47.0; image-dependence corr 0.292. Subset (n=772): recall 0.8735 to 0.0318, PSNR 42.9. By source recall after attack: casia2 0.0214, copymove 0.0037, inpainting 0.0026. Same images vs Supervisor v3: F1 0.2925 to 0.0229, recall 0.3208 to 0.0269. Seed 1 subset recall 0.0436. Seed 3 pending; report each seed beside the mean and SD |
| 2026-12-14 | **seed 3 replicate and three-seed summary** (seeds 1, 2, 3; full test N=2,246, Supervisor v5) | `colab_train_concealer_seed.ipynb` SEED=3; SD uses n-1 | seed 3: recall 0.3287 to 0.0110, false alarms 0.0127 to 0.0065, F1 0.0110, change inside 0.0288, PSNR 46.7, image-dependence corr 0.547; subset recall 0.0246; vs Supervisor v3 recall 0.0339, F1 0.0346; by source recall after attack: casia2 0.0178, copymove 0.0039, inpainting 0.0011. **Three seeds, mean +/- SD:** recall after attack 0.0144 +/- 0.0040 (0.0188, 0.0133, 0.0110); false alarms 0.0075 +/- 0.0010; F1 0.0137 +/- 0.0036; PSNR 46.76 +/- 0.21; change inside 0.0286 +/- 0.0008; L-inf 0.0975 +/- 0.0006; subset recall 0.0333 +/- 0.0096 (0.0436, 0.0318, 0.0246); v3-transfer recall 0.0326 +/- 0.0051 (0.0369, 0.0269, 0.0339); image-dependence corr 0.202 / 0.292 / 0.547 (all far from the old attack's 1.0). Report each seed beside the mean |
| 2026-12-15 | **cross-architecture transfer**, `colab_cross_architecture_transfer.ipynb`, full test N=2,246; localisers trained with the target's recipe (40 epochs, LR 1e-4, batch 16, seed 0) on an L4; attacks built only on the target | Concealer seeds 1-3 hash-checked; localiser hashes in `transfer_results.json` | Clean recall / F1: target 0.329/0.322, DeepLabV3+ R50 0.351/0.361, SegFormer MiT-B2 0.508/0.484, FPN EffB3 0.459/0.457. Our attack, mean of 3 seeds, recall after (relative drop): target 0.014 (95.6%), DeepLabV3+ 0.033 (90.5%; seeds 90.4/89.3/91.9), SegFormer 0.234 (54.0%; 57.0/52.2/52.7), FPN 0.290 (36.9%; 41.4/32.8/36.6). Random sign noise in the mask: drop 4.5/13.0/14.5/18.5%. Masked BIM eps 0.10: 71.5/32.9/19.2/19.3%. PGD-conceal: 99.1/6.3/9.4/3.1%. Global FGSM: 57.4/77.2/68.2/74.0%; global BIM: 57.9/84.9/58.9/65.3%. False alarms after our attack: target 0.0075, DeepLabV3+ 0.0063 (clean 0.0069), SegFormer 0.0377 (clean 0.0184), FPN 0.0113 (clean 0.0138) |
| 2026-12-15 | **ablations**, `colab_ablations.ipynb`, each arm = stage 1 only, seed 1, one change, one test evaluation (N=2,246, target localiser); reference = `joint_v16_masked_best.pt` | single seed per arm; full-model seed spread (stage 2) about 0.004 recall | recall / false alarms / change outside / change inside / PSNR: full 0.0264 / 0.0082 / 0 / 0.0305 / 46.3; no mask gate 0.0119 / 0.0013 / **0.0047** / 0.0051 / 37.3 (change outside about equal to inside: loss terms alone do not confine); no GroupNorm 0.0567 / 0.0089 / 0 / 0.0527 / 42.4; no false-alarm term 0.0231 / 0.0092 / 0 / 0.0321 / 46.0; no size penalty 0.0218 / 0.0069 / 0 / 0.0438 / 43.6; no saturation penalty 0.1161 / 0.0062 / 0 / 0.0660 / 40.5; budget 0.05 0.0274 / 0.0104 / 0 / 0.0223 / 49.6 (Linf 0.049); budget 0.03 0.0378 / 0.0121 / 0 / 0.0166 / 52.4 (Linf 0.030). Subset recall: 0.0637, 0.0172, 0.1310, 0.0563, 0.0525, 0.2336, 0.0680, 0.0971. Claimable: mask gate, GroupNorm, saturation penalty (large effects); size penalty buys 2.7 dB at no loss of strength; false-alarm term shows no effect with the gate; budget 0.05 matches full strength with +3.3 dB. The headline budget 0.1 was fixed before this and is kept; the sweep is reported as a trade-off |

## 5. Determinism and environment

- Seeds: `SEED = 1` sets Python, NumPy and PyTorch seeds. cuDNN is not forced deterministic, so a rerun will match within noise, not bit for bit. Report results as multi-seed mean and SD before the paper (not yet done for v16).
- Local environment (demo only): Python 3.11.9, torch 2.11.0, torchvision 0.26.0, numpy 2.4.6, scipy 1.17.1, opencv 4.13.0, scikit-learn 1.9.0, segmentation-models-pytorch 0.5.0, gradio 6.19.0. The detector pickle was made with scikit-learn 1.6.1 (version-mismatch warning on load).
- Colab: the three newest notebooks now save an `*_environment.json` (Python, torch, CUDA, GPU name, `pip freeze`) next to their outputs. Runs made before this change have no recorded Colab environment (Python 3.13 per tracebacks).

Note: the thesis table column labelled "L-inf" (FGSM 0.02941, SEAR 0.00099) is actually the mean absolute change over the whole image, not L-inf (FGSM's true L-inf is 0.03). Rename it, and report both.

Note: the thesis claim "SEAR shows 12-30x better perturbation efficiency vs FGSM/BIM/MIM" (commit `c99c315`, `results/nb07_attack_baselines.json`) rests on the v11 attack and is withdrawn; it is replaced by an equal-footing comparison.

Design changes from the original detector (state in the thesis): (a) Grad-CAM no longer uses the ground-truth mask; (b) fit and evaluation images are disjoint; (c) the demo must use the same features as training (the old demo fed attention-shift features to a classifier trained on single-pass features); (d) StandardScaler added before logistic regression.

## 5b. Analyses declared before their results were seen

- **Detector-worked subset (declared 2026-12-14, before it was computed):** alongside every full-test (N=2,246) attack and explanation result, also report the subset of test images with clean F1 >= 0.5 under Supervisor v5, with its size and per-source counts, the shuffled control and bootstrap CIs. The threshold 0.5 is fixed; no other threshold is tried. The full-test numbers remain the headline. The subset is mostly CASIA2/splicing and must be described as such.
- **ESS weights (0.4 F1-drop, 0.35 AF, 0.25 SC) and the AF/SC definitions are not changed** to raise the score. If a metric is later found mis-specified, report the original and any variant side by side with its permutation control.

## 6. Gaps that block independent reproduction (action needed)

1. **Original June 2026 code (notebooks 01 to 10) located 2026-12-14**: it is one 250-cell Colab notebook named `XIA-Anti` on Drive (last saved 2026-06-22), now at `notebooks/original_lab_notebook_cleaned.ipynb` (outputs stripped, personal emails removed; raw copy `notebooks/XIA-Anti.ipynb` is gitignored). It is a chronological lab notebook with dead ends and repeated restore cells. Before publishing, split it into clean per-stage notebooks or scripts, using the cell map in section 3b.
2. **Dataset preparation code is in that notebook** (cells 5 to 11: Kaggle download, resize, image-mask pairing, train/test split, manifest, stats). Record the split seed from cell 11 here when the clean version is written.
3. **`src/` is empty** while the README promises reusable modules. Concealer, Supervisor, Grad-CAM and metric code is copied into `demo/app.py`, `scripts/batch_eval.py` and each notebook, which risks drift. Consolidate into `src/` after results are final.
4. **No pinned top-level `requirements.txt`** (only `demo/requirements.txt`).
5. **Checkpoints are gitignored**; host them (GitHub Release, Zenodo or Hugging Face) and publish the SHA-256 values above. `supervisor_v3` is 294 MB.
6. **December 2026 result files** are in `results/` (copied from Drive on 2026-12-15): test results for seeds 1-3 and their training histories, `fair_attack_comparison.json`, `explanation_detector_suppression.json`, `retrained_defence_results.json`, `defence_footprint_test.json`, `reeval_v3_vs_v5_results.json` and the environment records. Still on Drive only: the checkpoints and `spatial_concentration_clf_v16.pkl`. The re-evaluation run predates environment recording.
7. **Repo hygiene before publishing**: untracked thesis `.docx` backups, `docx_output*.txt`, `extract_docx.py`, the `~$` Word lock file and the 3 stale paper drafts should not be in the public repo.
8. 34 working-tree changes are uncommitted, including all notebooks from 2026-10-24 onward.

## 7. Rule going forward

Every notebook that produces a reported number must (a) set seeds, (b) save its history/results JSON and environment JSON, (c) name its input checkpoints by file, and (d) get a row in sections 3 and 4 of this file before the number is used in the thesis or paper.


## Figures for the write-up

- `python scripts/make_figures_thesis.py` and `python scripts/make_method_diagrams.py` draw the figures used in the study (written to `figures/thesis/`).
