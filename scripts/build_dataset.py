"""Build the processed dataset (512x512 image/mask pairs, manifest, 75/25 split).

Same steps and settings as cells 5-11 of notebooks/original_lab_notebook_cleaned.ipynb:
  * sources: CASIA v2.0 (all pairs), DEFACTO copy-move (2,000 sampled), DEFACTO inpainting (2,000 sampled)
  * images resized to 512x512 (bilinear, JPEG quality 90), masks to 512x512 (nearest, PNG, mode L)
  * random.seed(42) before the two samples and again before the shuffle; first 75% train, rest test

Raw data (download first, not redistributed here):
  CASIA v2.0     kaggle datasets download -d divg07/casia-20-image-tampering-detection-dataset
  DEFACTO copy   kaggle datasets download -d defactodataset/defactocopymove
  DEFACTO inpaint kaggle datasets download -d defactodataset/defactoinpainting

Usage:
  python scripts/build_dataset.py RAW_DIR OUT_DIR
  (RAW_DIR holds casia2/, defacto_copymove/, defacto_inpainting/ as unzipped from Kaggle)

The original run listed directories with os.listdir (filesystem order). This script sorts the listing so the
result is deterministic. The sorted order can differ from the original filesystem order, so the sampled DEFACTO
subset and the split may not be identical to the one used for the reported numbers. The split used for the
reported numbers is data/manifest.json (image names and train/test labels); scripts/reproduce_headline.py checks
against it. Counts must match results/dataset_stats.json (8,981 total; 6,735 train; 2,246 test).
"""
import json, os, random, sys
from collections import Counter
from PIL import Image

SAMPLE_PER_CATEGORY = 2000
TARGET_SIZE = (512, 512)


def ls(d):
    return sorted(os.listdir(d))


def casia_pairs(raw):
    tp = f"{raw}/casia2/CASIA2/Tp"
    gt = f"{raw}/casia2/CASIA2/CASIA 2 Groundtruth"
    out = []
    for f in ls(tp):
        stem = os.path.splitext(f)[0]
        g = os.path.join(gt, f"{stem}_gt.png")
        if os.path.exists(g):
            out.append({"image": os.path.join(tp, f), "mask": g,
                        "forgery_type": "splicing" if "_D_" in f else "copy-move", "source": "casia2"})
    return out


def defacto_pairs(img_dir, mask_dir, ftype, source):
    masks = {os.path.splitext(f)[0]: f for f in ls(mask_dir)}
    out = []
    for f in ls(img_dir):
        stem = os.path.splitext(f)[0]
        if stem in masks:
            out.append({"image": os.path.join(img_dir, f), "mask": os.path.join(mask_dir, masks[stem]),
                        "forgery_type": ftype, "source": source})
    return out


def resized(pairs, sub, prefix, out_root):
    od = f"{out_root}/{sub}"
    os.makedirs(f"{od}/images", exist_ok=True)
    os.makedirs(f"{od}/masks", exist_ok=True)
    man = []
    for i, p in enumerate(pairs):
        ni, nm = f"{prefix}_{i:05d}.jpg", f"{prefix}_{i:05d}.png"
        Image.open(p["image"]).convert("RGB").resize(TARGET_SIZE, Image.BILINEAR).save(f"{od}/images/{ni}", "JPEG", quality=90)
        Image.open(p["mask"]).convert("L").resize(TARGET_SIZE, Image.NEAREST).save(f"{od}/masks/{nm}", "PNG")
        man.append({"image": f"{sub}/images/{ni}", "mask": f"{sub}/masks/{nm}",
                    "forgery_type": p["forgery_type"], "source": p["source"]})
    return man


def main(raw, out):
    random.seed(42)
    casia = casia_pairs(raw)
    cm = defacto_pairs(f"{raw}/defacto_copymove/copymove_img/img",
                       f"{raw}/defacto_copymove/copymove_annotations/probe_mask", "copy-move", "defacto_copymove")
    ip = defacto_pairs(f"{raw}/defacto_inpainting/inpainting_img/img",
                       f"{raw}/defacto_inpainting/inpainting_annotations/probe_mask", "removal", "defacto_inpainting")
    cm_s = random.sample(cm, min(SAMPLE_PER_CATEGORY, len(cm)))
    ip_s = random.sample(ip, min(SAMPLE_PER_CATEGORY, len(ip)))
    print(f"CASIA {len(casia)} | copy-move sampled {len(cm_s)} of {len(cm)} | inpainting sampled {len(ip_s)} of {len(ip)}")
    man = resized(casia, "casia2", "casia", out) + resized(cm_s, "defacto_copymove", "defcm", out) \
        + resized(ip_s, "defacto_inpainting", "defip", out)
    random.seed(42)
    random.shuffle(man)
    k = int(0.75 * len(man))
    for i, e in enumerate(man):
        e["split"] = "train" if i < k else "test"
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=2)
    stats = {"total": len(man), "train": k, "test": len(man) - k,
             "by_forgery_type": dict(Counter(m["forgery_type"] for m in man)),
             "by_source": dict(Counter(m["source"] for m in man))}
    json.dump(stats, open(f"{out}/dataset_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))
    ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "manifest.json")
    if os.path.exists(ref):
        r = {e["image"]: e["split"] for e in json.load(open(ref))}
        mine = {e["image"]: e["split"] for e in man}
        same = sum(1 for k2, v in mine.items() if r.get(k2) == v)
        print(f"Agreement with data/manifest.json (same name and split): {same} of {len(mine)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
