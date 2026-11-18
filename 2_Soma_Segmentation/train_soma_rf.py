"""
train_soma_rf.py
================
Trains two random-forest soma classifiers (one for pre-expansion, one for
post-expansion images) from napari label files.

Training data: every image in TRAIN_DIRS that has a matching label file
    <image name> - Labels.tif
in the same folder (napari's default name when you save a Labels layer).

Retraining loop:
    1. predict_soma_rf.py writes "<image> - Labels.tif" for new images
    2. correct those labels in napari and save them (same name)
    3. add that folder to TRAIN_DIRS (or copy image + label into Manual) and run this again

Requires: numpy scipy scikit-image scikit-learn tifffile pandas openpyxl joblib
    pip install scikit-learn openpyxl
"""
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from skimage.transform import resize

import soma_seg_core as core
import script_config

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Settings are read from train_soma_rf.json (same folder). The values below are
# only the defaults used to create that file the first time.
DEFAULTS = {
    # Folders that contain images + "<image> - Labels.tif" files
    "TRAIN_DIRS": ["F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Manual"],
    # Where the trained models are saved
    "MODEL_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Models",
    # Optional Excel file with per-file voxel sizes (sheet "voxel_sizes"); may be missing
    "SHEET": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs/soma_counts.xlsx",
    # Default voxel sizes [x, y, z] in µm. Z-steps are not stored in the TIFFs.
    "VOXEL_SIZE_PRE": [0.2076, 0.2076, 1.0],
    "VOXEL_SIZE_POST": [0.229, 0.229, 1.0],
    # Working-grid voxel size (µm, isotropic); a soma should be ~50-75 voxels across
    "WORK_VOXEL_UM_PRE": 0.21,
    "WORK_VOXEL_UM_POST": 0.92,
    # Clean masks in memory before training (eraser leftovers, soma count from name, holes)
    "CLEAN_MASKS": True,
    # Soma and background voxels sampled per image, and number of trees
    "SAMPLES_PER_CLASS_PER_IMAGE": 60000,
    "N_TREES": 150,
    # Leave-one-out accuracy test before the final training (slower)
    "EVALUATE": True,
}
cfg = script_config.load_config(__file__, DEFAULTS)
TRAIN_DIRS = [Path(p) for p in cfg["TRAIN_DIRS"]]
MODEL_DIR = Path(cfg["MODEL_DIR"])
SHEET = Path(cfg["SHEET"]) if cfg["SHEET"] else None
VOXEL_SIZE_PRE = tuple(cfg["VOXEL_SIZE_PRE"])
VOXEL_SIZE_POST = tuple(cfg["VOXEL_SIZE_POST"])
WORK_VOXEL_UM_PRE = float(cfg["WORK_VOXEL_UM_PRE"])
WORK_VOXEL_UM_POST = float(cfg["WORK_VOXEL_UM_POST"])
CLEAN_MASKS = bool(cfg["CLEAN_MASKS"])
SAMPLES_PER_CLASS_PER_IMAGE = int(cfg["SAMPLES_PER_CLASS_PER_IMAGE"])
N_TREES = int(cfg["N_TREES"])
EVALUATE = bool(cfg["EVALUATE"])

# ==============================================================================

rng = np.random.default_rng(0)


def collect_pairs():
    items = []
    for d in TRAIN_DIRS:
        for img in sorted(Path(d).glob("*.tif")):
            if core.is_label_file(img):
                continue
            lab = core.label_path_for(img)
            if lab.exists():
                items.append((img, lab))
            else:
                print(f"  (no labels, skipped) {img.name}")
    return items


def voxel_for(img, voxels):
    return voxels.get(img.stem, VOXEL_SIZE_PRE if core.is_pre(img) else VOXEL_SIZE_POST)


def build(img, lab_path, voxels):
    pre = core.is_pre(img)
    target = WORK_VOXEL_UM_PRE if pre else WORK_VOXEL_UM_POST
    raw, work, F = core.prepare(img, voxel_for(img, voxels), target)
    lab = core.load_volume(lab_path)
    if lab.shape != raw.shape:
        raise ValueError(f"Label shape {lab.shape} != image shape {raw.shape} for {img.name}")
    if CLEAN_MASKS:
        lab, notes = core.clean_mask(lab.astype(np.int64), core.soma_count_from_name(img))
        for t in notes:
            print(f"      mask cleaning: {t}")
    lab_w = resize(lab, work.shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)
    return dict(img=img, pre=pre, target=target, raw=raw, lab=lab.astype(np.int32),
                F=F, lab_w=lab_w, n=int(len(np.unique(lab)) - 1))


def sample(d, k=SAMPLES_PER_CLASS_PER_IMAGE):
    y = (d["lab_w"] > 0).ravel()
    Ff = d["F"].reshape(-1, d["F"].shape[-1])
    fi, bi = np.flatnonzero(y), np.flatnonzero(~y)
    fi = rng.choice(fi, min(k, fi.size), replace=False)
    bi = rng.choice(bi, min(k, bi.size), replace=False)
    idx = np.concatenate([fi, bi])
    return Ff[idx], y[idx]


def fit(ds):
    X, Y = zip(*[sample(d) for d in ds])
    rf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=5, max_features="sqrt",
                                n_jobs=-1, random_state=0)
    rf.fit(np.concatenate(X), np.concatenate(Y))
    return rf


def score(pred, gt):
    g = [i for i in np.unique(gt) if i]; p = [i for i in np.unique(pred) if i]
    if not p:
        return [(0.0, -100.0)] * len(g)
    M = np.array([[2 * ((gt == a) & (pred == b)).sum() / ((gt == a).sum() + (pred == b).sum())
                   for b in p] for a in g])
    r, c = linear_sum_assignment(-M)
    return [(M[i, j], 100 * ((pred == p[j]).sum() - (gt == g[i]).sum()) / (gt == g[i]).sum())
            for i, j in zip(r, c)]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _, voxels = core.load_sheet(SHEET)        # optional: per-file voxel sizes only
    pairs = collect_pairs()
    print(f"Found {len(pairs)} labelled image(s).")
    data = []
    for img, lab in pairs:
        t = time.time()
        data.append(build(img, lab, voxels))
        print(f"  features: {img.name}  ({time.time() - t:.1f}s)")

    for pre in (True, False):
        cond = "pre" if pre else "post"
        ds = [d for d in data if d["pre"] == pre]
        if not ds:
            print(f"\nNo {cond}-expansion training images — skipping {cond} model.")
            continue
        print(f"\n===== {cond.upper()}-expansion model: {len(ds)} image(s) =====")

        if EVALUATE and len(ds) >= 2:
            print("Leave-one-out test (each image predicted by a model that never saw it):")
            allr = []
            for d in ds:
                rf = fit([e for e in ds if e is not d])
                pred = core.predict_labels(rf, d["img"], voxel_for(d["img"], voxels),
                                           d["target"], d["n"])
                for dice, verr in score(pred, d["lab"]):
                    allr.append((dice, verr))
                    print(f"   {d['img'].name[:70]:72s} Dice {dice:.3f}  volume err {verr:+6.1f}%")
            print(f"   MEAN Dice {np.mean([a for a, _ in allr]):.3f}   "
                  f"mean |volume err| {np.mean([abs(b) for _, b in allr]):.1f}%")

        t = time.time()
        rf = fit(ds)
        out = MODEL_DIR / f"soma_rf_{cond}.joblib"
        joblib.dump(dict(model=rf, work_voxel_um=ds[0]["target"],
                         default_voxel=VOXEL_SIZE_PRE if pre else VOXEL_SIZE_POST,
                         trained_on=[d["img"].name for d in ds],
                         sklearn_version=sklearn.__version__), out, compress=3)
        print(f"Final {cond} model trained on all {len(ds)} image(s) in {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    main()
