"""
train_bouton_neuron.py
======================
Trains the two models used by predict_bouton_neuron.py from your raw stacks
and manual bouton label images:

  1. piece model  - which bright pieces of the image are the neuron
  2. bouton model - which neuron voxels belong to a bouton

Settings are in train_bouton_neuron.json next to this script (created on the
first run). Raw stacks and labels pair up by name:
    <name>.tif   <->   <name> - Labels.tif
The region (calyx "CA" or lateral horn "LH") is read from the file name.

The slow per-image work is kept in the cache folder, so a second run only
processes new or changed images. Expect ~3-5 min per image on the first run.
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_config import load_config
import bouton_neuron_core as core

DEFAULTS = {
    "raw_folder": "F:/Bouton_Seg_Training/Bouton_raw",
    "label_folder": "F:/Bouton_Seg_Training/Bouton_Mask",
    "cache_folder": "F:/Bouton_Seg_Training/_cache",
    "model_file": "F:/Bouton_Seg_Training/bouton_neuron_model.joblib",
    "reduce_xy": 4,
    "samples_per_image": 30000,
}


def newer(a, *others):
    """True if file a exists and is newer than every existing file in others."""
    a = Path(a)
    return a.exists() and all(a.stat().st_mtime >= Path(o).stat().st_mtime for o in others if Path(o).exists())


def load_reduced(img, lbl, cfg):
    raw_p, lbl_p = core.reduced_paths(img.stem, cfg["cache_folder"], cfg["reduce_xy"])
    if newer(raw_p, img):
        r = tifffile.imread(str(raw_p))
    else:
        print("    reducing raw stack ...", flush=True)
        r = core.reduce_stack(img, cfg["reduce_xy"], raw_p)
    if newer(lbl_p, lbl):
        g = tifffile.imread(str(lbl_p))
    else:
        print("    reducing labels ...", flush=True)
        g = core.reduce_stack(lbl, cfg["reduce_xy"], lbl_p, labels=True)
    return r, g


def main():
    cfg = load_config(__file__, DEFAULTS)
    from joblib import dump
    from sklearn.ensemble import HistGradientBoostingClassifier

    tcache = Path(cfg["cache_folder"]) / "training"
    tcache.mkdir(parents=True, exist_ok=True)
    pairs = []
    for img in sorted(Path(cfg["raw_folder"]).glob("*.tif")):
        lbl = core.label_path_for(img, cfg["label_folder"])
        reg = core.region_of(img.name)
        if not lbl.exists():
            print(f"  skip {img.name}: no label file")
        elif reg is None:
            print(f"  skip {img.name}: no CA or LH in the name")
        else:
            pairs.append((img, lbl, reg))
    print(f"{len(pairs)} image/label pairs")
    if not pairs:
        sys.exit("Nothing to train on.")

    # -- step 1: candidate pieces of every image --------------------------------
    print("\nStep 1/3: measuring bright pieces")
    tables = []
    for i, (img, lbl, reg) in enumerate(pairs, 1):
        csv = tcache / f"{img.stem}_pieces.csv"
        if not newer(csv, img, lbl):
            t = time.time()
            print(f"  [{i}/{len(pairs)}] {img.stem}", flush=True)
            r, g = load_reduced(img, lbl, cfg)
            snr = core.snr_map(r); del r; gc.collect()
            lab, _ = core.find_pieces(snr)
            df = core.piece_table(lab, snr, reg, gt=g)
            df["image"] = img.stem
            df.to_csv(csv, index=False)
            del snr, lab, g; gc.collect()
            print(f"      {len(df)} pieces, {time.time() - t:.0f}s", flush=True)
        tables.append(pd.read_csv(csv))
    pieces = pd.concat(tables, ignore_index=True)
    y = (pieces.bouton_frac > 0.05).astype(int)
    w = np.where(y == 1, (y == 0).sum() / max(y.sum(), 1), 1.0)
    piece_clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
    piece_clf.fit(pieces[core.PIECE_FEATURES], y, sample_weight=w)
    pieces["p"] = piece_clf.predict_proba(pieces[core.PIECE_FEATURES])[:, 1]
    print(f"  piece model trained on {len(pieces)} pieces ({int(y.sum())} with boutons)")

    # -- step 2: bouton features inside the neuron --------------------------------
    print("\nStep 2/3: bouton features")
    rng = np.random.default_rng(0)
    Xs, ys = [], []
    k = int(cfg["samples_per_image"])
    for i, (img, lbl, reg) in enumerate(pairs, 1):
        npz = tcache / f"{img.stem}_boutons.npz"
        csv = tcache / f"{img.stem}_pieces.csv"
        if not newer(npz, csv):
            t = time.time()
            print(f"  [{i}/{len(pairs)}] {img.stem}", flush=True)
            r, g = load_reduced(img, lbl, cfg)
            snr = core.snr_map(r); del r; gc.collect()
            lab, _ = core.find_pieces(snr)
            ids = pieces[(pieces.image == img.stem) & (pieces.p >= 0.5)].comp.values
            cand = core.neuron_from_pieces(lab, ids, grow=2); del lab; gc.collect()
            box = core.neuron_box(cand)
            if box is None:
                print("      no neuron found - skipped")
                np.savez(npz, X=np.zeros((0, len(core.BOUTON_FEATURES)), np.float32), y=np.zeros(0, bool))
                continue
            snr = np.ascontiguousarray(snr[box]); cand = np.ascontiguousarray(cand[box]); gc.collect()
            X, idx = core.bouton_features(snr, cand, reg)
            lab_v = g[box][idx] > 0
            del snr, cand, g; gc.collect()
            pi, ni = np.flatnonzero(lab_v), np.flatnonzero(~lab_v)
            pi = rng.choice(pi, min(k, pi.size), replace=False)
            ni = rng.choice(ni, min(k, ni.size), replace=False)
            sel = np.concatenate([pi, ni])
            np.savez(npz, X=X[sel], y=lab_v[sel])
            print(f"      {idx[0].size} neuron voxels, {lab_v.sum()} in boutons, {time.time() - t:.0f}s", flush=True)
        d = np.load(npz)
        Xs.append(d["X"].astype(np.float32)); ys.append(d["y"])

    # -- step 3: bouton model ------------------------------------------------------
    print("\nStep 3/3: training the bouton model", flush=True)
    bouton_clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
    bouton_clf.fit(np.concatenate(Xs), np.concatenate(ys))
    out = Path(cfg["model_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    dump({"piece_model": piece_clf, "bouton_model": bouton_clf, "reduce_xy": cfg["reduce_xy"],
          "trained_on": [p[0].stem for p in pairs]}, out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
