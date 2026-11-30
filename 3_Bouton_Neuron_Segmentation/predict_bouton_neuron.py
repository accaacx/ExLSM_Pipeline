"""
predict_bouton_neuron.py
========================
Segments the whole neuron and its individual boutons in every stack of a folder,
using the models made by train_bouton_neuron.py.

Settings are in predict_bouton_neuron.json next to this script (created on the
first run). The region (calyx "CA" or lateral horn "LH") is read from the file
name; it selects the bouton-splitting settings.

Output for each <name>.tif, in output_folder:
  <name>_neuron.tif          whole neuron (0/255), full resolution
  <name>_boutons.tif         one label value per bouton, full resolution
  <name>_neuron_small.tif    the same two masks on the reduced grid
  <name>_boutons_small.tif   (quick to open and check, e.g. in Fiji)
plus bouton_neuron_volumes.xlsx: neuron volume and the volume of every bouton.

Stacks that already have results are skipped (delete the results to redo them).
Stacks with hand-drawn labels in output_folder ("<name> - Labels.tif") are skipped too.
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_config import load_config
import bouton_neuron_core as core

DEFAULTS = {
    "input_folder": "F:/Bouton_Seg_Training/Bouton_raw",
    "file_pattern": "*.tif",
    "output_folder": "F:/Bouton_Seg_Training/Predictions",
    "cache_folder": "F:/Bouton_Seg_Training/_cache",
    "model_file": "F:/Bouton_Seg_Training/bouton_neuron_model.joblib",
    "voxel_size_zyx_um": [1.0, 0.229, 0.229],
    "write_full_resolution": True,
    "neuron_min_probability": 0.9,
    "neuron_grow_voxels": 1,
    "bouton_settings": {
        "CA": {"probability": 0.5, "min_distance": 16, "min_volume_voxels": 500, "min_radius": 4.0},
        "LH": {"probability": 0.5, "min_distance": 8, "min_volume_voxels": 500, "min_radius": 4.0},
    },
}


def segment(img, reg, models, cfg):
    f = models["reduce_xy"]
    raw_p, _ = core.reduced_paths(img.stem, cfg["cache_folder"], f)
    if raw_p.exists() and raw_p.stat().st_mtime >= img.stat().st_mtime:
        r = tifffile.imread(str(raw_p))
    else:
        print("    reducing raw stack ...", flush=True)
        r = core.reduce_stack(img, f, raw_p)

    snr = core.snr_map(r); del r; gc.collect()
    lab, _ = core.find_pieces(snr)
    pieces = core.piece_table(lab, snr, reg)
    if pieces.empty:
        return None, None
    pieces["p"] = models["piece_model"].predict_proba(pieces[core.PIECE_FEATURES])[:, 1]
    neuron = core.neuron_from_pieces(lab, pieces[pieces.p >= cfg["neuron_min_probability"]].comp.values,
                                     grow=int(cfg["neuron_grow_voxels"]))
    cand = core.neuron_from_pieces(lab, pieces[pieces.p >= 0.5].comp.values, grow=2)
    del lab; gc.collect()

    boutons = np.zeros(neuron.shape, np.uint16)
    box = core.neuron_box(cand)
    if box is not None:
        s_box = np.ascontiguousarray(snr[box]); c_box = np.ascontiguousarray(cand[box])
        del snr, cand; gc.collect()
        X, idx = core.bouton_features(s_box, c_box, reg)
        del s_box, c_box; gc.collect()
        prob = np.zeros(tuple(b.stop - b.start for b in box), np.float32)
        prob[idx] = models["bouton_model"].predict_proba(X)[:, 1]
        del X, idx; gc.collect()
        b = cfg["bouton_settings"][reg]
        inst = core.split_boutons(prob, th=b["probability"], min_dist=int(b["min_distance"]),
                                  min_vol=int(b["min_volume_voxels"]), min_radius=b["min_radius"])
        boutons[box] = inst.astype(np.uint16)
    neuron |= boutons > 0           # boutons are always part of the neuron
    return neuron, boutons


def main():
    cfg = load_config(__file__, DEFAULTS)
    from joblib import load
    models = load(cfg["model_file"])
    f = models["reduce_xy"]
    vz, vy, vx = cfg["voxel_size_zyx_um"]
    small_vox = vz * vy * f * vx * f
    out = Path(cfg["output_folder"]); out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(Path(cfg["input_folder"]).glob(cfg["file_pattern"]))   # e.g. "*_6XGFP.tif"
    imgs = [p for p in imgs if not p.stem.endswith(core.LABEL_SUFFIX)]
    print(f"{len(imgs)} stacks in {cfg['input_folder']}")
    for i, img in enumerate(imgs, 1):
        reg = core.region_of(img.name)
        n_p, b_p = out / f"{img.stem}_neuron_small.tif", out / f"{img.stem}_boutons_small.tif"
        if reg is None:
            print(f"[{i}/{len(imgs)}] {img.name}: skipped (no CA or LH in the name)")
            continue
        if n_p.exists() and b_p.exists():
            print(f"[{i}/{len(imgs)}] {img.name}: already done")
            continue
        if (out / f"{img.stem}{core.LABEL_SUFFIX}.tif").exists():
            print(f"[{i}/{len(imgs)}] {img.name}: skipped (hand-drawn labels exist in the output folder)")
            continue
        t = time.time()
        print(f"[{i}/{len(imgs)}] {img.name} ({reg})", flush=True)
        neuron, boutons = segment(img, reg, models, cfg)
        if neuron is None:
            print("    nothing bright enough found")
            continue
        if cfg["write_full_resolution"]:
            print("    writing full-resolution masks ...", flush=True)
            shape = core.full_shape_of(img)
            core.write_full_res(neuron, shape, f, out / f"{img.stem}_neuron.tif", binary=True)
            core.write_full_res(boutons, shape, f, out / f"{img.stem}_boutons.tif")
        tifffile.imwrite(str(b_p), boutons, compression="zlib")
        tifffile.imwrite(str(n_p), (neuron * 255).astype(np.uint8), compression="zlib")
        nb = int(boutons.max())
        print(f"    neuron {neuron.sum() * small_vox:,.0f} µm³, {nb} boutons, {time.time() - t:.0f}s", flush=True)
        del neuron, boutons; gc.collect()

    # volumes table, rebuilt from all results in the output folder
    rows_n, rows_b = [], []
    for b_p in sorted(out.glob("*_boutons_small.tif")):
        name = b_p.name[:-len("_boutons_small.tif")]
        n_p = out / f"{name}_neuron_small.tif"
        if not n_p.exists():
            continue
        b = tifffile.imread(str(b_p)); nv = int((tifffile.imread(str(n_p)) > 0).sum())
        sz = np.bincount(b.ravel())[1:]
        ids = np.flatnonzero(sz) + 1
        bv = sz[ids - 1] * small_vox
        rows_n.append({"image": name, "region": core.region_of(name), "neuron_volume_um3": nv * small_vox,
                       "n_boutons": len(ids), "bouton_volume_total_um3": bv.sum(),
                       "bouton_volume_mean_um3": bv.mean() if len(ids) else np.nan})
        rows_b += [{"image": name, "bouton": int(j), "volume_um3": float(v)} for j, v in zip(ids, bv)]
    if rows_n:
        xl = out / "bouton_neuron_volumes.xlsx"
        try:
            with pd.ExcelWriter(xl) as w:
                pd.DataFrame(rows_n).to_excel(w, sheet_name="per_image", index=False)
                pd.DataFrame(rows_b).to_excel(w, sheet_name="per_bouton", index=False)
            print(f"\nVolumes: {xl}")
        except PermissionError:
            print(f"\nCould not write {xl} - is it open in Excel? Close it and run again.")


if __name__ == "__main__":
    main()
