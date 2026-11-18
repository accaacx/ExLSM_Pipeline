"""
predict_soma_rf.py
==================
Segments somas in pre-/post-expansion crops with the models from
train_soma_rf.py, and writes an Excel file with the expansion factor of
every soma.

For each image in INPUT_DIR:
  * If "<image> - Labels.tif" already exists (in OUTPUT_DIR, or next to the
    image), those labels are used as they are — so labels you corrected in
    napari are never overwritten and always count in the Excel file.
  * Otherwise the model predicts "<image> - Labels.tif" into OUTPUT_DIR.

Somas are numbered by volume (1 = largest) in both pre and post images, and
pre soma k is paired with post soma k. Check pairs flagged in the Excel file.

Number of somas per image is read from the file name:
  ...soma-1.tif -> 1 soma,  ...soma-1,2.tif -> 2 somas,  ...soma-1,2,3.tif -> 3 somas
  (a name without "soma-<number>" is treated as 1 soma)

soma_counts.xlsx is now OPTIONAL and only used for per-file voxel sizes:
  sheet "voxel_sizes" : file | voxel_x_um | voxel_y_um | voxel_z_um
                        (full file name without .tif; overrides VOXEL_SIZE_PRE / _POST)
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tifffile

import soma_seg_core as core
import script_config

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Settings are read from predict_soma_rf.json (same folder). The values below are
# only the defaults used to create that file the first time.
DEFAULTS = {
    "INPUT_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs",
    "OUTPUT_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs/Predictions_2nd",
    "MODEL_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Models",
    # Optional Excel file with per-file voxel sizes (sheet "voxel_sizes"); may be missing
    "SHEET": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs/soma_counts.xlsx",
    # Default voxel sizes [x, y, z] in µm - must match the training settings
    "VOXEL_SIZE_PRE": [0.2076, 0.2076, 1.0],
    "VOXEL_SIZE_POST": [0.229, 0.229, 1.0],
    # Probability cut-off for "soma": lower = bigger masks, higher = tighter
    "PROB_THRESHOLD": 0.5,
    # true = re-predict even if a label file already exists in OUTPUT_DIR
    "OVERWRITE_PREDICTIONS": False,
    # Flag pairs whose two somas differ in volume by less than this fraction
    "AMBIGUOUS_VOLUME_GAP": 0.15,
    # Flag a soma whose Z expansion differs from its XY expansion by more than this
    "Z_XY_DISAGREEMENT": 0.35,
}
cfg = script_config.load_config(__file__, DEFAULTS)
INPUT_DIR = Path(cfg["INPUT_DIR"])
OUTPUT_DIR = Path(cfg["OUTPUT_DIR"])
MODEL_DIR = Path(cfg["MODEL_DIR"])
SHEET = Path(cfg["SHEET"]) if cfg["SHEET"] else None
VOXEL_SIZE_PRE = tuple(cfg["VOXEL_SIZE_PRE"])
VOXEL_SIZE_POST = tuple(cfg["VOXEL_SIZE_POST"])
PROB_THRESHOLD = float(cfg["PROB_THRESHOLD"])
OVERWRITE_PREDICTIONS = bool(cfg["OVERWRITE_PREDICTIONS"])
AMBIGUOUS_VOLUME_GAP = float(cfg["AMBIGUOUS_VOLUME_GAP"])
Z_XY_DISAGREEMENT = float(cfg["Z_XY_DISAGREEMENT"])

# ==============================================================================


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, voxels = core.load_sheet(SHEET)        # optional: per-file voxel sizes only
    models = {}
    for cond in ("pre", "post"):
        p = MODEL_DIR / f"soma_rf_{cond}.joblib"
        if p.exists():
            models[cond] = joblib.load(p)
            print(f"  Loaded {cond} model (trained on {len(models[cond]['trained_on'])} image(s)).")
        else:
            print(f"  WARNING: {p} not found — {cond} images without labels will be skipped.")

    images = [f for f in sorted(INPUT_DIR.glob("*.tif")) if not core.is_label_file(f)]
    print(f"\n{len(images)} image(s) in {INPUT_DIR}")

    rows = []
    for img in images:
        cond = "pre" if core.is_pre(img) else "post"
        vox = voxels.get(img.stem, VOXEL_SIZE_PRE if cond == "pre" else VOXEL_SIZE_POST)
        n = core.soma_count_from_name(img)
        if n is None:
            n = 1
            print(f"  NOTE: no 'soma-<number>' in '{img.name}' -> using 1 soma")
        out_lab = core.label_path_for(img, OUTPUT_DIR)
        side_lab = core.label_path_for(img)

        t = time.time()
        if side_lab.exists():
            labels, source = core.load_volume(side_lab).astype(np.uint16), "manual (next to image)"
        elif out_lab.exists() and not OVERWRITE_PREDICTIONS:
            labels, source = core.load_volume(out_lab).astype(np.uint16), "existing/corrected"
        elif cond in models:
            m = models[cond]
            labels = core.predict_labels(m["model"], img, vox, m["work_voxel_um"], n, PROB_THRESHOLD)
            tifffile.imwrite(out_lab, labels, compression="zlib")
            source = "predicted"
        else:
            print(f"  SKIP (no model): {img.name}")
            continue

        meas = core.measure(labels, vox)
        # renumber by volume so soma 1 is always the largest
        meas.sort(key=lambda r: -r["volume_um3"])
        for k, r in enumerate(meas, start=1):
            r.update(rank=k, label_value=r.pop("soma_index"))
        if len(meas) != n:
            print(f"  NOTE: {img.name}: expected {n} soma(s), found {len(meas)}")
        for r in meas:
            rows.append(dict(base_name=core.base_name(img), condition=cond, file=img.name,
                             label_source=source, n_expected=n,
                             voxel_x_um=vox[0], voxel_y_um=vox[1], voxel_z_um=vox[2], **r))
        print(f"  [{cond:4s}] {img.name[:80]:82s} {source:22s} {len(meas)} soma(s)  {time.time() - t:.0f}s")

    if not rows:
        print("Nothing measured.")
        return
    write_excel(pd.DataFrame(rows))


def write_excel(df):
    pre = df[df.condition == "pre"].set_index(["base_name", "rank"])
    post = df[df.condition == "post"].set_index(["base_name", "rank"])
    cols = ["file", "label_source", "label_value", "volume_um3", "equiv_diam_um",
            "max_xy_diam_um", "z_span_um", "voxel_z_um"]
    m = pre[cols].add_suffix("_pre").join(post[cols].add_suffix("_post"), how="outer").reset_index()

    m["expansion_equiv_diam"] = m.equiv_diam_um_post / m.equiv_diam_um_pre
    m["expansion_volume_cuberoot"] = (m.volume_um3_post / m.volume_um3_pre) ** (1 / 3)
    m["expansion_xy"] = m.max_xy_diam_um_post / m.max_xy_diam_um_pre
    m["expansion_z"] = m.z_span_um_post / m.z_span_um_pre

    # Flags
    flags = []
    for _, r in m.iterrows():
        f = []
        if pd.isna(r.file_pre) or pd.isna(r.file_post):
            f.append("missing pre or post soma")
        for cond, sub in (("pre", pre), ("post", post)):
            try:
                v = sub.loc[r.base_name].volume_um3.sort_values(ascending=False).values
            except KeyError:
                continue
            if len(v) > 1 and (v[0] - v[1]) / v[0] < AMBIGUOUS_VOLUME_GAP:
                f.append(f"{cond} somas similar in size - check pairing")
        if pd.notna(r.expansion_xy) and pd.notna(r.expansion_z) and r.expansion_xy > 0:
            if abs(r.expansion_z / r.expansion_xy - 1) > Z_XY_DISAGREEMENT:
                f.append("Z and XY expansion differ a lot - check this file's Z-step")
        flags.append("; ".join(dict.fromkeys(f)))
    m["flags"] = flags
    m = m.round(4)

    xlsx = OUTPUT_DIR / "soma_expansion_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        m.to_excel(w, sheet_name="Expansion rates", index=False)
        df.to_excel(w, sheet_name="All measurements", index=False)
        for ws in w.sheets.values():
            for col in ws.columns:
                width = max(len(str(c.value)) for c in col if c.value is not None)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 45)
    print(f"\nResults -> {xlsx}")
    e = m.expansion_equiv_diam.dropna()
    if len(e):
        print(f"Expansion factor (equivalent diameter): n={len(e)}, mean {e.mean():.3f}, "
              f"SD {e.std():.3f}, range {e.min():.3f}-{e.max():.3f}")
    nflag = (m["flags"] != "").sum()
    if nflag:
        print(f"{nflag} row(s) flagged — see the 'flags' column.")


if __name__ == "__main__":
    main()
