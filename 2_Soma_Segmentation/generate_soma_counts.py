"""
generate_soma_counts.py
=======================
Creates soma_counts.xlsx for predict_soma_rf.py with two sheets:

  counts       one row per soma crop (base name, shared by pre and post):
               file | n_somas            -> edit n_somas to 2, 3 ... where needed
  voxel_sizes  one row per image file:
               file | voxel_x_um | voxel_y_um | voxel_z_um
               -> pre-filled with the defaults; change any row whose
                  acquisition differs (e.g. a different Z-step)

If soma_counts.xlsx already exists it is NOT overwritten: new images are
appended and your existing edits are kept.
"""
from pathlib import Path
import re
import pandas as pd
import script_config

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Settings are read from generate_soma_counts.json (same folder). The values below
# are only the defaults used to create that file the first time.
DEFAULTS = {
    # Folder with the soma images; soma_counts.xlsx is written there
    "BASE_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma",
    # Default voxel sizes [x, y, z] in µm written into the voxel_sizes sheet
    "VOXEL_SIZE_PRE": [0.2076, 0.2076, 1.0],
    "VOXEL_SIZE_POST": [0.229, 0.229, 1.0],
}
cfg = script_config.load_config(__file__, DEFAULTS)
BASE_DIR = Path(cfg["BASE_DIR"])
OUTPUT_XLSX = BASE_DIR / "soma_counts.xlsx"
VOXEL_SIZE_PRE = tuple(cfg["VOXEL_SIZE_PRE"])
VOXEL_SIZE_POST = tuple(cfg["VOXEL_SIZE_POST"])

PRE_KEYWORD = "preExp"
LABEL_SUFFIX = " - Labels"

# ==============================================================================


def base_name(stem):
    return re.sub(r"_?" + PRE_KEYWORD, "", stem, flags=re.IGNORECASE)


if __name__ == "__main__":
    imgs = [f for f in sorted(BASE_DIR.glob("*.tif"))
            if not f.stem.lower().endswith(LABEL_SUFFIX.lower())]
    if not imgs:
        print(f"No TIFF images found in {BASE_DIR}.")
        raise SystemExit(1)

    counts = pd.DataFrame({"file": sorted({base_name(f.stem) for f in imgs}), "n_somas": 1})
    vox = pd.DataFrame([
        dict(file=f.stem, condition="pre" if PRE_KEYWORD.lower() in f.stem.lower() else "post",
             voxel_x_um=v[0], voxel_y_um=v[1], voxel_z_um=v[2])
        for f in imgs
        for v in [VOXEL_SIZE_PRE if PRE_KEYWORD.lower() in f.stem.lower() else VOXEL_SIZE_POST]
    ])

    if OUTPUT_XLSX.exists():   # keep the user's edits, append new rows only
        old = pd.read_excel(OUTPUT_XLSX, sheet_name=None)
        if "counts" in old:
            counts = pd.concat([old["counts"], counts[~counts.file.isin(old["counts"].file)]])
        if "voxel_sizes" in old:
            vox = pd.concat([old["voxel_sizes"], vox[~vox.file.isin(old["voxel_sizes"].file)]])
        print("Existing sheet found — kept your edits and added new images only.")

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as w:
        counts.to_excel(w, sheet_name="counts", index=False)
        vox.to_excel(w, sheet_name="voxel_sizes", index=False)
        for ws in w.sheets.values():
            for col in ws.columns:
                width = max(len(str(c.value)) for c in col if c.value is not None)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 90)

    print(f"{len(counts)} soma crop(s), {len(vox)} image file(s) -> {OUTPUT_XLSX}")
    print("Edit n_somas for crops with several complete somas, and fix any voxel size that differs.")
