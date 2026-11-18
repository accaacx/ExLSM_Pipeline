"""
clean_masks.py
==============
Simple clean-up of hand-painted napari masks ("<image> - Labels.tif"):
  1. on every slice, keep only the largest piece of each soma
     (removes dots left behind by the eraser)
  2. in 3-D, keep only the largest piece of each soma
  3. keep only as many somas as the file name says (soma-1 -> 1, soma-1,2 -> 2)
  4. fill holes

Originals are copied once to "_original_masks" before a file is changed.
train_soma_rf.py does the same clean-up automatically (in memory) before training.
"""
import shutil
from pathlib import Path

import numpy as np
import tifffile

import soma_seg_core as core
import script_config

# ==============================================================================
# Settings are read from clean_masks.json (same folder). The values below are
# only the defaults used to create that file the first time.
DEFAULTS = {
    # Every "* - Labels.tif" in this folder is cleaned in place
    "MASK_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Manual/Need_to_be_clean",
    # true = only print what would change
    "DRY_RUN": False,
}
cfg = script_config.load_config(__file__, DEFAULTS)
MASK_DIR = Path(cfg["MASK_DIR"])
DRY_RUN = bool(cfg["DRY_RUN"])

# ==============================================================================


def main():
    backup = MASK_DIR / "_original_masks"
    if not MASK_DIR.exists():
        print(f"Folder not found: {MASK_DIR}")
        return
    files = sorted(MASK_DIR.glob(f"*{core.LABEL_SUFFIX}.tif"))
    if not files:
        print(f"No '*{core.LABEL_SUFFIX}.tif' files in {MASK_DIR}")
        return
    for f in files:
        raw = np.squeeze(tifffile.imread(str(f)))
        n = core.soma_count_from_name(f)           # None = keep every soma label
        clean, notes = core.clean_mask(raw.astype(np.int64), n)
        changed = int((clean != raw).sum())
        print(f"{'(dry run) ' if DRY_RUN else ''}{f.name}: {changed} voxels changed")
        for t in notes:
            print("    -", t)
        if changed and not DRY_RUN:
            backup.mkdir(exist_ok=True)
            if not (backup / f.name).exists():
                shutil.copy2(f, backup / f.name)
            tifffile.imwrite(str(f), clean.astype(raw.dtype), compression="zlib")
    print(f"\nDone: {len(files)} mask(s) checked." + ("" if DRY_RUN else f" Originals in {backup}"))
    if not DRY_RUN:
        print("Next: move the cleaned masks (and their images) into the Manual folder, then run train_soma_rf.py.")


if __name__ == "__main__":
    main()
