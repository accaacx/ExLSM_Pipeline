"""
thesis_tables.py
================
Builds the two tables the thesis figures are drawn from, for one experiment:
  thesis_boutons.csv   all_boutons.csv + the columns below (one row per bouton, CA and LH)
  thesis_puncta.csv    Brp puncta inside boutons (from all_puncta.csv, compartment "bouton")
Nothing is deleted here: every exclusion is a column, so the figures (and readers) can apply it.

Input (QUANT_DIR): all_boutons.csv, all_puncta.csv (quantify_brp.py), trunk_boutons.csv
(trunk_boutons.py).

Added columns
  group                   group name taken from the sample name (GROUP_FROM_SAMPLE)
  on_trunk                calyx bouton on the axon trunk (trunk_boutons.py)
  trunk_checked           False = not checked by trunk_boutons.py (kept, counted as not on trunk)
  mask_scrap              < SCRAP_UM3_EXP (expanded) and no Brp punctum: not a bouton
  brp_measures_excluded   image listed in BRP_EXCLUDE_IMAGES (faulty Brp segmentation):
                          keep its bouton volume, leave out its Brp-based values
  bouton_volume_um3_orig  bouton volume before expansion = bouton_volume_um3_exp / expansion_rate^3
  puncta_per_um3_orig     n_puncta / bouton_volume_um3_orig
  volume_um3_orig         (puncta) punctum volume before expansion

Rules used for the thesis figures
  boutons: drop mask_scrap; calyx: drop on_trunk; if brp_measures_excluded, Brp-based values empty
  puncta : drop cut_by_block_edge; calyx: drop on_trunk; drop brp_measures_excluded
  fly = sample (left + right hemisphere together); flies with < 5 units left out of that panel

Settings: thesis_tables.json next to this script (created on the first run).
"""
import json
import sys
from pathlib import Path

import pandas as pd

DEFAULTS = {
    "QUANT_DIR": "F:/SS01269_KC_50ms3Hz/Pre/Quantification",
    "GROUP_FROM_SAMPLE": "(Con|Exp)",
    "BRP_EXCLUDE_IMAGES": [],          # e.g. ["SS01269_6XGFP_mKcnj2nc-3_Pre_L-CA"]
    "SCRAP_UM3_EXP": 200,
    "PUNCTA_COLUMNS": ["image", "sample", "region", "compartment", "bouton", "cut_by_block_edge",
                       "volume_um3_exp", "size_long_um", "core_fraction", "sub_peaks",
                       "integrated_rel", "peak_rel", "expansion_rate"],
}


def main():
    cfgp = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")), Path(__file__).with_suffix(".json")))
    if not cfgp.exists():
        cfgp.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        sys.exit(f"Created settings file:\n    {cfgp}\nEdit it, then run again.")
    cfg = {**DEFAULTS, **json.load(open(cfgp, encoding="utf-8"))}
    q = Path(cfg["QUANT_DIR"]); pat = cfg["GROUP_FROM_SAMPLE"]; bad = set(cfg["BRP_EXCLUDE_IMAGES"])

    b = pd.read_csv(q / "all_boutons.csv")
    tp = q / "trunk_boutons.csv"
    tr = pd.read_csv(tp)[["image", "bouton", "on_trunk"]] if tp.exists() else pd.DataFrame(columns=["image", "bouton", "on_trunk"])
    if not tp.exists():
        print("No trunk_boutons.csv - run trunk_boutons.py first (all boutons count as not checked).")
    b = b.merge(tr, on=["image", "bouton"], how="left")
    b["trunk_checked"] = b.on_trunk.notna()
    b["on_trunk"] = b.on_trunk.fillna(False).astype(bool) & b.region.str.endswith("CA")
    b["group"] = b["sample"].str.extract(pat, expand=False)
    b["bouton_volume_um3_orig"] = b.bouton_volume_um3_exp / b.expansion_rate ** 3
    b["puncta_per_um3_orig"] = b.n_puncta / b.bouton_volume_um3_orig
    b["brp_measures_excluded"] = b.image.isin(bad)
    b["mask_scrap"] = (b.n_puncta == 0) & (b.bouton_volume_um3_exp < cfg["SCRAP_UM3_EXP"])

    # puncta inside boutons; all_puncta.csv is large, read it in pieces
    parts = []
    for ch in pd.read_csv(q / "all_puncta.csv", usecols=cfg["PUNCTA_COLUMNS"], chunksize=500_000):
        parts.append(ch[ch.compartment == "bouton"])
    p = pd.concat(parts, ignore_index=True)
    p = p.merge(b[["image", "bouton", "on_trunk"]], on=["image", "bouton"], how="left")
    p["on_trunk"] = p.on_trunk.fillna(False)
    p["group"] = p["sample"].str.extract(pat, expand=False)
    p["volume_um3_orig"] = p.volume_um3_exp / p.expansion_rate ** 3
    p["brp_measures_excluded"] = p.image.isin(bad)

    b.to_csv(q / "thesis_boutons.csv", index=False)
    p.to_csv(q / "thesis_puncta.csv", index=False)
    print(f"thesis_boutons.csv: {len(b)} boutons ({int(b.on_trunk.sum())} on trunk, {int(b.mask_scrap.sum())} scraps, "
          f"{int((~b.trunk_checked & b.region.str.endswith('CA')).sum())} calyx boutons not checked)")
    print(f"thesis_puncta.csv:  {len(p)} puncta in boutons")


if __name__ == "__main__":
    main()
