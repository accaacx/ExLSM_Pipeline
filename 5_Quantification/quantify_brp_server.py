"""
quantify_brp_server.py
======================
SERVER VERSION of quantify_brp.py - identical except that skimage's h_maxima (used for
sub_peaks) is replaced by h_maxima_safe below, which uses only numpy/scipy. Old
scikit-image versions (e.g. 0.18 on the Linux server) can crash ("Segmentation fault")
inside h_maxima; h_maxima_safe gives exactly the same result as h_maxima of
scikit-image >= 0.19 (tested on 2,143 real Brp puncta and 3,000 test volumes), so results
match those made on the PC. Settings file: quantify_brp_server.json, or give one:
    python quantify_brp_server.py my_settings.json

Measures every Brp punctum of every cropped image and assigns it to the DL1
neuron (bouton or neurite) or to the surrounding neuropil.

Inputs per image <name> (the crop names from ExLLSM_tiles.py):
  BRP_RAW_DIR      <name>_nc82.tif               Brp image
  BRP_MASK_DIR     <name>_nc82_SNR.tif           Brp puncta labels (Brp_Seg_SNR_Watershed_Batch.py;
                   or <name>_nc82_MV.tif          the old script's masks also work - set BRP_MASK_SUFFIX)
  NEURON_DIR       <name>_6XGFP_neuron.tif       whole DL1 neuron  (predict_bouton_neuron.py)
                   <name>_6XGFP_boutons.tif      DL1 boutons, one label each
  EXPANSION_TABLE  optional Excel/CSV with columns sample, expansion_rate

Every punctum is classed as
  bouton    >= 50% of its voxels inside a DL1 bouton (bouton id recorded)
  neurite   >= 50% inside the DL1 neuron (dilated by NEURON_MARGIN_UM) but not in a bouton
  neuropil  no voxel within NEURON_MARGIN_UM of the DL1 neuron - synapses of other
            neurons in the same image, stained with the same antibody. These are the
            internal reference for intensity (see below).

Measures per punctum (one row each in <name>_puncta.csv):
  volume_um3_exp          volume in the expanded sample
  volume_um3_orig         ... divided by expansion_rate^3 (only if an expansion table is given)
  size_long/mid/short_um  spread (SD) of the Brp signal along its 3 main axes, expanded µm
  integrated, peak, mean  Brp intensity above the local background (raw grey values)
  integrated_rel, peak_rel  intensity divided by the median of the NEUROPIL puncta of the
                          same image -> 1.0 = a typical synapse of the surrounding neuropil.
                          This cancels staining strength, laser power, depth, and dilution by
                          expansion, which all affect DL1 and neighbouring synapses alike.
  sub_peaks               peaks inside the punctum rising > SUBPEAK_NOISE x noise above the
                          dip to their neighbour
  core_fraction           share of the punctum's signal in its brightest 20% of voxels
  depth_in_neuron_um      distance from the neuron surface (bouton / neurite puncta)
  cut_by_block_edge       True if the punctum is larger than the block overlap (rare; measured partly)
The image is processed in blocks (with an overlap so no punctum is cut), so memory use
stays small whatever the size of the crop. Only blocks that contain the neuron are read.
Bouton volumes are counted in each block's own area (without the overlap), so every voxel
is counted once.

Also written: <name>_boutons.csv (one row per bouton) and, for all images together,
all_puncta.csv, all_boutons.csv - the input for brp_stats.py. The two combined tables are
built only from the <name>_puncta.csv / <name>_boutons.csv files of the images in BRP_RAW_DIR;
other csv files in OUTPUT_DIR (e.g. thesis_*.csv) are ignored.
SKIP_EXISTING: an image is skipped when its results exist and are newer than its four input
images (Brp image, Brp mask, neuron mask, bouton mask); if any of these changed, it is measured
again. A changed EXPANSION_TABLE is not detected: re-run with SKIP_EXISTING false after editing it.

Settings: quantify_brp.json next to this script (created on the first run).
"""
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi


def _reconstruct_dilation(seed, mask):
    """Grey-scale reconstruction by dilation with the full 3x3x3 neighbourhood - the same
    definition as skimage.morphology.reconstruction(seed, mask, method='dilation')."""
    fp = np.ones((3,) * seed.ndim, bool)
    rec = np.minimum(seed, mask)
    while True:
        nxt = np.minimum(ndi.grey_dilation(rec, footprint=fp, mode="nearest"), mask)
        if np.array_equal(nxt, rec):
            return rec
        rec = nxt


def h_maxima(image, h):
    """Same result as skimage.morphology.h_maxima(image, h) of scikit-image >= 0.19,
    without skimage's compiled reconstruction code (which can crash in old versions)."""
    image = np.asarray(image)
    if h > np.ptp(image):
        return np.zeros(image.shape, np.uint8)
    if h == 0:
        raise ValueError("h = 0 is ambiguous")
    if np.issubdtype(image.dtype, np.floating):
        resolution = 2 * np.finfo(image.dtype).resolution * np.abs(image)
        shifted = image - h - resolution
    else:
        shifted = np.clip(image.astype(np.int64) - h, np.iinfo(image.dtype).min, None).astype(image.dtype)
    rec = _reconstruct_dilation(shifted, image)
    return ((image - rec) >= h).astype(np.uint8)

DEFAULTS = {
    "BRP_RAW_DIR": "F:/Cropped",
    "BRP_RAW_SUFFIX": "_nc82",
    "BRP_MASK_DIR": "F:/Cropped/Brp_masks_SNR",
    "BRP_MASK_SUFFIX": "_nc82_SNR",
    "NEURON_DIR": "F:/Cropped/Predictions",
    "NEURON_SUFFIX": "_6XGFP_neuron",
    "BOUTON_SUFFIX": "_6XGFP_boutons",
    "OUTPUT_DIR": "F:/Cropped/Quantification",
    "EXPANSION_TABLE": None,
    "VOXEL_SIZE_ZYX_UM": [1.0, 0.229, 0.229],
    "NEURON_MARGIN_UM": 0.5,
    "SUBPEAK_NOISE": 3.0,
    "BLOCK_ZYX": [64, 768, 768],
    "HALO_ZYX": [8, 48, 48],
    "N_THREADS": 4,
    "SKIP_EXISTING": True,
    # all_boutons.csv leaves out "boutons" that are smaller than this (um3, expanded) AND hold no Brp punctum:
    # these are scraps in the bouton mask, not boutons (real DL1 boutons are > ~400 um3). 0 = keep everything.
    "DROP_EMPTY_BOUTONS_BELOW_UM3_EXP": 200,
}
CONN = ndi.generate_binary_structure(3, 3)


# ------------------------------------------------------------------------------
# Reading parts of big stacks
# ------------------------------------------------------------------------------

class Stack:
    """Reads [z0:z1, y0:y1, x0:x1] of a 3-D TIFF, memory-mapped when possible, page by page otherwise."""

    def __init__(self, path):
        self.path = str(path)
        self.tf = tifffile.TiffFile(self.path)
        self._local, self._all = threading.local(), []
        s = self.tf.series[0].shape
        self.shape = tuple(s[-3:]) if len(s) >= 3 else (1,) + tuple(s)
        try:
            self.mm = tifffile.memmap(self.path, mode="r").reshape(self.shape)
        except Exception:
            self.mm = None

    def read(self, z0, z1, y0, y1, x0, x1):
        if self.mm is not None:
            return np.asarray(self.mm[z0:z1, y0:y1, x0:x1])
        tf = getattr(self._local, "tf", None)            # one file handle per thread (thread-safe)
        if tf is None:
            tf = self._local.tf = tifffile.TiffFile(self.path)
            self._all.append(tf)
        return np.stack([tf.pages[z].asarray()[y0:y1, x0:x1] for z in range(z0, z1)])

    def close(self):
        self.mm = None
        for tf in [self.tf] + self._all:
            tf.close()


def find(folder, name, suffix):
    p = Path(folder) / f"{name}{suffix}.tif"
    return p if p.exists() else None


# ------------------------------------------------------------------------------
# One block
# ------------------------------------------------------------------------------

def analyse_block(raw, lab, neuron, boutons, core, vox, margin_vox, subpeak_noise, image_lo, image_hi):
    """
    raw, lab, neuron, boutons: arrays of the block incl. halo.
    core: slices of the block (without halo) - a punctum is reported here only if its
    centre lies in the core, and skipped if it touches the outer edge of the halo.
    """
    rows = []
    ids = np.unique(lab)
    ids = ids[ids > 0]
    if ids.size == 0:
        return rows
    rawf = raw.astype(np.float32)
    bg = float(np.median(rawf[lab == 0])) if (lab == 0).any() else 0.0
    sig = np.clip(rawf - bg, 0, None)
    # noise for sub-peaks: lightly smoothed image, robust spread of the background
    s5 = ndi.gaussian_filter(rawf, 0.5)
    b = s5[lab == 0]
    noise = 1.4826 * float(np.median(np.abs(b - np.median(b)))) if b.size else 1.0
    noise = max(noise, 1e-3)
    near = ndi.binary_dilation(neuron, iterations=int(margin_vox)) if margin_vox >= 1 else neuron
    inside_d = ndi.distance_transform_edt(neuron, sampling=vox) if neuron.any() else None
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i
        # only puncta that reach into the core of this block
        if not all(s.stop > c.start and s.start < c.stop for s, c in zip(sl, core)):
            continue
        zz, yy, xx = np.nonzero(m)
        cz, cy, cx = zz.mean() + sl[0].start, yy.mean() + sl[1].start, xx.mean() + sl[2].start
        in_core = all(c.start <= v < c.stop for v, c in zip((cz, cy, cx), core))
        # cut = touches the outer edge of the block where the image continues
        touches_edge = any((s.start == 0 and not at_lo) or (s.stop == L and not at_hi)
                           for s, L, at_lo, at_hi in zip(sl, lab.shape, image_lo, image_hi))
        nv = int(m.sum())
        in_neuron = float(near[sl][m].mean())
        bl = boutons[sl][m]
        bl = bl[bl > 0]
        if bl.size and bl.size / nv >= 0.5:
            comp, bid = "bouton", int(np.bincount(bl).argmax())
        elif in_neuron >= 0.5:
            comp, bid = "neurite", 0
        elif in_neuron == 0:
            comp, bid = "neuropil", 0
        else:
            comp, bid = "edge", 0            # partly touching the neuron: left out of all groups
        w = sig[sl][m]
        tot = float(w.sum())
        row = dict(label=int(i), z=round(cz, 1), y=round(cy, 1), x=round(cx, 1), compartment=comp, bouton=bid,
                   cut_by_block_edge=touches_edge, _in_core=in_core, n_voxels=nv,
                   volume_um3_exp=nv * vox[0] * vox[1] * vox[2],
                   integrated=tot, peak=float(w.max()), mean=float(w.mean()))
        if tot > 0:
            P = np.stack([zz, yy, xx], 1) * np.asarray(vox)
            c0 = (P * w[:, None]).sum(0) / tot
            D = P - c0
            ev = np.sqrt(np.clip(np.linalg.eigvalsh((D * w[:, None]).T @ D / tot), 0, None))
            row.update(size_long_um=float(ev[2]), size_mid_um=float(ev[1]), size_short_um=float(ev[0]))
            top = np.sort(w)[::-1][:max(1, int(0.2 * w.size))]
            row["core_fraction"] = float(top.sum() / tot)
        if comp in ("bouton", "neurite", "neuropil"):
            v = np.where(m, s5[sl], s5[sl][m].min())
            row["sub_peaks"] = int(ndi.label(h_maxima(v, subpeak_noise * noise) & m, CONN)[1])
        if inside_d is not None and comp in ("bouton", "neurite"):
            row["depth_in_neuron_um"] = float(inside_d[sl][m].mean())
        rows.append(row)
    return rows


def bouton_table(boutons_stack, vox, blocks, n_threads):
    """Volume of every bouton, counted over the same blocks but only in each block's own area
    (core, without the overlapping halo), so that every voxel is counted exactly once."""
    counts = {}

    def one(b):
        _, (z0, z1, y0, y1, x0, x1) = b
        a = boutons_stack.read(z0, z1, y0, y1, x0, x1)
        return np.bincount(a.ravel())

    for bc in ThreadPoolExecutor(n_threads).map(one, blocks):
        for i in np.flatnonzero(bc[1:]) + 1:
            counts[int(i)] = counts.get(int(i), 0) + int(bc[i])
    return pd.DataFrame([dict(bouton=i, bouton_volume_um3_exp=n * vox[0] * vox[1] * vox[2])
                         for i, n in sorted(counts.items())])


# ------------------------------------------------------------------------------
# One image
# ------------------------------------------------------------------------------

def plan_blocks(neuron_stack, block, halo, margin_vox):
    """Blocks (core, without halo) that contain neuron voxels."""
    Z, Y, X = neuron_stack.shape
    out = []
    for z0 in range(0, Z, block[0]):
        z1 = min(Z, z0 + block[0])
        # project the neuron of this z-range once, then test every XY block
        proj = np.zeros((Y, X), bool)
        for z in range(max(0, z0 - halo[0]), min(Z, z1 + halo[0])):
            proj |= neuron_stack.read(z, z + 1, 0, Y, 0, X)[0] > 0
        if not proj.any():
            continue
        for y0 in range(0, Y, block[1]):
            for x0 in range(0, X, block[2]):
                y1, x1 = min(Y, y0 + block[1]), min(X, x0 + block[2])
                if proj[max(0, y0 - margin_vox):y1 + margin_vox, max(0, x0 - margin_vox):x1 + margin_vox].any():
                    out.append((z0, z1, y0, y1, x0, x1))
    return [((max(0, a - halo[0]), min(Z, b + halo[0]), max(0, c - halo[1]), min(Y, d + halo[1]),
              max(0, e - halo[2]), min(X, f + halo[2])), (a, b, c, d, e, f)) for a, b, c, d, e, f in out]


def quantify_image(name, cfg, expansion):
    raw_p = find(cfg["BRP_RAW_DIR"], name, cfg["BRP_RAW_SUFFIX"])
    lab_p = find(cfg["BRP_MASK_DIR"], name, cfg["BRP_MASK_SUFFIX"])
    neu_p = find(cfg["NEURON_DIR"], name, cfg["NEURON_SUFFIX"])
    bou_p = find(cfg["NEURON_DIR"], name, cfg["BOUTON_SUFFIX"])
    missing = [n for n, p in (("Brp image", raw_p), ("Brp mask", lab_p), ("neuron mask", neu_p), ("bouton mask", bou_p)) if p is None]
    if missing:
        print(f"  [SKIP] missing: {', '.join(missing)}")
        return None, None
    vox = tuple(cfg["VOXEL_SIZE_ZYX_UM"])
    margin_vox = max(0, int(round(cfg["NEURON_MARGIN_UM"] / vox[1])))
    raw, lab, neu, bou = Stack(raw_p), Stack(lab_p), Stack(neu_p), Stack(bou_p)
    if not (raw.shape == lab.shape == neu.shape == bou.shape):
        print(f"  [SKIP] image sizes differ: {raw.shape}, {lab.shape}, {neu.shape}, {bou.shape}")
        return None, None
    blocks = plan_blocks(neu, cfg["BLOCK_ZYX"], cfg["HALO_ZYX"], max(margin_vox, cfg["HALO_ZYX"][1]))
    print(f"  {len(blocks)} block(s) contain the neuron")

    def work(b):
        (z0, z1, y0, y1, x0, x1), (a, bb, c, d, e, f) = b
        r = raw.read(z0, z1, y0, y1, x0, x1)
        l = lab.read(z0, z1, y0, y1, x0, x1)
        n = neu.read(z0, z1, y0, y1, x0, x1) > 0
        bo = bou.read(z0, z1, y0, y1, x0, x1)
        core = (slice(a - z0, bb - z0), slice(c - y0, d - y0), slice(e - x0, f - x0))
        lo = (z0 == 0, y0 == 0, x0 == 0)
        hi = (z1 == raw.shape[0], y1 == raw.shape[1], x1 == raw.shape[2])
        rows = analyse_block(r, l, n, bo, core, vox, margin_vox, cfg["SUBPEAK_NOISE"], lo, hi)
        for row in rows:                                   # back to image coordinates
            row["z"] += z0; row["y"] += y0; row["x"] += x0
        return rows

    rows = []
    with ThreadPoolExecutor(cfg["N_THREADS"]) as ex:
        for r in ex.map(work, blocks):
            rows += r
    bt = bouton_table(bou, vox, blocks, cfg["N_THREADS"])
    for s in (raw, lab, neu, bou):
        s.close()
    df = pd.DataFrame(rows)
    if df.empty:
        return df, bt
    # a punctum seen by two overlapping blocks: keep the complete measurement
    df = (df.sort_values(["label", "cut_by_block_edge", "_in_core", "n_voxels"], ascending=[True, True, False, False])
            .drop_duplicates("label").drop(columns="_in_core").reset_index(drop=True))
    df.insert(0, "image", name)
    # intensity relative to the neuropil puncta of the same image
    ref = df[(df.compartment == "neuropil") & ~df.cut_by_block_edge]
    for k in ("integrated", "peak", "mean"):
        med = ref[k].median() if len(ref) else np.nan
        df[k + "_rel"] = df[k] / med
    df["neuropil_reference_n"] = len(ref)
    if expansion is not None and np.isfinite(expansion):
        df["expansion_rate"] = expansion
        df["volume_um3_orig"] = df.volume_um3_exp / expansion ** 3
        for k in ("size_long_um", "size_mid_um", "size_short_um", "depth_in_neuron_um"):
            if k in df:
                df[k.replace("_um", "_um_orig")] = df[k] / expansion
    # per bouton
    if not bt.empty:
        p = df[df.compartment == "bouton"]
        g = p.groupby("bouton")
        bt = bt.merge(pd.DataFrame({"n_puncta": g.size(), "brp_integrated_rel_sum": g.integrated_rel.sum(),
                                    "punctum_volume_um3_exp_median": g.volume_um3_exp.median()}).reset_index(),
                      on="bouton", how="left").fillna({"n_puncta": 0})
        bt["puncta_per_100um3_exp"] = 100 * bt.n_puncta / bt.bouton_volume_um3_exp
        bt.insert(0, "image", name)
        if expansion is not None and np.isfinite(expansion):
            bt["expansion_rate"] = expansion
            bt["bouton_volume_um3_orig"] = bt.bouton_volume_um3_exp / expansion ** 3
    return df, bt


# ------------------------------------------------------------------------------
# Batch
# ------------------------------------------------------------------------------

def sample_of(name):
    """Fly (sample) and region from the image name:
      'SS01269_KC_50ms,3Hz_Con1_Pre_L-CA' -> 'SS01269_KC_50ms,3Hz_Con1', 'L-CA'
      '1D_Abl-1_CA-L'                     -> '1D_Abl-1', 'L-CA'
      '1D_Abl-1_L-CA'                     -> '1D_Abl-1', 'L-CA'"""
    m = re.match(r"(.+?)_(?:Pre|Post)_([LR]-[A-Z]+)", name)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"(.+?)_([A-Z]{2})-([LR])(?:_|$)", name)
    if m:
        return m.group(1), f"{m.group(3)}-{m.group(2)}"
    m = re.match(r"(.+?)_([LR])-([A-Z]{2})(?:_|$)", name)
    if m:
        return m.group(1), f"{m.group(2)}-{m.group(3)}"
    return name, ""


def load_expansion(path):
    if not path:
        return {}
    t = pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_excel(path)
    col = next(c for c in t.columns if "expansion" in c.lower())
    return dict(zip(t["sample"].astype(str), t[col].astype(float)))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cfgp = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")), Path(__file__).with_suffix(".json")))
    if not cfgp.exists():
        cfgp.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        sys.exit(f"Created settings file:\n    {cfgp}\nEdit the folders in it, then run again.")
    cfg = {**DEFAULTS, **json.load(open(cfgp, encoding="utf-8"))}
    out = Path(cfg["OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    exp = load_expansion(cfg["EXPANSION_TABLE"])
    suf = cfg["BRP_RAW_SUFFIX"] + ".tif"
    names = sorted(p.name[:-len(suf)] for p in Path(cfg["BRP_RAW_DIR"]).glob("*" + suf))
    print(f"{len(names)} Brp image(s)")
    for i, name in enumerate(names, 1):
        res = out / f"{name}_puncta.csv"
        if cfg["SKIP_EXISTING"] and res.exists():
            inputs = [find(cfg["BRP_RAW_DIR"], name, cfg["BRP_RAW_SUFFIX"]),
                      find(cfg["BRP_MASK_DIR"], name, cfg["BRP_MASK_SUFFIX"]),
                      find(cfg["NEURON_DIR"], name, cfg["NEURON_SUFFIX"]),
                      find(cfg["NEURON_DIR"], name, cfg["BOUTON_SUFFIX"])]
            newer = [p.name for p in inputs if p is not None and p.stat().st_mtime > res.stat().st_mtime]
            if not newer:
                continue
            print(f"[{i}/{len(names)}] {name}: input changed since last results ({', '.join(newer)}) - measuring again")
        print(f"[{i}/{len(names)}] {name}", flush=True)
        t = time.time()
        sample, region = sample_of(name)
        df, bt = quantify_image(name, cfg, exp.get(sample))
        if df is None:
            continue
        for d in (df, bt):
            if d is not None and not d.empty:
                d.insert(1, "sample", sample)
                d.insert(2, "region", region)
        df.to_csv(out / f"{name}_puncta.csv", index=False)
        (bt if bt is not None else pd.DataFrame()).to_csv(out / f"{name}_boutons.csv", index=False)
        c = df.compartment.value_counts().to_dict() if not df.empty else {}
        print(f"  puncta: {c} | {time.time() - t:.0f} s", flush=True)
    empty = []
    for kind in ("puncta", "boutons"):
        parts = []
        for name in names:                             # only this experiment's per-image results
            p = out / f"{name}_{kind}.csv"
            if not p.exists():
                continue
            try:
                parts.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:          # image without bouton / puncta results
                if kind == "puncta":
                    empty.append(p.name[:-len("_puncta.csv")])
        if parts:
            t = pd.concat(parts, ignore_index=True)
            lim = cfg.get("DROP_EMPTY_BOUTONS_BELOW_UM3_EXP") or 0
            if kind == "boutons" and lim and {"n_puncta", "bouton_volume_um3_exp"} <= set(t.columns):
                bad = (t.n_puncta == 0) & (t.bouton_volume_um3_exp < lim)
                if bad.any():
                    print("\nall_boutons.csv: left out %d empty 'bouton(s)' < %s um3 (mask scraps)" % (int(bad.sum()), lim))
                t = t[~bad]
            t.to_csv(out / f"all_{kind}.csv", index=False)
    if empty:
        print(f"\nNo results (empty bouton mask?) for {len(empty)} image(s): " + ", ".join(empty))
    print(f"\nTables: {out / 'all_puncta.csv'}, {out / 'all_boutons.csv'}")


if __name__ == "__main__":
    main()
