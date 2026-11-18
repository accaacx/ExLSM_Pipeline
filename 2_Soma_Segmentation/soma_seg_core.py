"""
soma_seg_core.py
================
Shared functions for soma segmentation with a random-forest voxel classifier.
Used by train_soma_rf.py and predict_soma_rf.py — keep all three files in the
same folder.

Pipeline (same for training and prediction):
  1. Normalise intensities (1st–99.8th percentile -> 0–1)
  2. Resample to a near-isotropic "working grid" using the voxel size
  3. Compute multi-scale intensity / edge / texture features per voxel
  4. Random forest -> soma probability per voxel
  5. Threshold, fill the nucleus, keep the N largest somas, split touching
     somas with a seeded watershed (N = number of somas in the file name, e.g. soma-1,2 -> 2)
  6. Resample the labels back to the original image size
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage.feature import multiscale_basic_features, peak_local_max
from skimage.segmentation import watershed
from skimage.transform import resize

PRE_KEYWORD = "preExp"
LABEL_SUFFIX = " - Labels"          # napari's default "Save layer" naming


# ------------------------------------------------------------------------------
# File handling
# ------------------------------------------------------------------------------

def is_pre(path) -> bool:
    return PRE_KEYWORD.lower() in Path(path).stem.lower()


def is_label_file(path) -> bool:
    return Path(path).stem.lower().endswith(LABEL_SUFFIX.lower())


def label_path_for(img_path, folder=None) -> Path:
    img_path = Path(img_path)
    folder = Path(folder) if folder else img_path.parent
    return folder / f"{img_path.stem}{LABEL_SUFFIX}.tif"


def base_name(path) -> str:
    """'X_preExp' and 'X' -> 'X' (used to pair pre with post and for the count sheet)."""
    stem = Path(path).stem
    if stem.lower().endswith(LABEL_SUFFIX.lower()):
        stem = stem[: -len(LABEL_SUFFIX)]
    return re.sub(r"_?" + PRE_KEYWORD, "", stem, flags=re.IGNORECASE)


def soma_count_from_name(path):
    """
    Number of somas from the 'soma-X' part of a file name:
        ...soma-1.tif            -> 1
        ...soma-1,2_preExp.tif   -> 2
        ...soma-2,3,4 - Labels   -> 3
    Returns None if the name has no 'soma-<number>' part.
    """
    hits = re.findall(r"soma[-_ ]?(\d+(?:\s*,\s*\d+)*)", Path(path).stem, flags=re.IGNORECASE)
    if not hits:
        return None
    return len([n for n in hits[-1].split(",") if n.strip()])


def load_volume(path) -> np.ndarray:
    a = np.squeeze(tifffile.imread(str(path)))
    if a.ndim == 2:
        a = a[np.newaxis]
    if a.ndim != 3:
        raise ValueError(f"{Path(path).name}: expected a single-channel 3-D stack (Z, Y, X), got {a.shape}")
    return a


def load_sheet(xlsx_path):
    """
    Reads soma_counts.xlsx (optional; the soma count now comes from the file name).
      sheet 'counts'      : file | n_somas                       (no longer used for counting)
      sheet 'voxel_sizes' : file | voxel_x_um | voxel_y_um | voxel_z_um   (optional,
                            exact file name without .tif, overrides the defaults)
    Returns (counts: dict, voxels: dict)
    """
    counts, voxels = {}, {}
    if xlsx_path is None:                      # no sheet configured
        return counts, voxels
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        print(f"  (No soma_counts.xlsx at {xlsx_path} - using default voxel sizes.)")
        return counts, voxels
    sheets = pd.read_excel(xlsx_path, sheet_name=None)
    if "counts" in sheets:
        for _, r in sheets["counts"].iterrows():
            if pd.notna(r.get("file")) and pd.notna(r.get("n_somas")):
                counts[base_name(str(r["file"]).strip())] = int(r["n_somas"])
    if "voxel_sizes" in sheets:
        for _, r in sheets["voxel_sizes"].iterrows():
            if pd.isna(r.get("file")):
                continue
            vals = [r.get(c) for c in ("voxel_x_um", "voxel_y_um", "voxel_z_um")]
            if all(pd.notna(v) for v in vals):
                name = Path(str(r["file"]).strip()).stem
                voxels[name] = tuple(float(v) for v in vals)
    print(f"  Sheet loaded: {len(counts)} soma-count rows, {len(voxels)} voxel-size rows.")
    return counts, voxels


# ------------------------------------------------------------------------------
# Image processing
# ------------------------------------------------------------------------------

def normalize(vol: np.ndarray) -> np.ndarray:
    v = vol.astype(np.float32)
    lo, hi = np.percentile(v, [1.0, 99.8])
    if hi <= lo:
        hi = lo + 1
    return np.clip((v - lo) / (hi - lo), 0, 1)


def work_shape(full_shape, voxel_size, target_um):
    """Shape of the near-isotropic working grid. voxel_size = (x, y, z) in µm."""
    vx, vy, vz = voxel_size
    z, y, x = full_shape
    return (max(1, round(z * vz / target_um)),
            max(1, round(y * vy / target_um)),
            max(1, round(x * vx / target_um)))


def to_work(vol: np.ndarray, shape) -> np.ndarray:
    if tuple(shape) == vol.shape:
        return vol.astype(np.float32)
    return resize(vol, shape, order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)


def compute_features(work: np.ndarray) -> np.ndarray:
    f = multiscale_basic_features(work, intensity=True, edges=True, texture=True,
                                  sigma_min=1, sigma_max=16, num_sigma=5, channel_axis=None)
    ctx = ndi.gaussian_filter(work, sigma=10) - work.mean()     # neighbourhood context
    return np.concatenate([f, ctx[..., None]], axis=-1).astype(np.float32)


def prepare(img_path, voxel_size, target_um):
    """Load -> normalise -> working grid -> features. Returns (raw, work, features)."""
    raw = load_volume(img_path)
    work = to_work(normalize(raw), work_shape(raw.shape, voxel_size, target_um))
    return raw, work, compute_features(work)


def fill_holes_3d_and_2d(mask: np.ndarray) -> np.ndarray:
    m = ndi.binary_fill_holes(mask)
    for z in range(m.shape[0]):           # per-slice fill catches nuclei open at top/bottom
        m[z] = ndi.binary_fill_holes(m[z])
    return m


def postprocess(prob: np.ndarray, n_somas: int, prob_threshold: float = 0.5,
                min_frac: float = 0.02) -> np.ndarray:
    """Probability (working grid) -> label image with up to n_somas objects (1 = largest)."""
    p = ndi.gaussian_filter(prob, sigma=(0.5, 1, 1))
    fg = p > prob_threshold
    fg = ndi.binary_opening(fg, structure=ndi.generate_binary_structure(3, 1))
    fg = fill_holes_3d_and_2d(fg)

    lab, n = ndi.label(fg)
    if n == 0:
        return np.zeros(prob.shape, np.uint16)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    fg = (sizes >= min_frac * sizes.max())[lab]

    if n_somas <= 1:
        lab, _ = ndi.label(fg)
        sizes = np.bincount(lab.ravel()); sizes[0] = 0
        return (lab == sizes.argmax()).astype(np.uint16)

    # Touching somas: N seeds from the distance transform, then watershed.
    dist = ndi.gaussian_filter(ndi.distance_transform_edt(fg), 1)
    peaks = peak_local_max(dist, min_distance=max(3, int(0.4 * dist.max())),
                           labels=ndi.label(fg)[0], num_peaks=n_somas, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    for i, (z, y, x) in enumerate(peaks, start=1):
        markers[z, y, x] = i
    lab = watershed(-dist, ndi.grey_dilation(markers, size=(1, 3, 3)), mask=fg)

    sizes = np.bincount(lab.ravel(), minlength=n_somas + 1); sizes[0] = 0
    out = np.zeros(lab.shape, np.uint16)
    for new_id, old in enumerate(np.argsort(-sizes)[:n_somas], start=1):
        if sizes[old] > 0:
            out[lab == old] = new_id
    return out


def upsample_labels(lab_work, prob_work, full_shape, prob_threshold=0.5) -> np.ndarray:
    """Working-grid labels -> original image size, with a smooth boundary."""
    if lab_work.shape == tuple(full_shape):
        return lab_work.astype(np.uint16)
    prob_full = resize(ndi.gaussian_filter(prob_work, sigma=(0.5, 1, 1)), full_shape,
                       order=1, preserve_range=True).astype(np.float32)
    lab_full = resize(lab_work, full_shape, order=0, preserve_range=True,
                      anti_aliasing=False).astype(np.uint16)
    support = ndi.binary_dilation(lab_full > 0, iterations=2)
    fg = fill_holes_3d_and_2d((prob_full > prob_threshold) & support)
    idx = ndi.distance_transform_edt(lab_full == 0, return_distances=False, return_indices=True)
    return np.where(fg, lab_full[tuple(idx)], 0).astype(np.uint16)


def predict_labels(model, img_path, voxel_size, target_um, n_somas, prob_threshold=0.5):
    raw, work, F = prepare(img_path, voxel_size, target_um)
    prob = model.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(work.shape).astype(np.float32)
    lab_w = postprocess(prob, n_somas, prob_threshold)
    return upsample_labels(lab_w, prob, raw.shape, prob_threshold)


def measure(labels, voxel_size):
    """Per-soma volume, equivalent diameter and extents (µm)."""
    vx, vy, vz = voxel_size
    rows = []
    sl = ndi.find_objects(labels)
    for i, s in enumerate(sl, start=1):
        if s is None:
            continue
        m = labels[s] == i
        vol = float(m.sum()) * vx * vy * vz
        max_area = max(m[z].sum() for z in range(m.shape[0])) * vx * vy
        rows.append(dict(
            soma_index=i,
            volume_um3=round(vol, 3),
            equiv_diam_um=round(2 * (3 * vol / (4 * np.pi)) ** (1 / 3), 4),
            max_xy_diam_um=round(2 * np.sqrt(max_area / np.pi), 4),
            z_span_um=round((s[0].stop - s[0].start) * vz, 3),
        ))
    return rows


# ------------------------------------------------------------------------------
# Mask cleaning (manual annotations)
# ------------------------------------------------------------------------------

def _largest(mask, structure):
    lab, k = ndi.label(mask, structure)
    if k <= 1:
        return mask
    sz = np.bincount(lab.ravel()); sz[0] = 0
    return lab == sz.argmax()


def clean_mask(lab, n_somas=None):
    """
    Simple clean-up of a hand-painted label image, soma by soma (label value):
      1. on every slice keep only the largest piece (removes eraser leftovers,
         which usually touch the soma on a neighbouring slice)
      2. in 3-D keep only the largest piece
      3. if n_somas is given, keep only the n_somas largest somas
      4. fill holes (3-D and slice by slice), never over another soma
    Returns (cleaned label image, list of notes).
    """
    lab = np.asarray(lab)
    out = np.zeros_like(lab)
    s2 = ndi.generate_binary_structure(2, 2)
    s3 = ndi.generate_binary_structure(3, 3)
    notes = []
    ids = [i for i in np.unique(lab) if i != 0]
    kept = {}
    for i in ids:
        m = lab == i
        for z in range(m.shape[0]):
            if m[z].any():
                m[z] = _largest(m[z], s2)
        m = _largest(m, s3)
        removed = int((lab == i).sum() - m.sum())
        if removed:
            notes.append(f"label {i}: removed {removed} vox of separate dots")
        kept[i] = m
    if n_somas and len(kept) > n_somas:
        order = sorted(kept, key=lambda i: -kept[i].sum())
        for i in order[n_somas:]:
            notes.append(f"label {i}: removed (only {n_somas} soma(s) expected)")
            del kept[i]
    for i, m in kept.items():
        out[m] = i
    for i, m in kept.items():
        f = ndi.binary_fill_holes(m)
        for z in range(f.shape[0]):
            f[z] = ndi.binary_fill_holes(f[z])
        add = f & (out == 0)
        if add.any():
            out[add] = i
            notes.append(f"label {i}: filled {int(add.sum())} vox of holes")
    return out, notes
