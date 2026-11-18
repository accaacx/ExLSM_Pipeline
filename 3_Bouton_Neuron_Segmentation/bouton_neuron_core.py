"""
bouton_neuron_core.py
=====================
Shared functions for whole-neuron and bouton segmentation of single
GFP-labelled neurons in large light-sheet stacks. Used by
train_bouton_neuron.py and predict_bouton_neuron.py.

Everything is computed on a working copy reduced FACTOR x in X and Y
(default 4: 0.229 µm -> ~0.92 µm pixels, close to the 1 µm Z-step); the
masks are scaled back to full resolution only when saved.

Pipeline
  1. Brightness relative to local background ("signal-to-noise", SNR), which
     also evens out the stitching seams between tiles.
  2. Candidate pieces: connected regions with SNR > 6 that contain at least
     one voxel with SNR > 20.
  3. Piece classifier: decides for every piece whether it is neuron or
     background speckle (size, brightness, shape). Neuron = all accepted pieces.
  4. Bouton classifier: decides for every neuron voxel whether it belongs to a
     bouton (brightness at several scales, blob filter, local thickness,
     brightness relative to the surrounding neuron).
  5. Touching boutons are split with a distance-transform watershed
     (separate settings for calyx and lateral horn, whose boutons differ in size).
"""
import gc
import re
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

LABEL_SUFFIX = " - Labels"
PIECE_FEATURES = ["lvol", "snr_med", "snr_p90", "snr_max", "extent", "rel_p90", "rel_med", "elong", "region"]
BOUTON_FEATURES = ["snr", "g3", "g6", "dog", "grad", "edt", "edt_max5", "edt_max11",
                   "rel_local", "nfrac4", "nfrac8", "region", "rel_img"]


# ------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------

def region_of(name, keywords=("CA", "LH")):
    """'..._L-CA_...' -> 'CA'. Returns None if no keyword is found."""
    for k in keywords:
        if re.search(rf"(^|[-_ ]){k}([-_ .]|$)", Path(name).stem):
            return k
    return None


def label_path_for(img_path, folder):
    return Path(folder) / f"{Path(img_path).stem}{LABEL_SUFFIX}.tif"


def reduced_paths(name, cache_dir, factor):
    c = Path(cache_dir)
    return c / f"{name}_ds{factor}_raw.tif", c / f"{name}_ds{factor}_mask.tif"


def reduce_stack(path, factor, out_path, labels=False):
    """
    Full-resolution stack -> stack reduced `factor` x in X and Y (Z unchanged),
    reading one slice at a time. Raw images: block mean. Label images: every
    `factor`-th pixel (keeps the label values).
    """
    z, y, x = full_shape_of(path)
    y2, x2 = y // factor * factor, x // factor * factor
    out = np.zeros((z, y // factor, x // factor), np.uint32 if labels else np.uint16)
    with tifffile.TiffFile(str(path)) as tf:
        mm = None
        if not labels:
            try:
                mm = tifffile.memmap(str(path), mode="r").reshape(z, y, x)
            except Exception:
                mm = None
        for k in range(z):
            sl = np.asarray(mm[k]) if mm is not None else np.squeeze(tf.pages[k].asarray())
            if labels:
                out[k] = sl[:y2:factor, :x2:factor]
            else:
                out[k] = sl[:y2, :x2].reshape(y // factor, factor, x // factor, factor).mean((1, 3))
        del mm
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(out_path), out, compression="zlib")
    return out


def full_shape_of(path):
    """(Z, Y, X) of a stack without reading the pixels."""
    with tifffile.TiffFile(str(path)) as tf:
        s = tf.series[0].shape
        if len(s) == 2:
            s = (len(tf.pages),) + tuple(s)
        return tuple(int(v) for v in s[-3:])


# ------------------------------------------------------------------------------
# Neuron
# ------------------------------------------------------------------------------

def snr_map(r, sm=1.5):
    """Brightness above local background, in units of background noise."""
    small = ndi.gaussian_filter(ndi.median_filter(r[:, ::4, ::4].astype(np.float32), size=(3, 5, 5)), (3, 6, 6))
    s = ndi.gaussian_filter(r.astype(np.float32), sm)
    bg = ndi.zoom(small, (1, r.shape[1] / small.shape[1], r.shape[2] / small.shape[2]), order=1)
    bg = bg[:, :r.shape[1], :r.shape[2]]
    s[:bg.shape[0], :bg.shape[1], :bg.shape[2]] -= bg
    del bg
    sub = s[::2, ::4, ::4]
    noise = 1.4826 * np.median(np.abs(sub - np.median(sub)))
    s /= max(noise, 1e-6)
    return s


def find_pieces(snr, lo=6.0, hi=20.0):
    lab, k = ndi.label(snr > lo, ndi.generate_binary_structure(3, 3))
    keep = np.zeros(k + 1, bool)
    keep[np.unique(lab[snr > hi])] = True
    keep[0] = False
    lab[~keep[lab]] = 0
    return lab, k


def piece_table(lab, snr, region, gt=None, min_vol=300):
    """One row per candidate piece (>= min_vol voxels) with the classifier features."""
    import pandas as pd
    sz = np.bincount(lab.ravel())
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None or sz[i] < min_vol:
            continue
        mm = lab[sl] == i
        v = snr[sl][mm]
        ext = np.sqrt(sum((s.stop - s.start) ** 2 for s in sl))
        row = dict(comp=i, vol=int(sz[i]), snr_med=float(np.median(v)), snr_p90=float(np.percentile(v, 90)),
                   snr_max=float(v.max()), extent=float(ext))
        if gt is not None:
            row["bouton_frac"] = float((gt[sl][mm] > 0).mean())
        rows.append(row)
    return add_piece_features(pd.DataFrame(rows), region)


def add_piece_features(df, region):
    """Brightness relative to the brightest pieces of the same image, size and shape measures."""
    if df.empty:
        return df
    big = df[df.vol >= 1000]
    ref = np.sort(big.snr_p90.values)[-5:].mean() if len(big) else df.snr_p90.max()
    df["rel_p90"] = df.snr_p90 / ref
    df["rel_med"] = df.snr_med / ref
    df["lvol"] = np.log10(df.vol)
    df["elong"] = np.log10(df.extent ** 3 / df.vol)
    df["region"] = 1.0 if region == "LH" else 0.0
    return df


def neuron_from_pieces(lab, ids, grow=1):
    sel = np.zeros(int(lab.max()) + 1, bool)
    sel[np.asarray(ids, int)] = True
    m = sel[lab]
    for z in range(m.shape[0]):
        m[z] = ndi.binary_fill_holes(m[z])
    if grow:
        m = ndi.binary_dilation(m, iterations=grow)
    return m


# ------------------------------------------------------------------------------
# Boutons
# ------------------------------------------------------------------------------

def slab_edt(m, slab=48, ov=24):
    """Distance transform in overlapping z-slabs (exact for distances <= ov, low memory)."""
    out = np.zeros(m.shape, np.float32)
    for z0 in range(0, m.shape[0], slab):
        a, b = max(0, z0 - ov), min(m.shape[0], z0 + slab + ov)
        e = ndi.distance_transform_edt(m[a:b])
        n = min(slab, m.shape[0] - z0)
        out[z0:z0 + n] = e[z0 - a:z0 - a + n]
        del e
    return out


def neuron_box(m, margin=24):
    nz = [np.flatnonzero(m.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
    if any(a.size == 0 for a in nz):
        return None
    return tuple(slice(max(0, a[0] - margin), min(s, a[-1] + margin + 1)) for a, s in zip(nz, m.shape))


def bouton_features(snr, cand, region):
    """Features for every candidate voxel. snr and cand are already cropped to the neuron box."""
    idx = np.nonzero(cand)
    out = {"snr": snr[idx]}
    out["g3"] = ndi.gaussian_filter(snr, 3)[idx]
    out["g6"] = ndi.gaussian_filter(snr, 6)[idx]
    t = ndi.gaussian_filter(snr, 2); t -= ndi.gaussian_filter(snr, 5); out["dog"] = t[idx]; del t
    out["grad"] = ndi.gaussian_gradient_magnitude(snr, 2)[idx]
    gc.collect()
    edt = slab_edt(cand)
    out["edt"] = edt[idx]
    out["edt_max5"] = ndi.grey_dilation(edt, size=5)[idx]
    out["edt_max11"] = ndi.grey_dilation(edt, size=11)[idx]
    del edt
    mf = cand.astype(np.float32)
    num = ndi.gaussian_filter(snr * mf, 8); den = ndi.gaussian_filter(mf, 8) + 1e-3
    out["rel_local"] = snr[idx] / (num[idx] / den[idx] + 1e-3); del num
    out["nfrac4"] = ndi.gaussian_filter(mf, 4)[idx]
    out["nfrac8"] = den[idx]; del den, mf
    out["region"] = np.full(idx[0].size, 1.0 if region == "LH" else 0.0, np.float32)
    ref = np.percentile(snr[idx], 90) if idx[0].size else 1.0
    out["rel_img"] = snr[idx] / ref
    X = np.stack([out[f] for f in BOUTON_FEATURES], 1).astype(np.float32)
    return X, idx


def split_boutons(prob_vol, th=0.5, min_dist=8, min_vol=500, min_radius=4.0):
    """Bouton probability (working grid) -> bouton label image."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    b = ndi.gaussian_filter(prob_vol, 1.0) > th
    lab, n = ndi.label(b)
    sz = np.bincount(lab.ravel())
    inst = np.zeros(b.shape, np.int32)
    nxt = 1
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None or sz[i] < min_vol:
            continue
        sl = tuple(slice(max(0, s.start - 2), min(S, s.stop + 2)) for s, S in zip(sl, b.shape))
        m = lab[sl] == i
        for k in range(m.shape[0]):
            m[k] = ndi.binary_fill_holes(m[k])
        edt = ndi.gaussian_filter(ndi.distance_transform_edt(m).astype(np.float32), 1.0)
        pk = peak_local_max(edt, min_distance=min_dist, threshold_abs=min_radius,
                            labels=m.astype(np.int32), exclude_border=False)
        if len(pk) == 0:
            pk = np.array([np.unravel_index(np.argmax(edt), edt.shape)])
        mk = np.zeros(m.shape, np.int32)
        mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        w = watershed(-edt, mk, mask=m)
        ws = np.bincount(w.ravel())
        for j in range(1, len(ws)):
            if ws[j] >= min_vol:
                inst[sl][w == j] = nxt
                nxt += 1
    return inst


# ------------------------------------------------------------------------------
# Writing full-resolution results
# ------------------------------------------------------------------------------

def write_full_res(small, full_shape, factor, out_path, binary=False):
    """
    Scale a working-grid mask back to full resolution and write it slice by slice.
    Boundaries are smoothed (bilinear) instead of blocky.
    """
    from skimage.transform import resize
    Z, Y, X = full_shape
    dtype = np.uint8 if binary else (np.uint16 if small.max() < 65536 else np.uint32)

    def pages():
        for z in range(Z):
            s = small[min(z, small.shape[0] - 1)]
            fg = resize((s > 0).astype(np.float32), (s.shape[0] * factor, s.shape[1] * factor),
                        order=1, preserve_range=True) > 0.5
            if binary:
                full = fg.astype(dtype)
            else:
                full = np.repeat(np.repeat(s, factor, 0), factor, 1).astype(dtype)
                full[~fg] = 0
            out = np.zeros((Y, X), dtype)
            hy, hx = min(Y, full.shape[0]), min(X, full.shape[1])
            out[:hy, :hx] = full[:hy, :hx]
            if hy < Y:
                out[hy:, :hx] = out[hy - 1, :hx]
            if hx < X:
                out[:, hx:] = out[:, hx - 1:hx]
            yield out

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(out_path), pages(), shape=(Z, Y, X), dtype=dtype,
                     compression="zlib", bigtiff=True)
