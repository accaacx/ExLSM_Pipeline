"""
trunk_boutons.py
================
Finds the DL1 axon trunk that runs through each calyx crop and flags the boutons that sit on
it. Bouton-like swellings on the passing trunk are not calyx boutons and are left out of the
calyx analyses (thesis_tables.py).

Input (BOUTON_MASK_DIR, one experiment):
  model masks   <name>_6XGFP_boutons.tif (full resolution) + <name>_6XGFP_boutons_small.tif and
                <name>_6XGFP_neuron_small.tif (4x reduced in X, Y; from predict_bouton_neuron.py)
  hand-drawn    "<name>_6XGFP - Labels.tif" (no neuron mask): the neuron is taken from the GFP stack
                reduced 4x (<name>_6XGFP_ds4_raw.tif in CACHE_DIR; made from RAW_DIR if missing)
  Images with neither are skipped and listed (their boutons count as "not checked").

Method (on the 4x-reduced grid, ~1 um voxels)
  1. Neuron = neuron mask + boutons, small gaps closed, pieces < 200 voxels removed.
  2. Skeleton of the neuron (shapes extended through the crop faces so the skeleton reaches the
     border); gaps <= GAP_VOXELS between skeleton pieces are bridged.
  3. Trunk = in the largest skeleton piece (and in other pieces whose best path is >= MIN_PATH_VOXELS),
     the path between two skeleton ends / border points with the largest summed thickness; thicker
     routes are preferred.
  4. A bouton is on the trunk if >= MIN_HIT voxels of the (1-voxel-dilated) path run through it in
     the full-resolution mask (read 4x reduced). A bouton that only holds a free end of the path
     (not at the crop border) is the tip of a collateral and is kept.

Output (OUTPUT_DIR, usually the Quantification folder)
  trunk_boutons.csv        image, bouton, path_hits, path_end_inside, on_trunk
  Trunk_review/<name>_trunk.png   yellow = trunk path, magenta = on trunk, green = kept
  Trunk_review/<name>_path.npz    the trunk path (reused when the masks did not change)

Settings: trunk_boutons.json next to this script (created on the first run).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

DEFAULTS = {
    "BOUTON_MASK_DIR": "F:/SS01269_KC_50ms3Hz/Pre/Bouton_masks",
    "RAW_DIR": "F:/SS01269_KC_50ms3Hz/Pre/Bouton_raw",          # GFP stacks (only for hand-drawn masks)
    "CACHE_DIR": "F:/Bouton_Seg_Training/_cache",               # <name>_6XGFP_ds4_raw.tif
    "OUTPUT_DIR": "F:/SS01269_KC_50ms3Hz/Pre/Quantification",
    "REGION": "CA",
    "GFP_SUFFIX": "_6XGFP",
    "REDUCE_XY": 4,
    "GAP_VOXELS": 20,
    "MIN_PATH_VOXELS": 150,
    "MIN_HIT": 3,
    "WRITE_PICTURES": True,
    "SKIP_EXISTING": True,
}
C26 = ndi.generate_binary_structure(3, 3)
PW = (4, 15, 15)            # padding that extends the neuron through the crop faces


# ------------------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------------------

def read_reduced_labels(path, f):
    """Label stack reduced f x in X and Y by taking every f-th pixel (as bouton_neuron_core.reduce_stack)."""
    with tifffile.TiffFile(str(path)) as t:
        if len(t.pages) == 1 and len(t.series[0].shape) == 3:
            a = t.asarray(); y2, x2 = a.shape[1] // f * f, a.shape[2] // f * f
            return a[:, :y2:f, :x2:f]
        t.pages.cache = False
        n = len(t.pages); h, w = t.pages[0].shape[:2]; y2, x2 = h // f * f, w // f * f
        out = np.zeros((n, h // f, w // f), t.pages[0].dtype)
        for i in range(n):
            out[i] = t.pages[i].asarray(maxworkers=1)[:y2:f, :x2:f]
        return out


def reduced_raw(cfg, name):
    p = Path(cfg["CACHE_DIR"]) / f"{name}{cfg['GFP_SUFFIX']}_ds{cfg['REDUCE_XY']}_raw.tif"
    if p.exists():
        return tifffile.imread(str(p))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_Bouton_Neuron_Segmentation"))
    import bouton_neuron_core as core
    print("    reducing GFP stack ...", flush=True)
    return core.reduce_stack(Path(cfg["RAW_DIR"]) / f"{name}{cfg['GFP_SUFFIX']}.tif", cfg["REDUCE_XY"], p)


def find_images(cfg):
    d, s = Path(cfg["BOUTON_MASK_DIR"]), cfg["GFP_SUFFIX"]
    imgs, skipped = {}, []
    for p in sorted(d.glob(f"*{s}_boutons.tif")):
        n = p.name[:-len(f"{s}_boutons.tif")]
        if f"-{cfg['REGION']}" not in n:
            continue
        sb, sn = d / f"{n}{s}_boutons_small.tif", d / f"{n}{s}_neuron_small.tif"
        if sb.exists() and sn.exists():
            imgs[n] = dict(kind="model", full=p, small=sb, neuron=sn)
        else:
            skipped.append(n)
    for p in sorted(d.glob(f"*{s} - Labels.tif")):
        n = p.name[:-len(f"{s} - Labels.tif")]
        if f"-{cfg['REGION']}" in n and n not in imgs:
            imgs[n] = dict(kind="hand", full=p)
    skipped = [n for n in skipped if n not in imgs]
    return imgs, skipped


# ------------------------------------------------------------------------------
# Trunk path
# ------------------------------------------------------------------------------

def neuron_from_raw(raw, B):
    """Neuron from the reduced GFP stack: bright structures (> 0.3 x median bouton signal above local
    background) that touch a bouton or are large (>= 10000 voxels)."""
    s = ndi.gaussian_filter(raw.astype(np.float32), 1.0)
    bg = ndi.median_filter(s[:, ::4, ::4], size=(3, 9, 9))
    bg = ndi.zoom(bg, (1, s.shape[1] / bg.shape[1], s.shape[2] / bg.shape[2]), order=1)
    out = np.zeros(raw.shape, bool); h, w = min(s.shape[1], bg.shape[1]), min(s.shape[2], bg.shape[2])
    s = s[:, :h, :w] - bg[:, :h, :w]
    Bb = B[:, :h, :w] > 0
    m = ndi.binary_opening(s > 0.3 * np.median(s[Bb]), iterations=1) | Bb
    lab, _ = ndi.label(m, C26); good = np.unique(lab[Bb]); good = good[good > 0]
    sz = np.bincount(lab.ravel()); big = np.flatnonzero(sz >= 10000); big = big[big > 0]
    out[:, :h, :w] = np.isin(lab, np.union1d(good, big))
    return out


def trunk_path(N, B, gap, min_len):
    """Boolean stack with the trunk path(s), same grid as N and B."""
    m = N | (B > 0)
    m = ndi.binary_closing(m, C26, iterations=2) | m
    lab, _ = ndi.label(m, C26); sz = np.bincount(lab.ravel()); sz[0] = 0
    m = (sz >= 200)[lab]
    dt = ndi.distance_transform_cdt(m, metric="taxicab").astype(np.float32)
    sk = skeletonize(np.pad(m, [(p, p) for p in PW], mode="edge")) > 0
    dt = np.pad(dt, [(p, p) for p in PW], mode="edge")
    pts = np.argwhere(sk); n_ = len(pts)
    I = -np.ones(sk.shape, np.int32); I[tuple(pts.T)] = np.arange(n_)
    ii, jj, ww = [], [], []
    off = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    P0 = np.pad(I, 1, constant_values=-1)
    for o in off:
        q = P0[tuple(slice(1 + oo, P0.shape[d] - 1 + oo) for d, oo in enumerate(o))]
        j = q[tuple(pts.T)]; ok = j >= 0
        ii.append(np.flatnonzero(ok)); jj.append(j[ok]); ww.append(np.full(ok.sum(), np.sqrt(sum(x * x for x in o))))
    ii, jj, ww = map(np.concatenate, (ii, jj, ww))
    deg = np.bincount(np.r_[ii, jj], minlength=n_)
    _, cl = connected_components(coo_matrix((ww, (ii, jj)), (n_, n_)), directed=False)
    tr = cKDTree(pts); gi, gj, gw = [], [], []
    for v in np.flatnonzero(deg <= 1):                     # bridge small gaps between skeleton pieces
        for j in tr.query_ball_point(pts[v], gap):
            if cl[j] != cl[v]:
                gi.append(v); gj.append(j); gw.append(3 * np.linalg.norm(pts[j] - pts[v]))
    r = dt[tuple(pts.T)]
    I1 = np.r_[ii, gi].astype(int); J1 = np.r_[jj, gj].astype(int)
    A = coo_matrix((np.r_[ww, gw] / np.maximum(0.5 * (r[I1] + r[J1]), 1), (I1, J1)), (n_, n_)).tocsr()
    _, cl = connected_components(A, directed=False)
    del dt, I, P0
    sh = np.array(m.shape)
    isb = np.any((pts < np.array(PW)) | (pts >= sh + np.array(PW)), 1)
    csum = np.bincount(cl, weights=r)

    def trace(src, pred_row, dst):
        p = [dst]
        while p[-1] != src:
            p.append(pred_row[p[-1]])
        return p

    deg = np.diff(A.indptr) + np.diff(A.T.tocsr().indptr)
    paths = []
    for rank, c in enumerate(np.argsort(-csum)[:6]):    # the trunk may be split into several pieces
        nodes = np.flatnonzero(cl == c)
        if len(nodes) < 20:
            continue
        cb = np.flatnonzero(isb & (cl == c))
        ends = list(nodes[deg[nodes] <= 1])
        used = np.zeros(n_, bool)
        for bnode in cb[np.argsort(-r[cb])]:              # one point per border crossing
            if used[bnode]:
                continue
            used[cb[np.linalg.norm(pts[cb] - pts[bnode], axis=1) < 25]] = True; ends.append(bnode)
        ends = np.unique(ends)
        if len(ends) > 150:
            ends = ends[np.argsort(-r[ends])[:150]]
        D, pred = dijkstra(A, directed=False, indices=ends, return_predecessors=True)
        best = None
        for i in range(len(ends)):
            for k in range(i + 1, len(ends)):
                if np.isinf(D[i, ends[k]]):
                    continue
                p = trace(ends[i], pred[i], ends[k]); sc = r[p].sum()
                if best is None or sc > best[0]:
                    best = (sc, p)
        if best is not None and (rank == 0 or len(best[1]) >= min_len):
            paths.append(best[1])
    paths = [np.clip(pts[p] - np.array(PW), 0, sh - 1) for p in paths]
    P = np.zeros(m.shape, bool)
    for a, b in [(pa[i], pa[i + 1]) for pa in paths for i in range(len(pa) - 1)]:
        for t in np.linspace(0, 1, int(np.ceil(np.abs(b - a).max())) + 1):
            P[tuple(np.round(a + (b - a) * t).astype(int))] = True
    return P


# ------------------------------------------------------------------------------
# Boutons on the trunk
# ------------------------------------------------------------------------------

def flag_boutons(name, P, S, min_hit):
    """S: bouton labels of the full-resolution mask, reduced like P."""
    sh0 = P.shape
    nb = ndi.convolve(P.astype(np.uint8), C26.astype(np.uint8), mode="constant") - 1
    ends = np.argwhere(P & (nb <= 1))
    inner = ends[~np.any((ends[:, 1:] <= 2) | (ends[:, 1:] >= np.array(sh0[1:]) - 3), 1)]
    Pd = ndi.binary_dilation(P, C26)
    sh = [min(a, b) for a, b in zip(S.shape, P.shape)]
    S = S[:sh[0], :sh[1], :sh[2]].astype(np.int64); Pc = Pd[:sh[0], :sh[1], :sh[2]]
    nl = int(S.max()) + 1
    hits = np.bincount(S[Pc], minlength=nl)
    tip = np.zeros(nl, bool)
    for e in inner:                                       # bouton holding a free path end = collateral tip
        sl = tuple(slice(max(0, c - 2), c + 3) for c in e)
        tip[np.unique(S[sl])] = True
    tip[0] = False
    sizes = np.bincount(S.ravel(), minlength=nl)
    on = (hits >= min_hit) & ~tip; on[0] = False
    rows = [dict(image=name, bouton=int(i), path_hits=int(hits[i]), path_end_inside=bool(tip[i]), on_trunk=bool(on[i]))
            for i in np.flatnonzero(sizes)[1:]]
    return rows, S, on


def picture(path, name, P, S, on, bg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    sz = np.bincount(S.ravel(), minlength=len(on)); ids = np.flatnonzero(sz)[1:]
    rgb = np.dstack([bg[:S.shape[1], :S.shape[2]]] * 3)
    onm = on[S].any(0); offm = ((S > 0) & ~on[S]).any(0)
    rgb[offm] = rgb[offm] * 0.4 + np.array([0, 0.6, 0]); rgb[onm] = rgb[onm] * 0.4 + np.array([0.6, 0, 0.6])
    rgb[find_boundaries(offm)] = (0, 1, 0); rgb[find_boundaries(onm)] = (1, 0, 1)
    plt.figure(figsize=(7, 7 * rgb.shape[0] / rgb.shape[1])); plt.imshow(np.clip(rgb, 0, 1))
    pp = np.argwhere(P); plt.plot(pp[:, 2], pp[:, 1], ",", c="yellow")
    for i, c in zip(ids, ndi.center_of_mass(S > 0, S, ids)):
        plt.text(c[2], c[1], str(i), color="w", fontsize=7, ha="center", va="center")
    plt.axis("off"); plt.title(f"{name}\nyellow = trunk   magenta = on trunk (excluded)   green = kept", fontsize=8)
    plt.savefig(str(path), dpi=80, bbox_inches="tight"); plt.close()


# ------------------------------------------------------------------------------
# Batch
# ------------------------------------------------------------------------------

def main():
    cfgp = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")), Path(__file__).with_suffix(".json")))
    if not cfgp.exists():
        cfgp.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        sys.exit(f"Created settings file:\n    {cfgp}\nEdit the folders in it, then run again.")
    cfg = {**DEFAULTS, **json.load(open(cfgp, encoding="utf-8"))}
    f = int(cfg["REDUCE_XY"])
    out = Path(cfg["OUTPUT_DIR"]); rev = out / "Trunk_review"; rev.mkdir(parents=True, exist_ok=True)
    imgs, skipped = find_images(cfg)
    print(f"{len(imgs)} {cfg['REGION']} image(s)")
    rows = []
    for k, (n, d) in enumerate(imgs.items(), 1):
        part = rev / f"{n}_trunk.csv"
        if cfg["SKIP_EXISTING"] and part.exists():
            rows += pd.read_csv(part).to_dict("records"); continue
        print(f"[{k}/{len(imgs)}] {n} ({d['kind']} masks)", flush=True)
        S = read_reduced_labels(d["full"], f)
        if d["kind"] == "model":
            B = tifffile.imread(str(d["small"])).astype(np.int32)
            N = tifffile.imread(str(d["neuron"])) > 0
            bg = 0.35 * N.max(0)
        else:
            B = S.astype(np.int32)
            raw = reduced_raw(cfg, n)
            N = neuron_from_raw(raw, B)
            mip = raw.max(0).astype(float); lo, hi = np.percentile(mip, [50, 99.8])
            bg = np.clip((mip - lo) / max(hi - lo, 1e-9), 0, 1); del raw
        P = trunk_path(N, B, int(cfg["GAP_VOXELS"]), int(cfg["MIN_PATH_VOXELS"]))
        np.savez_compressed(rev / f"{n}_path.npz", P=np.argwhere(P).astype(np.int16), shape=np.array(P.shape))
        r, Sc, on = flag_boutons(n, P, S, int(cfg["MIN_HIT"]))
        pd.DataFrame(r).to_csv(part, index=False); rows += r
        if cfg["WRITE_PICTURES"]:
            picture(rev / f"{n}_trunk.png", n, P, Sc, on, bg)
        print(f"    {sum(x['on_trunk'] for x in r)} of {len(r)} boutons on the trunk", flush=True)
    pd.DataFrame(rows, columns=["image", "bouton", "path_hits", "path_end_inside", "on_trunk"]).to_csv(out / "trunk_boutons.csv", index=False)
    if skipped:
        print(f"\nNot checked (no small/neuron masks and no hand-drawn labels): " + ", ".join(skipped))
    print(f"\nTable: {out / 'trunk_boutons.csv'}   pictures: {rev}")


if __name__ == "__main__":
    main()
