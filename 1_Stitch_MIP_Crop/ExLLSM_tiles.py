"""
ExLLSM_tiles.py
===============
One script for the first steps of the pipeline, for all four ways the images
can be stored:

  SOURCE                 what is in INPUT_DIR
  ---------------------  ------------------------------------------------------
  "individual_tiles"     one sub-folder per sample, one CZI per tile
                         (ZEN "...z1um.czi", "...z1um(1).czi", ... = tile 0, 1, ...)
  "multitile_czi"        one CZI per sample with all tiles inside (V dimension)
  "stitched_czi"         one CZI per sample, already stitched by ZEN
  "python_stitched"      one sub-folder per sample with ch0/, ch1/ ... folders of
                         single-slice TIFFs (output of MODE "stitch")

  MODE        what it does
  ----------  ------------------------------------------------------------------
  "stitch"    tiles -> stitched slices (ch0/<id>_z0000.tif ...), as the old
              czi_*_stitch_batch.py scripts did          (tile sources only)
  "mip"       maximum-intensity projection of one channel, to find the CA / LH /
              AL positions                                (all sources)
  "crop"      cut the ROIs listed in ROI_EXCEL into one 3-D TIFF per ROI and
              channel                                     (all sources)

"crop" from tiles works WITHOUT stitching the whole image: for every slice it
reads only the parts of the tiles that overlap the ROI and blends them exactly
as the stitching does, so the result is identical to "stitch, then crop" - but
nothing large is written and far less is read from the NAS.

"mip" from tiles blends every slice in memory and keeps the maximum, so the
projection is identical to the projection of the stitched stack, without
writing the stitched slices (each thread needs ~3x the size of one stitched
slice in RAM; lower N_THREADS if memory is short).

Settings: ExLLSM_tiles.json next to this script (created on the first run), or
    python ExLLSM_tiles.py other_settings.json

Replaces: czi_multi-tile_stitch_batch.py, czi_individual-tile_stitch_batch.py,
Crop_PyStitch.py / Crop_PyStitch_fast.py, Crop_CZI.py, MIP_Python_stitched.py,
MIP_CZI.py. The Excel files keep their old layout:

  TILE_EXCEL (stitching parameters; tile sources only)
      col 1 identifier (part of the sample folder / CZI name), col 3 X = tile
      columns, col 4 Y = tile rows, col 5 Z: empty = all slices, "400-600" =
      slices 400..600, "400" = first 400 slices
  ROI_EXCEL (crop mode)
      Folder_Identifier, ROI_Name, X, Y, Width, Height, Z
      For tile sources the tile grid can be put in this same Excel instead of
      TILE_EXCEL: add columns Tile_Columns, Tile_Rows and (optional) Stitch_Z
      (the Z range used when the stitched images were made; empty = all slices).
      Then one Excel holds everything and TILE_EXCEL is not needed.
      X, Y, Width, Height in pixels of the stitched image (as read from the MIP)
      Z: empty = all; "35-250" = 35..250; "120" = one slice.
      For tile and python_stitched sources Z counts the stitched slices (0 =
      first stitched slice), exactly as Crop_PyStitch.py did; for stitched_czi
      it is the CZI Z index, as Crop_CZI.py did.

Overlap rounding: the old multi-tile script rounded the tile step, the
individual-tile script rounded it down. Both are kept (STEP_ROUNDING "auto"),
so ROI coordinates measured on old stitched images stay valid.
"""
import gc
import json
import os
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff

DEFAULTS = {
    "MODE": "crop",
    "SOURCE": "individual_tiles",
    "INPUT_DIR": "//DS2422-plus/LinLab_DS2422-1/wenjie/Project 1/DL1_adPN/Raw/20261116",
    "OUTPUT_DIR": "F:/Cropped",
    "TILE_EXCEL": "//DS2422-plus/LinLab_DS2422-1/wenjie/Project 1/DL1_adPN/Stitching_Parameters_Working.xlsx",
    "ROI_EXCEL": "//DS2422-plus/LinLab_DS2422-1/wenjie/Project 1/DL1_adPN/Crop_ROI_Working.xlsx",
    "OVERLAP_FRACTION": 0.1,
    "MEANDER": True,
    "STEP_ROUNDING": "auto",
    "CHANNELS": {"ch0": "6XGFP", "ch1": "nc82"},
    "MIP_CHANNEL": "ch0",
    "SAMPLES": [],
    "N_THREADS": 8,
    "SKIP_EXISTING": True,
}
SOURCES = ("individual_tiles", "multitile_czi", "stitched_czi", "python_stitched")


# ==============================================================================
# Small helpers
# ==============================================================================

def log(msg=""):
    print(msg, flush=True)


def retry(func, what, retries=5):
    """Repeat a read when the NAS connection 'blinks'."""
    for attempt in range(retries):
        try:
            return func()
        except OSError as e:
            if attempt == retries - 1:
                raise
            wait = 2 * (attempt + 1)
            log(f"\n   [NAS RETRY] {what}: {e}. Retrying in {wait}s ...")
            time.sleep(wait)


def ch_index(label):
    return int(str(label).lower().replace("ch", ""))


def parse_tile_z(z_val, total_z):
    """Z column of the stitching Excel -> list of CZI Z indices (old scripts' rules)."""
    if z_val is None or pd.isna(z_val) or str(z_val).strip() == "":
        return list(range(total_z))
    s = str(z_val).strip()
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    n = int(float(s))
    return list(range(total_z if n <= 0 else n))


def parse_roi_z(z_val, n):
    """Z column of the ROI Excel -> list of positions 0..n-1 (old crop scripts' rules)."""
    if z_val is None or pd.isna(z_val) or str(z_val).strip() == "":
        return list(range(n))
    s = str(z_val).strip()
    if "-" in s:
        a, b = s.split("-")
        return list(range(max(0, int(a)), min(n, int(b) + 1)))
    z = int(float(s))
    return [z] if 0 <= z < n else []


def write_stack(path, planes, n_threads):
    """
    planes: list of zero-argument functions, each returning one 2-D slice.
    Slices are produced in parallel (bounded read-ahead) and written in order.
    The file is written as ..._INCOMPLETE.tif and renamed when complete.
    """
    path = Path(path)
    tmp = path.with_name(path.stem + "_INCOMPLETE.tif")
    with ThreadPoolExecutor(n_threads) as ex, tiff.TiffWriter(str(tmp), bigtiff=True) as tw:
        pending = deque()
        it = iter(planes)
        for f in it:
            pending.append(ex.submit(f))
            if len(pending) >= 2 * n_threads:
                break
        while pending:
            tw.write(pending.popleft().result(), contiguous=True, photometric="minisblack")
            nxt = next(it, None)
            if nxt is not None:
                pending.append(ex.submit(nxt))
    os.replace(tmp, path)


# ==============================================================================
# Tile sources
# ==============================================================================

class TileSource:
    """A grid of tiles + the blending used by the old stitching scripts."""

    def __init__(self, n_rows, n_cols, tile_h, tile_w, dtype, n_ch, total_z, overlap, meander, rounding):
        self.n_rows, self.n_cols = n_rows, n_cols
        self.tile_h, self.tile_w, self.dtype = tile_h, tile_w, np.dtype(dtype)
        self.n_ch, self.total_z = n_ch, total_z
        if rounding == "round":
            self.step_y = int(round(tile_h * (1.0 - overlap)))
            self.step_x = int(round(tile_w * (1.0 - overlap)))
            ov_y, ov_x = max(1, int(round(tile_h * overlap))), max(1, int(round(tile_w * overlap)))
        else:  # "floor"
            self.step_y = int(tile_h * (1.0 - overlap))
            self.step_x = int(tile_w * (1.0 - overlap))
            ov_y, ov_x = max(1, int(tile_h * overlap)), max(1, int(tile_w * overlap))
        self.weight = np.outer(self._cosine(tile_h, ov_y), self._cosine(tile_w, ov_x)).astype(np.float32)
        self.mosaic_h = tile_h + self.step_y * (n_rows - 1)
        self.mosaic_w = tile_w + self.step_x * (n_cols - 1)
        self.origin = {}
        for v in range(n_rows * n_cols):
            row = v // n_cols
            c = v % n_cols
            col = (n_cols - 1 - c) if (meander and row % 2 == 1) else c
            self.origin[v] = (row * self.step_y, col * self.step_x)

    @staticmethod
    def _cosine(length, ovlp):
        d = np.minimum(np.arange(length), length - 1 - np.arange(length)).astype(np.float32)
        w = np.ones(length, np.float32)
        m = d < ovlp
        w[m] = 0.5 - 0.5 * np.cos(np.pi * d[m] / ovlp)
        return w

    # subclasses implement: read(v, c, z, y0, y1, x0, x1) -> 2-D array or None (no data)

    def blend(self, c, z, y0, y1, x0, x1):
        """Blended stitched image in [y0:y1, x0:x1] of slice z, channel c (same maths as the old scripts)."""
        acc = np.zeros((y1 - y0, x1 - x0), np.float32)
        wsum = np.zeros_like(acc)
        for v in sorted(self.origin):
            ty, tx = self.origin[v]
            a, b = max(y0, ty), min(y1, ty + self.tile_h)
            cc, d = max(x0, tx), min(x1, tx + self.tile_w)
            if a >= b or cc >= d:
                continue
            plane = self.read(v, c, z, a - ty, b - ty, cc - tx, d - tx)
            if plane is None:
                continue
            w = self.weight[a - ty:b - ty, cc - tx:d - tx]
            acc[a - y0:b - y0, cc - x0:d - x0] += plane.astype(np.float32) * w
            wsum[a - y0:b - y0, cc - x0:d - x0] += w
        out = np.zeros_like(acc)
        m = wsum > 0
        out[m] = acc[m] / wsum[m]
        if np.issubdtype(self.dtype, np.integer):
            info = np.iinfo(self.dtype)
            return np.clip(out, info.min, info.max).astype(self.dtype)
        return out.astype(self.dtype)


class IndividualTiles(TileSource):
    """One CZI per tile, read with pylibCZIrw (only the needed region of each tile)."""

    def __init__(self, folder, n_rows, n_cols, overlap, meander, rounding):
        from pylibCZIrw import czi as pyczi
        self.pyczi = pyczi
        files = list(Path(folder).glob("*.czi"))
        key = lambda p: int(m.group(1)) if (m := re.search(r"\((\d+)\)\.czi$", p.name, re.I)) else 0
        self.files = sorted(files, key=key)
        if not self.files:
            raise FileNotFoundError(f"no CZI files in {folder}")
        if len(self.files) != n_rows * n_cols:
            log(f"   [WARNING] expected {n_rows * n_cols} tiles, found {len(self.files)}; missing positions stay empty")
        self._local = threading.local()
        self.tile_z = []
        rects = []
        for f in self.files:
            with pyczi.open_czi(str(f)) as doc:
                bb = doc.total_bounding_box
                self.tile_z.append(bb.get("Z", (0, 1))[1])
                r = doc.total_bounding_rectangle
                rects.append((r.x, r.y, r.w, r.h))
                if len(rects) == 1:
                    n_ch = bb.get("C", (0, 1))[1]
                    p = doc.read(plane={"C": 0, "Z": 0})
                    dtype = p.dtype
        self.rects = rects
        _, _, w, h = rects[0]
        super().__init__(n_rows, n_cols, h, w, dtype, n_ch, max(self.tile_z), overlap, meander, rounding)

    def _doc(self, v):
        docs = getattr(self._local, "docs", None)
        if docs is None:
            docs = self._local.docs = {}
        if v not in docs:
            docs[v] = self.pyczi.CziReader(str(self.files[v]))
        return docs[v]

    def read(self, v, c, z, y0, y1, x0, x1):
        if v >= len(self.files) or z >= self.tile_z[v]:
            return None
        rx, ry, _, _ = self.rects[v]
        doc = self._doc(v)
        p = retry(lambda: doc.read(roi=(rx + x0, ry + y0, x1 - x0, y1 - y0), plane={"C": c, "Z": z}),
                  self.files[v].name)
        return p[:, :, 0] if p.ndim == 3 else p


class MultiTileCzi(TileSource):
    """One CZI with all tiles as views (V); read with aicspylibczi as the old script did."""

    def __init__(self, path, n_rows, n_cols, overlap, meander, rounding):
        from aicspylibczi import CziFile
        self.CziFile, self.path = CziFile, str(path)
        self._local = threading.local()
        czi = CziFile(self.path)
        shape = czi.get_dims_shape()[0]
        get = lambda k: (shape[k][1] if isinstance(shape.get(k), tuple) else shape.get(k, 1)) if k in shape else 1
        img, _ = czi.read_image(C=0, Z=0, V=0)
        img = np.squeeze(img)
        self.dims = set(czi.dims)
        super().__init__(n_rows, n_cols, img.shape[0], img.shape[1], img.dtype, get("C"), get("Z"),
                         overlap, meander, rounding)

    def read(self, v, c, z, y0, y1, x0, x1):
        czi = getattr(self._local, "czi", None)
        if czi is None:
            czi = self._local.czi = self.CziFile(self.path)
        kw = {"C": c, "Z": z, "V": v}
        if "T" in self.dims:
            kw["T"] = 0
        if "S" in self.dims:
            kw["S"] = 0
        img, _ = retry(lambda: czi.read_image(**kw), Path(self.path).name)
        return np.squeeze(img)[y0:y1, x0:x1]


# ==============================================================================
# Finding samples
# ==============================================================================

def tile_table(path):
    df = pd.read_excel(path)
    return [(str(r.iloc[0]).strip(), int(r.iloc[2]), int(r.iloc[3]), r.iloc[4] if len(r) > 4 else None)
            for _, r in df.iterrows() if not pd.isna(r.iloc[0])]


def find_tile_row(name, rows):
    for ident, ncols, nrows, z in rows:
        if ident in name:
            return ident, ncols, nrows, z
    return None


def list_samples(cfg):
    """[(sample name, path)] for the chosen SOURCE."""
    root = Path(cfg["INPUT_DIR"])
    if cfg["SOURCE"] in ("individual_tiles", "python_stitched"):
        items = [(d.name, d) for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith((".", "_"))]
    else:
        items = [(p.stem, p) for p in sorted(root.glob("*.czi"))]
    if cfg["SAMPLES"]:
        items = [it for it in items if any(s in it[0] for s in cfg["SAMPLES"])]
    return items


def open_tiles(cfg, name, path, rows):
    hit = find_tile_row(name, rows)
    if hit is None:
        raise LookupError("no matching identifier in TILE_EXCEL")
    ident, ncols, nrows, zval = hit
    rounding = cfg["STEP_ROUNDING"]
    if cfg["SOURCE"] == "individual_tiles":
        src = IndividualTiles(path, nrows, ncols, cfg["OVERLAP_FRACTION"], cfg["MEANDER"],
                              "floor" if rounding == "auto" else rounding)
    else:
        src = MultiTileCzi(path, nrows, ncols, cfg["OVERLAP_FRACTION"], cfg["MEANDER"],
                           "round" if rounding == "auto" else rounding)
    z_list = [z for z in parse_tile_z(zval, src.total_z)]
    return src, ident, z_list


# ==============================================================================
# MODE: stitch
# ==============================================================================

def do_stitch(cfg):
    rows = tile_table(cfg["TILE_EXCEL"])
    for name, path in list_samples(cfg):
        log(f"\n=== Stitch: {name}")
        try:
            src, ident, z_list = open_tiles(cfg, name, path, rows)
        except Exception as e:
            log(f"   [SKIP] {e}")
            continue
        # output folder: sample folder name (individual tiles) or identifier (multi-tile), as before
        out_root = Path(cfg["OUTPUT_DIR"]) / (name if cfg["SOURCE"] == "individual_tiles" else ident)
        log(f"   grid {src.n_rows} x {src.n_cols}, tile {src.tile_h} x {src.tile_w}, mosaic "
            f"{src.mosaic_h} x {src.mosaic_w}, {len(z_list)} slices, {src.n_ch} channels -> {out_root}")
        jobs = []
        for c in range(src.n_ch):
            (out_root / f"ch{c}").mkdir(parents=True, exist_ok=True)
            for z in z_list:
                out = out_root / f"ch{c}" / f"{ident}_z{z:04d}.tif"
                if cfg["SKIP_EXISTING"] and out.exists():
                    continue
                jobs.append((c, z, out))
        t, done = time.time(), 0

        def work(job):
            c, z, out = job
            img = src.blend(c, z, 0, src.mosaic_h, 0, src.mosaic_w)
            retry(lambda: tiff.imwrite(str(out), img), out.name)

        with ThreadPoolExecutor(cfg["N_THREADS"]) as ex:
            for _ in ex.map(work, jobs):
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    eta = (time.time() - t) / done * (len(jobs) - done)
                    sys.stdout.write(f"\r   {done}/{len(jobs)} slices, ETA {time.strftime('%H:%M:%S', time.gmtime(eta))}")
                    sys.stdout.flush()
        log(f"\n   done in {(time.time() - t) / 60:.1f} min")


# ==============================================================================
# MODE: mip
# ==============================================================================

def czi_channel_for_mip(doc, label):
    """'ch0' -> 0; 'auto488' -> channel with excitation closest to 488 nm (as MIP_CZI.py)."""
    if str(label).lower() != "auto488":
        return ch_index(label)
    try:
        ch = (doc.metadata["ImageDocument"]["Metadata"]["Information"]["Image"]["Dimensions"]["Channels"]["Channel"])
        ch = [ch] if isinstance(ch, dict) else ch
        exc = [abs(round(float(c.get("ExcitationWavelength"))) - 488) for c in ch]
        best = int(np.argmin(exc))
        if exc[best] <= 20:
            return best
    except Exception:
        pass
    log("   [WARNING] no 488 nm channel found in metadata - using C=0")
    return 0


def do_mip(cfg):
    out_dir = Path(cfg["OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = tile_table(cfg["TILE_EXCEL"]) if cfg["SOURCE"] in ("individual_tiles", "multitile_czi") else None
    nt = cfg["N_THREADS"]
    for name, path in list_samples(cfg):
        out = out_dir / f"{name}_{cfg['MIP_CHANNEL']}_MIP.tif"
        if cfg["SKIP_EXISTING"] and out.exists():
            log(f"[SKIP] {out.name} exists")
            continue
        log(f"\n=== MIP: {name}")
        t = time.time()
        try:
            if cfg["SOURCE"] == "python_stitched":
                files = sorted((path / cfg["MIP_CHANNEL"]).glob("*.tif*"))
                if not files:
                    raise FileNotFoundError(f"no slices in {path / cfg['MIP_CHANNEL']}")
                mip = parallel_max([lambda f=f: retry(lambda: tiff.imread(str(f)), f.name) for f in files], nt)
            elif cfg["SOURCE"] == "stitched_czi":
                from pylibCZIrw import czi as pyczi
                with pyczi.open_czi(str(path)) as doc:
                    c = czi_channel_for_mip(doc, cfg["MIP_CHANNEL"])
                    nz = doc.total_bounding_box.get("Z", (0, 1))[1]
                local = threading.local()

                def plane(z, c=c):
                    d = getattr(local, "doc", None)
                    if d is None:
                        d = local.doc = pyczi.CziReader(str(path))
                    p = retry(lambda: d.read(plane={"C": c, "Z": z}), path.name)
                    return p[:, :, 0] if p.ndim == 3 else p
                mip = parallel_max([lambda z=z: plane(z) for z in range(nz)], nt)
            else:
                src, ident, z_list = open_tiles(cfg, name, path, rows)
                c = ch_index(cfg["MIP_CHANNEL"])
                # each slice is blended in memory (nothing written) and the maximum is kept
                mip = parallel_max([lambda z=z: src.blend(c, z, 0, src.mosaic_h, 0, src.mosaic_w) for z in z_list], nt)
        except Exception as e:
            log(f"   [FAILED] {e}")
            continue
        tiff.imwrite(str(out), mip)
        log(f"   saved {out.name}  ({time.time() - t:.0f} s)")


def parallel_max(plane_fns, n_threads):
    mip = None
    with ThreadPoolExecutor(n_threads) as ex:
        for i, p in enumerate(ex.map(lambda f: f(), plane_fns)):
            if p is None:
                continue
            mip = p.copy() if mip is None else np.maximum(mip, p, out=mip)
            if (i + 1) % 50 == 0:
                sys.stdout.write(f"\r   {i + 1}/{len(plane_fns)} slices")
                sys.stdout.flush()
    return mip


# ==============================================================================
# MODE: crop
# ==============================================================================

def read_rows_only(path, y, h, x, w):
    """Crop of a single-slice uncompressed TIFF, reading only the ROI rows (falls back to whole slice)."""
    def _read():
        with tiff.TiffFile(str(path)) as tf:
            page = tf.pages[0]
            H, W = page.shape[:2]
            y0, y1, x0, x1 = max(0, y), min(H, y + h), max(0, x), min(W, x + w)
            offs, cnts = page.dataoffsets, page.databytecounts
            contiguous = len(offs) > 0 and all(offs[i] + cnts[i] == offs[i + 1] for i in range(len(offs) - 1))
            if (contiguous and page.compression == 1 and len(page.shape) == 2
                    and sum(cnts) == H * W * page.dtype.itemsize):
                dt = page.dtype.newbyteorder(tf.byteorder)
                fh = tf.filehandle
                fh.seek(offs[0] + y0 * W * dt.itemsize)
                rows = np.frombuffer(fh.read((y1 - y0) * W * dt.itemsize), dt).reshape(y1 - y0, W)
                return np.ascontiguousarray(rows[:, x0:x1]).astype(page.dtype, copy=False)
            return np.ascontiguousarray(page.asarray()[y0:y1, x0:x1])
    return retry(_read, Path(path).name)


def match_one(ident, samples):
    hits = [s for s in samples if ident.lower() in s[0].lower()]
    if len(hits) == 1:
        return hits[0]
    exact = [s for s in hits if s[0].lower() == ident.lower()]
    if len(exact) == 1:
        return exact[0]
    raise LookupError(f"{'no' if not hits else len(hits)} sample(s) match '{ident}'"
                      + ("" if not hits else ": " + ", ".join(s[0] for s in hits)))


def do_crop(cfg):
    out_dir = Path(cfg["OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rois = pd.read_excel(cfg["ROI_EXCEL"])
    need = {"Folder_Identifier", "ROI_Name", "X", "Y", "Width", "Height", "Z"}
    if need - set(rois.columns):
        sys.exit(f"ROI_EXCEL is missing column(s): {need - set(rois.columns)}")
    samples = list_samples(cfg)
    tiles_src = cfg["SOURCE"] in ("individual_tiles", "multitile_czi")
    # tile grid either in the ROI Excel itself (columns Tile_Columns, Tile_Rows, optional Stitch_Z)
    # or in the separate stitching Excel (TILE_EXCEL)
    grid_in_roi = tiles_src and {"Tile_Columns", "Tile_Rows"} <= set(rois.columns)
    rows = tile_table(cfg["TILE_EXCEL"]) if tiles_src and not grid_in_roi else None
    if tiles_src:
        log("Tile grid from: " + ("the ROI Excel (Tile_Columns / Tile_Rows)" if grid_in_roi else "TILE_EXCEL"))
    nt = cfg["N_THREADS"]
    t_all, failed = time.time(), []

    for ident, group in rois.groupby("Folder_Identifier", sort=False):
        ident = str(ident)
        log(f"\n=== {ident}")
        try:
            name, path = match_one(ident, samples)
            log(f"   source: {name}")
            if grid_in_roi:
                g0 = group.iloc[0]
                sz = g0["Stitch_Z"] if "Stitch_Z" in group.columns else None
                rows = [(ident, int(g0["Tile_Columns"]), int(g0["Tile_Rows"]), sz)]
            opener = open_sample_for_crop(cfg, name, path, rows)
        except Exception as e:
            log(f"   [SKIP] {e}")
            failed.append(ident)
            continue
        for _, r in group.iterrows():
            x, y, w, h = int(r["X"]), int(r["Y"]), int(r["Width"]), int(r["Height"])
            for ch_label, ch_name in cfg["CHANNELS"].items():
                out = out_dir / f"{ident}_{r['ROI_Name']}_{ch_name}.tif"
                if cfg["SKIP_EXISTING"] and out.exists():
                    log(f"   [SKIP] {out.name} exists")
                    continue
                try:
                    planes, info = opener(ch_label, r["Z"], x, y, w, h)
                    if not planes:
                        log(f"   [SKIP] {out.name}: no slices in the requested Z range")
                        continue
                    t = time.time()
                    write_stack(out, planes, nt)
                    log(f"   [OK] {out.name}  ({info}, {len(planes)} slices, {time.time() - t:.0f} s)")
                except Exception as e:
                    log(f"   [FAILED] {out.name}: {e}  (unfinished file kept as ..._INCOMPLETE.tif)")
                    failed.append(f"{ident} {r['ROI_Name']} {ch_name}")
                gc.collect()
    log(f"\nAll done in {(time.time() - t_all) / 60:.1f} min" + (f"; {len(failed)} failed: {failed}" if failed else ""))


def open_sample_for_crop(cfg, name, path, rows):
    """Returns f(ch_label, z_value, x, y, w, h) -> (list of plane functions, description)."""
    src_type = cfg["SOURCE"]
    if src_type == "python_stitched":
        def opener(ch_label, zval, x, y, w, h):
            files = sorted((path / ch_label).glob("*.tif*"))
            zs = parse_roi_z(zval, len(files))
            return [lambda f=files[z]: read_rows_only(f, y, h, x, w) for z in zs], "stitched slices"
        return opener

    if src_type == "stitched_czi":
        from pylibCZIrw import czi as pyczi
        with pyczi.open_czi(str(path)) as doc:
            rect = doc.total_bounding_rectangle
            nz = doc.total_bounding_box.get("Z", (0, 1))[1]
            ox, oy, W, H = rect.x, rect.y, rect.w, rect.h
        local = threading.local()

        def opener(ch_label, zval, x, y, w, h):
            c = ch_index(ch_label)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)

            def plane(z):
                d = getattr(local, "doc", None)
                if d is None:
                    d = local.doc = pyczi.CziReader(str(path))
                p = retry(lambda: d.read(roi=(ox + x0, oy + y0, x1 - x0, y1 - y0), plane={"C": c, "Z": z}), path.name)
                return p[:, :, 0] if p.ndim == 3 else p
            return [lambda z=z: plane(z) for z in parse_roi_z(zval, nz)], "stitched CZI"
        return opener

    src, ident, z_list = open_tiles(cfg, name, path, rows)

    def opener(ch_label, zval, x, y, w, h):
        c = ch_index(ch_label)
        y0, y1 = max(0, y), min(src.mosaic_h, y + h)
        x0, x1 = max(0, x), min(src.mosaic_w, x + w)
        zs = [z_list[p] for p in parse_roi_z(zval, len(z_list))]   # positions in the stitched stack -> CZI Z
        ntile = sum(1 for (ty, tx) in src.origin.values()
                    if max(y0, ty) < min(y1, ty + src.tile_h) and max(x0, tx) < min(x1, tx + src.tile_w))
        return [lambda z=z: src.blend(c, z, y0, y1, x0, x1) for z in zs], f"from {ntile} of {len(src.origin)} tiles"
    return opener


# ==============================================================================
# Settings
# ==============================================================================

def load_settings():
    path = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")),
                     Path(__file__).with_suffix(".json")))
    if not path.exists():
        path.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        log(f"Created settings file:\n    {path}\nEdit MODE, SOURCE and the folders in it, then run again.")
        sys.exit(0)
    with open(path, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **json.load(f)}
    if cfg["SOURCE"] not in SOURCES:
        sys.exit(f"SOURCE must be one of {SOURCES}")
    if cfg["MODE"] == "stitch" and cfg["SOURCE"] not in ("individual_tiles", "multitile_czi"):
        sys.exit("MODE 'stitch' needs SOURCE 'individual_tiles' or 'multitile_czi'")
    cfg["N_THREADS"] = max(1, int(cfg["N_THREADS"]))
    log(f"Settings: {path}\nMODE {cfg['MODE']} | SOURCE {cfg['SOURCE']} | {cfg['N_THREADS']} threads")
    return cfg


if __name__ == "__main__":
    cfg = load_settings()
    {"stitch": do_stitch, "mip": do_mip, "crop": do_crop}[cfg["MODE"]](cfg)
