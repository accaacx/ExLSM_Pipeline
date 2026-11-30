"""
Brp_Seg_SNR_Watershed_Batch.py
==============================
Segments Brp (nc82) puncta in every TIFF stack of a folder.
New version of Brp_Seg_FloodFill_Watershed_Batch.py with these changes:

  * Brightness is measured relative to the local background, in units of the
    image noise ("SNR"), so the same settings work on bright and dim images
    and at all depths.
  * Puncta = connected regions brighter than `threshold` (in noise units).
  * Touching puncta are split by watershed at every peak that rises at least
    `prominence` (noise units) above the dip between it and its neighbour.
    The split is KEPT - the old line  ndi.label(labeled_stack > 0)  that fused
    the watershed pieces back together is gone.
  * Small objects (< min_size voxels) are removed as whole puncta before the
    split, so puncta are no longer trimmed or cut apart by the size filter.
  * Labels are numbered 1..N, so the highest label = number of puncta.

Settings are read from Brp_Seg_SNR_Watershed_Batch.json next to this script
(created with default values on the first run). Parameters:
  sigma       smoothing in voxels; a number, or [z, y, x]
  bg_radius   radius of the local background estimate, in XY pixels
  threshold   minimum brightness of a punctum, in noise units
  prominence  how far a peak must rise above the dip to its neighbour to become
              its own punctum, in noise units (0 = never split)
  min_size    smallest punctum kept, in voxels
  max_size    largest region kept, in voxels (0 = no limit). Bigger regions are not puncta
              (e.g. the connected rings of nc82 around cell bodies at the edge of the
              neuropil) and are left out; splitting them needs tens of GB of memory.
and, outside PARAMS:
  FILE_PATTERN  which files in INPUT_FOLDER to segment, e.g. "*_nc82.tif" when the
              GFP crops are in the same folder
  N_CORES     number of CPU cores to use (results are identical for any value;
              each extra core needs roughly 2 GB more RAM for large stacks)

Each image is processed in its own child process. If an image crashes Python
(e.g. "Segmentation fault" from an old scikit-image) or fails with an error, the
batch skips it, goes on with the next image, and adds it to
Brp_Seg_SNR_problem_images.txt in OUTPUT_FOLDER so it can be redone elsewhere.

Defaults (sigma 0.8, threshold 6, prominence 4) were chosen on 123 DL1_adPN
calyx boutons so that the Brp puncta per bouton match the FlyEM counts
(mean 43, median 42 vs FlyEM 42.7 / 47). sigma 1.2, threshold 4, prominence 1
matches equally well.
"""
import csv
import fnmatch
import gc
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

DEFAULTS = {
    "INPUT_FOLDER": "F:/SS01269_PN_50ms3Hz/Pre/Brp_raw",
    "OUTPUT_FOLDER": "F:/SS01269_PN_50ms3Hz/Pre/Brp_masks_SNR",
    "PARAMS": {
        "sigma": 0.8,
        "bg_radius": 20,
        "threshold": 6.0,
        "prominence": 4.0,
        "min_size": 50,
        "max_size": 100000
    },
    "FILE_PATTERN": "*.tif",
    "OVERWRITE": False,
    "N_CORES": 1
}


# ------------------------------------------------------------------------------
# Segmentation
# ------------------------------------------------------------------------------

def snr_slab(img, sigma, bg_radius):
    """Smoothed image minus local background, divided by the background noise."""
    s = ndi.gaussian_filter(img.astype(np.float32), sigma)
    k = 4                                                    # background on a 4x smaller grid (fast)
    r = max(1, int(round(bg_radius / k)))
    bg = ndi.median_filter(s[:, ::k, ::k], size=(3, 2 * r + 1, 2 * r + 1))
    bg = ndi.gaussian_filter(bg, (1, r, r))
    bg = ndi.zoom(bg, (1, s.shape[1] / bg.shape[1], s.shape[2] / bg.shape[2]), order=1)[:, :s.shape[1], :s.shape[2]]
    s[:, :bg.shape[1], :bg.shape[2]] -= bg
    del bg
    res = s[:, ::2, ::2]
    noise = 1.4826 * np.median(np.abs(res - np.median(res)))
    s /= max(noise, 1e-6)
    return s


def snr_volume(img, sigma=0.8, bg_radius=20, slab=32, overlap=8, n_cores=1):
    """SNR of the whole stack, computed in overlapping Z-slabs (less memory; follows dimming with depth).
    With n_cores > 1, several slabs are processed at the same time."""
    Z = img.shape[0]
    out = np.zeros(img.shape, np.float32)
    starts = list(range(0, Z, slab))
    done = [0]
    lock = threading.Lock()

    def one(z0):
        a, b = max(0, z0 - overlap), min(Z, z0 + slab + overlap)
        s = snr_slab(np.asarray(img[a:b]), sigma, bg_radius)
        n = min(slab, Z - z0)
        out[z0:z0 + n] = s[z0 - a:z0 - a + n]
        with lock:
            done[0] += 1
            print(f"    [{time.strftime('%H:%M:%S')}] slab {done[0]}/{len(starts)} done", flush=True)

    with ThreadPoolExecutor(max(1, int(n_cores))) as ex:
        list(ex.map(one, starts))
    return out


def _split_one(snr_box, m, prominence, conn):
    """Split one thresholded region at its prominent peaks. Returns local labels (0 = not split)."""
    if not prominence or prominence <= 0:
        return None, 0
    v = np.where(m, snr_box, snr_box[m].min())
    seeds, k = ndi.label(h_maxima(v, prominence) & m, conn)
    if k <= 1:
        return None, k
    return watershed(-v, seeds, mask=m), k


def segment_puncta(snr, threshold=6.0, prominence=4.0, min_size=50, max_size=100000, n_cores=1, batch=5000):
    """Threshold, then split each region at its prominent peaks. Returns uint32 labels 1..N.
    Regions are split in parallel (n_cores); numbering is the same for any n_cores."""
    conn = ndi.generate_binary_structure(3, 3)
    lab = np.empty(snr.shape, np.int32)
    n = ndi.label(snr > threshold, conn, output=lab)
    sizes = np.zeros(n + 1, np.int64)                       # region sizes, counted in Z chunks:
    for z0 in range(0, lab.shape[0], 16):                   # np.bincount on the whole stack makes a
        sizes += np.bincount(lab[z0:z0 + 16].ravel(), minlength=n + 1)   # 64-bit copy (8 bytes/voxel)
    too_big = int((sizes[1:] > max_size).sum()) if max_size and max_size > 0 else 0
    if too_big:
        print(f"    {too_big} region(s) bigger than max_size ({max_size} voxels) left out - not puncta")
    objs = [(i, sl) for i, sl in enumerate(ndi.find_objects(lab), 1)
            if sl is not None and sizes[i] >= min_size and not (max_size and max_size > 0 and sizes[i] > max_size)]

    def work(item):
        i, sl = item
        m = lab[sl] == i
        return sl, m, _split_one(snr[sl], m, prominence, conn)

    print(f"    [{time.strftime('%H:%M:%S')}] {len(objs)} regions to check and split", flush=True)
    nxt = 1
    with ThreadPoolExecutor(max(1, int(n_cores))) as ex:
        for s0 in range(0, len(objs), batch):                 # in batches to limit memory
            if s0:
                print(f"    [{time.strftime('%H:%M:%S')}] {s0}/{len(objs)} regions done "
                      f"({100 * s0 // len(objs)}%)", flush=True)
            for sl, m, (w, k) in ex.map(work, objs[s0:s0 + batch]):
                sub = lab[sl]                                 # final labels are written into `lab` itself
                if w is None:                                 # (as negative numbers, so they never mix with
                    sub[m] = -nxt                             # the region numbers still to be processed);
                    nxt += 1                                  # saves a whole extra stack of memory
                else:
                    sub[m] = -(w[m] + (nxt - 1)).astype(np.int32)
                    nxt += k
    for z0 in range(0, lab.shape[0], 16):                     # drop regions < min_size or > max_size, make labels positive
        c = lab[z0:z0 + 16]
        c[c > 0] = 0
        np.negative(c, out=c)
    return lab.view(np.uint32)


def segment_file(image_path, output_path, sigma=0.8, bg_radius=20, threshold=6.0, prominence=4.0, min_size=50, max_size=100000, n_cores=1):
    t = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Loading image ...")
    try:
        img = tifffile.memmap(image_path, mode="r")       # uncompressed TIFF: read slab by slab
    except Exception:
        img = tifffile.imread(image_path)
    print(f"[{time.strftime('%H:%M:%S')}] Brightness relative to background (shape {img.shape}) ...")
    snr = snr_volume(img, sigma, bg_radius, n_cores=n_cores)
    del img
    gc.collect()
    print(f"[{time.strftime('%H:%M:%S')}] Finding and splitting puncta ...")
    labels = segment_puncta(snr, threshold, prominence, min_size, max_size, n_cores=n_cores)
    del snr
    gc.collect()
    n = int(labels.max())
    print(f"[{time.strftime('%H:%M:%S')}] {n} puncta. Saving ...")
    tmp = output_path + ".part"                          # a crash while saving leaves no half-written result
    tifffile.imwrite(tmp, labels, bigtiff=True, compression="zlib")
    os.replace(tmp, output_path)
    print(f"Finished in {(time.time() - t) / 60:.1f} min")
    return n


# ------------------------------------------------------------------------------
# Batch
# ------------------------------------------------------------------------------

def _child(image_path, output_path, n_cores, params, q):
    """Runs in a separate process, so a crash here cannot stop the batch."""
    try:
        n = segment_file(image_path, output_path, n_cores=n_cores, **params)
        q.put(("OK", f"{n} puncta"))
    except MemoryError:
        q.put(("MemoryError", "Out of memory"))
    except Exception as e:
        q.put((type(e).__name__, str(e)))


def run_isolated(image_path, output_path, n_cores, params):
    """Segment one image in a child process. Returns (status, message)."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(image_path, output_path, n_cores, params, q))
    p.start()
    p.join()
    try:
        return q.get(timeout=10)
    except Exception:
        pass
    code = p.exitcode
    if os.path.exists(output_path + ".part"):
        os.remove(output_path + ".part")
    if code == -11:
        return "Crashed", "Segmentation fault (Python crashed inside a library)"
    if code == -9:
        return "Crashed", "Killed (most likely out of memory)"
    return "Crashed", f"Child process ended with exit code {code}"


def load_settings():
    path = Path(next((a for a in sys.argv[1:] if a.lower().endswith(".json")),
                     Path(__file__).with_suffix(".json")))
    if not path.exists():
        path.write_text(json.dumps(DEFAULTS, indent=4), encoding="utf-8")
        print(f"Created settings file:\n    {path}\nEdit the folders in it, then run this script again.")
        sys.exit(0)
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    params = {**DEFAULTS["PARAMS"], **cfg.get("PARAMS", {})}
    print(f"Settings: {path}\nParameters: {params}")
    n_cores = int(cfg.get("N_CORES", 1))
    avail = os.cpu_count() or 1
    if n_cores > avail:
        print(f"N_CORES = {n_cores} but this computer has {avail} cores - using {avail}")
        n_cores = avail
    print(f"Using {n_cores} CPU core(s)")
    return cfg["INPUT_FOLDER"], cfg["OUTPUT_FOLDER"], params, cfg.get("OVERWRITE", False), n_cores, cfg.get("FILE_PATTERN", "*.tif")


if __name__ == "__main__":
    input_folder, output_folder, params, overwrite, n_cores, pattern = load_settings()
    os.makedirs(output_folder, exist_ok=True)
    log_path = os.path.join(output_folder, "Brp_Seg_SNR_log.csv")
    problem_path = os.path.join(output_folder, "Brp_Seg_SNR_problem_images.txt")
    files = sorted(f for f in os.listdir(input_folder)
                   if f.lower().endswith((".tif", ".tiff")) and fnmatch.fnmatch(f, pattern))
    if not files:
        print(f"No TIFF files found in {input_folder}")

    ok = failed = 0
    for i, filename in enumerate(files, 1):
        stem = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"{stem}_SNR.tif")
        print(f"\n=== [{i}/{len(files)}] {filename} ===")
        if os.path.exists(output_path) and not overwrite:
            print("Already done - skipped (set OVERWRITE to true to redo)")
            continue
        status, msg = run_isolated(os.path.join(input_folder, filename), output_path, n_cores, params)
        if status == "OK":
            ok += 1
        else:
            failed += 1
            print(f"[ERROR] {status}: {msg} - skipped, added to {problem_path}")
            with open(problem_path, "a", encoding="utf-8") as f:
                f.write(f"{filename}\t{status}: {msg}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["Timestamp", "Filename", "Status", "Message", "Parameters"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), filename, status, msg, json.dumps(params)])
        gc.collect()

    print(f"\nFinished. Successful: {ok} | Failed: {failed} | Log: {log_path}")
    if failed:
        print(f"Problem images listed in: {problem_path}")
