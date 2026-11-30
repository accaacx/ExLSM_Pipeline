"""
review_bouton_masks.py
======================
Review (and correct) the DL1 neuron and bouton masks in napari, the same way
as review_soma_masks.py: one image after the other, masks drawn as outlines,
Good / Needs fix buttons, a note, and every verdict saved in review_log.csv.

What is shown
  image     the GFP stack, 4x smaller in X and Y (from predict_bouton_neuron's
            cache folder: <name>_ds4_raw.tif) - opens in seconds
  neuron    the whole DL1 neuron            (<name>_neuron_small.tif)
  boutons   the boutons, one colour each    (<name>_boutons_small.tif)
The masks were made on this same 4x smaller grid, so nothing is lost by
reviewing here.

Side panel (or keyboard):
    Previous / Next          PageUp / PageDown
    Good                     Shift+G
    Needs fix                Shift+X
    Save mask edits          Shift+S   (saves both masks; originals backed up once)
    Outline <-> filled       Shift+C
    Note box                 optional comment saved with the verdict

Editing: select the "neuron" or "boutons" layer on the left and use napari's
Labels tools (paint, erase, fill, pick a new label number for a new bouton ...),
then press Save. When saved, the script also
  - removes bouton labels smaller than MIN_BOUTON_VOXELS (left-over scraps from
    painting/erasing; real boutons are far bigger), and lists them in the panel,
  - rewrites the full-resolution masks (<name>_neuron.tif, <name>_boutons.tif)
    in the background, so quantify_brp.py uses your corrections
    (UPDATE_FULL_RESOLUTION), and
  - optionally writes the corrected boutons as "<name> - Labels.tif" into
    TRAINING_LABEL_DIR, the format train_bouton_neuron.py learns from.
    (The bouton model learns from bouton labels; neuron edits improve the
    masks used for quantification but are not used for training.)

Settings: review_bouton_masks.json next to this script (created on first run).
Requires napari (with its bundled magicgui) and tifffile.
"""
import csv
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import script_config

DEFAULTS = {
    # predict_bouton_neuron's cache folder (holds <name>_ds4_raw.tif)
    "IMAGE_DIR": "F:/Bouton_Seg_Training/_cache",
    # predict_bouton_neuron's output folder (holds the *_small.tif and full-resolution masks)
    "MASK_DIR": "F:/SS01269_KC_50ms3Hz/Pre/Bouton_masks",
    "REDUCE_XY": 4,
    "START_AT_FIRST_UNREVIEWED": True,
    # outline thickness in pixels (0 = filled)
    "OUTLINE_WIDTH": 1,
    # after saving, rewrite <name>_neuron.tif / <name>_boutons.tif at full resolution
    "UPDATE_FULL_RESOLUTION": True,
    # on Save, bouton labels with fewer voxels than this (on the reduced grid) are removed as scraps.
    # 250 voxels ~ 200 um3 (expanded) at 0.229 um pixels and REDUCE_XY 4; the prediction itself never makes
    # boutons below 500 voxels, so only hand-edit left-overs are affected. 0 = off.
    "MIN_BOUTON_VOXELS": 250,
    # optional: folder for corrected bouton labels for retraining (null = off)
    "TRAINING_LABEL_DIR": None,
}
cfg = script_config.load_config(__file__, DEFAULTS)
IMAGE_DIR, MASK_DIR = Path(cfg["IMAGE_DIR"]), Path(cfg["MASK_DIR"])
F = int(cfg["REDUCE_XY"])
IMG_SUFFIX = f"_ds{F}_raw"
LOG_PATH = MASK_DIR / "review_log.csv"
BACKUP_DIR = MASK_DIR / "_original_masks"
LOG_FIELDS = ["file", "verdict", "note", "mask_edited", "saved_at",
              "n_boutons", "bouton_volumes_voxels", "neuron_voxels", "reviewed_at"]


# ------------------------------------------------------------------------------
# Files
# ------------------------------------------------------------------------------

def find_sets():
    """[(name, image, neuron_small, boutons_small)] for every image with both masks."""
    sets, missing = [], []
    for nb in sorted(MASK_DIR.glob("*_boutons_small.tif")):
        name = nb.name[:-len("_boutons_small.tif")]
        nn = MASK_DIR / f"{name}_neuron_small.tif"
        img = IMAGE_DIR / f"{name}{IMG_SUFFIX}.tif"
        if nn.exists() and img.exists():
            sets.append((name, img, nn, nb))
        else:
            missing.append(name)
    return sets, missing


def read_log():
    if not LOG_PATH.exists():
        return {}
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def write_log(log):
    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        for r in log.values():
            w.writerow({k: r.get(k, "") for k in LOG_FIELDS})


def summary(boutons, neuron):
    ids, counts = np.unique(boutons, return_counts=True)
    keep = ids != 0
    return dict(n_boutons=int(keep.sum()), bouton_volumes_voxels=";".join(map(str, counts[keep])),
                neuron_voxels=int((neuron > 0).sum()))


def remove_small_labels(boutons, min_vox):
    """Set labels smaller than min_vox voxels to 0. Returns (boutons, [(label, voxels), ...] removed)."""
    if not min_vox:
        return boutons, []
    ids, counts = np.unique(boutons, return_counts=True)
    small = [(int(i), int(c)) for i, c in zip(ids, counts) if i != 0 and c < min_vox]
    if small:
        boutons = boutons.copy()
        boutons[np.isin(boutons, [i for i, _ in small])] = 0
    return boutons, small


def contrast(img):
    lo, hi = np.percentile(img, [1.0, 99.8])
    return [float(lo), float(hi if hi > lo else lo + 1)]


def full_shape(name):
    """Shape of the full-resolution masks (= the original image)."""
    for suffix in ("_boutons.tif", "_neuron.tif"):
        p = MASK_DIR / f"{name}{suffix}"
        if p.exists():
            with tifffile.TiffFile(str(p)) as tf:
                s = tf.series[0].shape
                return (len(tf.pages),) + tuple(s[-2:]) if len(s) == 2 else tuple(s[-3:])
    return None


def write_training_labels(small, shape, path):
    """Bouton labels at full resolution, every pixel repeated FxF (training reduces them back exactly)."""
    Z, Y, X = shape

    def pages():
        for z in range(Z):
            s = small[min(z, small.shape[0] - 1)]
            full = np.repeat(np.repeat(s, F, 0), F, 1)
            out = np.zeros((Y, X), np.uint16)
            h, w = min(Y, full.shape[0]), min(X, full.shape[1])
            out[:h, :w] = full[:h, :w]
            yield out
    tifffile.imwrite(str(path), pages(), shape=(Z, Y, X), dtype=np.uint16, compression="zlib", bigtiff=True)


def update_full_resolution(name, boutons, neuron):
    """Rewrite the full-resolution masks from the corrected small masks (same method as the prediction)."""
    import bouton_neuron_core as core
    shape = full_shape(name)
    if shape is None:
        return f"{name}: no full-resolution masks found - skipped"
    core.write_full_res(neuron, shape, F, MASK_DIR / f"{name}_neuron.tif", binary=True)
    core.write_full_res(boutons, shape, F, MASK_DIR / f"{name}_boutons.tif")
    if cfg["TRAINING_LABEL_DIR"]:
        d = Path(cfg["TRAINING_LABEL_DIR"])
        d.mkdir(parents=True, exist_ok=True)
        write_training_labels(boutons, shape, d / f"{name} - Labels.tif")
    return f"{name}: full-resolution masks updated"


# ------------------------------------------------------------------------------
# Viewer
# ------------------------------------------------------------------------------

def main():
    import napari
    from magicgui.widgets import Container, Label, LineEdit, PushButton

    sets, missing = find_sets()
    if not sets:
        print(f"No image + neuron + bouton mask sets found.\n  images: {IMAGE_DIR} (*{IMG_SUFFIX}.tif)"
              f"\n  masks:  {MASK_DIR} (*_neuron_small.tif, *_boutons_small.tif)")
        return
    print(f"{len(sets)} image(s) to review.")
    if missing:
        print(f"{len(missing)} without image or both masks (not shown): " + ", ".join(missing[:10])
              + (" ..." if len(missing) > 10 else ""))

    log = read_log()
    state = dict(i=0, loaded=None, dirty_warned=False)
    if cfg["START_AT_FIRST_UNREVIEWED"]:
        todo = [k for k, s in enumerate(sets) if not log.get(s[0], {}).get("verdict")]
        state["i"] = todo[0] if todo else 0
    writer = ThreadPoolExecutor(1)          # full-resolution rewriting runs in the background, one at a time

    viewer = napari.Viewer(title="Bouton / neuron mask review")
    title, info, verdict_lbl, status = Label(value=""), Label(value=""), Label(value=""), Label(value="")
    note = LineEdit(label="Note")
    b_prev, b_next = PushButton(text="◀  Previous  (PgUp)"), PushButton(text="Next  ▶  (PgDn)")
    b_good, b_fix = PushButton(text="✔  Good  (Shift+G)"), PushButton(text="✘  Needs fix  (Shift+X)")
    b_save = PushButton(text="💾  Save mask edits  (Shift+S)")
    b_contour = PushButton(text="Outline / filled  (Shift+C)")
    panel = Container(widgets=[title, info, verdict_lbl, b_good, b_fix, note,
                               b_prev, b_next, b_save, b_contour, status])
    viewer.window.add_dock_widget(panel, area="right", name="Review")

    def layers():
        if "boutons" in viewer.layers and "neuron" in viewer.layers:
            return viewer.layers["boutons"], viewer.layers["neuron"]
        return None, None

    def is_dirty():
        lb, ln = layers()
        if lb is None or state["loaded"] is None:
            return False
        b0, n0 = state["loaded"]
        return not (np.array_equal(lb.data, b0) and np.array_equal(ln.data, n0))

    def progress_text():
        v = [log.get(s[0], {}) for s in sets]
        return (f"reviewed {sum(1 for r in v if r.get('verdict'))}/{len(sets)}  "
                f"(good {sum(1 for r in v if r.get('verdict') == 'good')}, "
                f"needs fix {sum(1 for r in v if r.get('verdict') == 'needs fix')}, "
                f"edited {sum(1 for r in v if r.get('mask_edited') == 'yes')})")

    def show(i):
        name, img_p, nn_p, nb_p = sets[i]
        img = np.squeeze(tifffile.imread(str(img_p)))
        boutons = np.squeeze(tifffile.imread(str(nb_p))).astype(np.int32)
        neuron = (np.squeeze(tifffile.imread(str(nn_p))) > 0).astype(np.int32)
        viewer.layers.clear()
        viewer.add_image(img, name="image", colormap="gray", contrast_limits=contrast(img))
        ln = viewer.add_labels(neuron, name="neuron", opacity=0.6)
        lb = viewer.add_labels(boutons, name="boutons", opacity=0.9)
        ln.contour = lb.contour = int(cfg["OUTLINE_WIDTH"])
        state["loaded"] = (boutons.copy(), neuron.copy())
        state["dirty_warned"] = False
        zs = np.flatnonzero((boutons > 0).any(axis=(1, 2)) | (neuron > 0).any(axis=(1, 2)))
        if zs.size:
            viewer.dims.set_current_step(0, int((zs[0] + zs[-1]) // 2))
        viewer.reset_view()
        viewer.layers.selection.active = lb
        sm = summary(boutons, neuron)
        title.value = f"<b>{i + 1} / {len(sets)}</b>  {name}"
        info.value = f"{img.shape} | {sm['n_boutons']} bouton(s) | neuron {sm['neuron_voxels']:,} voxels"
        prev = log.get(name)
        if prev:
            edited = " — masks edited & saved" if prev.get("mask_edited") == "yes" else ""
            verdict_lbl.value = f"Previous verdict: <b>{prev.get('verdict') or 'none'}</b>{edited}"
        else:
            verdict_lbl.value = "Not reviewed yet"
        note.value = prev.get("note", "") if prev else ""
        status.value = progress_text()
        viewer.title = f"Bouton / neuron mask review — {name}"

    def go(step):
        if is_dirty() and not state["dirty_warned"]:
            state["dirty_warned"] = True
            status.value = "⚠ Unsaved mask edits! Press Save, or press Previous/Next again to discard."
            return
        state["i"] = (state["i"] + step) % len(sets)
        show(state["i"])

    def set_verdict(v):
        name = sets[state["i"]][0]
        old = log.get(name, {})
        log[name] = dict(file=name, verdict=v, note=note.value, mask_edited=old.get("mask_edited") or "no",
                         saved_at=old.get("saved_at", ""), reviewed_at=datetime.now().isoformat(timespec="seconds"),
                         **summary(*state["loaded"]))          # masks as saved on disk
        write_log(log)
        if is_dirty():
            status.value = f"Marked '{v}' — but mask edits are NOT saved yet (press Save)."
            verdict_lbl.value = f"Verdict: <b>{v}</b>"
            return
        go(+1)

    def save():
        lb, ln = layers()
        if lb is None:
            return
        name, _, nn_p, nb_p = sets[state["i"]]
        BACKUP_DIR.mkdir(exist_ok=True)
        for p in (nn_p, nb_p):
            if not (BACKUP_DIR / p.name).exists():
                shutil.copy2(p, BACKUP_DIR / p.name)
        boutons, removed = remove_small_labels(np.asarray(lb.data), int(cfg.get("MIN_BOUTON_VOXELS") or 0))
        if removed:
            lb.data = boutons.astype(np.int32)          # show the cleaned mask
        boutons = boutons.astype(np.uint16 if boutons.max() < 65536 else np.uint32)
        neuron = (np.asarray(ln.data) > 0) | (boutons > 0)          # boutons are always part of the neuron
        tifffile.imwrite(str(nb_p), boutons, compression="zlib")
        tifffile.imwrite(str(nn_p), (neuron * 255).astype(np.uint8), compression="zlib")
        state["loaded"] = (boutons.astype(np.int32), neuron.astype(np.int32))
        state["dirty_warned"] = False
        entry = log.get(name, dict(file=name, verdict="", note=note.value))
        entry.update(mask_edited="yes", saved_at=datetime.now().isoformat(timespec="seconds"),
                     **summary(boutons, neuron))
        log[name] = entry
        write_log(log)
        msg = f"Saved {name} (originals kept in {BACKUP_DIR.name})"
        if removed:
            msg += (f" — removed {len(removed)} tiny label(s) < {cfg['MIN_BOUTON_VOXELS']} voxels: "
                    + ", ".join(f"#{i} ({c} vox)" for i, c in removed))
            print("  " + msg)
        if cfg["UPDATE_FULL_RESOLUTION"]:
            fut = writer.submit(update_full_resolution, name, boutons.copy(), neuron.astype(np.uint8))
            fut.add_done_callback(lambda f: print("  " + (f.result() if not f.exception() else f"ERROR: {f.exception()}")))
            msg += " — full-resolution masks are being rewritten in the background (see console)"
        status.value = msg

    def toggle_contour():
        lb, ln = layers()
        if lb is not None:
            w = 0 if lb.contour else int(cfg["OUTLINE_WIDTH"]) or 1
            lb.contour = ln.contour = w

    b_prev.changed.connect(lambda *_: go(-1))
    b_next.changed.connect(lambda *_: go(+1))
    b_good.changed.connect(lambda *_: set_verdict("good"))
    b_fix.changed.connect(lambda *_: set_verdict("needs fix"))
    b_save.changed.connect(lambda *_: save())
    b_contour.changed.connect(lambda *_: toggle_contour())
    for key, fn in (("PageUp", lambda v: go(-1)), ("PageDown", lambda v: go(+1)),
                    ("Shift-G", lambda v: set_verdict("good")), ("Shift-X", lambda v: set_verdict("needs fix")),
                    ("Shift-S", lambda v: save()), ("Shift-C", lambda v: toggle_contour())):
        viewer.bind_key(key, fn, overwrite=True)

    show(state["i"])
    napari.run()

    print("Waiting for full-resolution masks still being written ...")
    writer.shutdown(wait=True)
    print("\n" + progress_text())
    fixes = [r["file"] for r in log.values() if r.get("verdict") == "needs fix"]
    if fixes:
        print("Needs fix:\n    " + "\n    ".join(fixes))
    print(f"Review log: {LOG_PATH}")


if __name__ == "__main__":
    main()
