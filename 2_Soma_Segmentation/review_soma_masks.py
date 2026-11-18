"""
review_soma_masks.py
====================
Quick review of soma masks in napari.

Opens every image that has a matching "<image name> - Labels.tif" one after the
other. The mask is drawn as a coloured OUTLINE on top of the raw image, so
there is no layer setup, no blending to change — just look and click.

Side panel (or keyboard):
    Previous / Next          PageUp / PageDown
    Good                     Shift+G
    Needs fix                Shift+X
    Save mask                Shift+S   (saves your edits back to the mask file;
                                        the original is backed up once)
    Outline <-> filled       Shift+C
    Note box                 optional comment saved with the verdict

Every verdict is written immediately to review_log.csv (in the mask folder),
so you can stop at any time and continue later — the viewer starts at the
first image you have not reviewed yet. The log also records whether you saved
an edited mask (mask_edited = yes, with saved_at), and the soma sizes always
come from the mask as saved on disk, not from unsaved edits.

You can still edit the mask with napari's normal Labels tools (paint, erase,
fill ...) and press Save. If you move on with unsaved edits, the tool warns
you; press Next again to discard them.

Requires napari (with its bundled magicgui) and tifffile.
"""
import csv
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile
import script_config

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Settings are read from review_soma_masks.json (same folder). The values below are
# only the defaults used to create that file the first time.
DEFAULTS = {
    # Folder with the raw images
    "IMAGE_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs",
    # Folder with the "<image> - Labels.tif" files; null = same folder as the images
    "LABEL_DIR": "F:/Expansion_Rate_Calculation/SS01269_KC_50ms,3Hz_Soma/Soma_Imgs/Predictions_2nd",
    # Start at the first image without a verdict (false = always start at the first image)
    "START_AT_FIRST_UNREVIEWED": True,
    # Outline thickness in pixels (0 = filled masks)
    "OUTLINE_WIDTH": 0,
}
cfg = script_config.load_config(__file__, DEFAULTS)
IMAGE_DIR = Path(cfg["IMAGE_DIR"])
LABEL_DIR = Path(cfg["LABEL_DIR"]) if cfg["LABEL_DIR"] else None
START_AT_FIRST_UNREVIEWED = bool(cfg["START_AT_FIRST_UNREVIEWED"])
OUTLINE_WIDTH = int(cfg["OUTLINE_WIDTH"])

LABEL_SUFFIX = " - Labels"

# ==============================================================================

LABEL_DIR = Path(LABEL_DIR) if LABEL_DIR else IMAGE_DIR
LOG_PATH = LABEL_DIR / "review_log.csv"
BACKUP_DIR = LABEL_DIR / "_original_masks"
LOG_FIELDS = ["file", "verdict", "note", "mask_edited", "saved_at",
              "n_somas", "volumes_voxels", "reviewed_at"]


def find_pairs():
    pairs, missing = [], []
    for img in sorted(IMAGE_DIR.glob("*.tif")):
        if img.stem.lower().endswith(LABEL_SUFFIX.lower()):
            continue
        lab = LABEL_DIR / f"{img.stem}{LABEL_SUFFIX}.tif"
        (pairs if lab.exists() else missing).append((img, lab))
    return pairs, [m[0] for m in missing]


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


def label_summary(lab):
    ids, counts = np.unique(lab, return_counts=True)
    keep = ids != 0
    return ids[keep], counts[keep]


def contrast(img):
    lo, hi = np.percentile(img, [1.0, 99.8])
    if hi <= lo:
        hi = lo + 1
    return [float(lo), float(hi)]


def main():
    import napari
    from magicgui.widgets import Container, Label, LineEdit, PushButton

    pairs, missing = find_pairs()
    if not pairs:
        print(f"No image + '{LABEL_SUFFIX}.tif' pairs found in {IMAGE_DIR}")
        return
    print(f"{len(pairs)} image/mask pair(s) found.")
    if missing:
        print(f"{len(missing)} image(s) without a mask (not shown):")
        for m in missing:
            print("   ", m.name)

    log = read_log()
    state = dict(i=0, loaded=None, dirty_warned=False)
    if START_AT_FIRST_UNREVIEWED:
        todo = [k for k, (img, _) in enumerate(pairs) if not log.get(img.name, {}).get("verdict")]
        state["i"] = todo[0] if todo else 0

    viewer = napari.Viewer(title="Soma mask review")

    title = Label(value="")
    info = Label(value="")
    verdict_lbl = Label(value="")
    status = Label(value="")
    note = LineEdit(label="Note")
    b_prev, b_next = PushButton(text="◀  Previous  (PgUp)"), PushButton(text="Next  ▶  (PgDn)")
    b_good, b_fix = PushButton(text="✔  Good  (Shift+G)"), PushButton(text="✘  Needs fix  (Shift+X)")
    b_save = PushButton(text="💾  Save mask edits  (Shift+S)")
    b_contour = PushButton(text="Outline / filled  (Shift+C)")
    panel = Container(widgets=[title, info, verdict_lbl, b_good, b_fix, note,
                               b_prev, b_next, b_save, b_contour, status])
    viewer.window.add_dock_widget(panel, area="right", name="Review")

    def lab_layer():
        return viewer.layers["mask"] if "mask" in viewer.layers else None

    def is_dirty():
        L = lab_layer()
        return L is not None and state["loaded"] is not None and not np.array_equal(L.data, state["loaded"])

    def progress_text():
        done = sum(1 for img, _ in pairs if log.get(img.name, {}).get("verdict"))
        good = sum(1 for img, _ in pairs if log.get(img.name, {}).get("verdict") == "good")
        fix = sum(1 for img, _ in pairs if log.get(img.name, {}).get("verdict") == "needs fix")
        edited = sum(1 for img, _ in pairs if log.get(img.name, {}).get("mask_edited") == "yes")
        return f"reviewed {done}/{len(pairs)}  (good {good}, needs fix {fix}, edited {edited})"

    def show(i):
        img_path, lab_path = pairs[i]
        img = tifffile.imread(str(img_path))
        lab = tifffile.imread(str(lab_path)).astype(np.int32)
        img, lab = np.squeeze(img), np.squeeze(lab)
        viewer.layers.clear()
        viewer.add_image(img, name="image", colormap="gray", contrast_limits=contrast(img))
        L = viewer.add_labels(lab, name="mask", opacity=0.9)
        L.contour = OUTLINE_WIDTH
        state["loaded"] = lab.copy()
        state["dirty_warned"] = False

        ids, counts = label_summary(lab)
        if ids.size and lab.ndim == 3:
            zs = np.flatnonzero(lab.any(axis=(1, 2)))
            viewer.dims.set_current_step(0, int((zs[0] + zs[-1]) // 2))
        viewer.reset_view()

        title.value = f"<b>{i + 1} / {len(pairs)}</b>  {img_path.name}"
        size_txt = ", ".join(f"#{a}: {c:,} vox" for a, c in zip(ids, counts)) or "EMPTY MASK"
        info.value = f"{'pre' if 'preexp' in img_path.stem.lower() else 'post'}-expansion | " \
                     f"{img.shape} | {ids.size} soma(s): {size_txt}"
        prev = log.get(img_path.name)
        if prev:
            edited = " — mask edited & saved" if prev.get("mask_edited") == "yes" else ""
            verdict_lbl.value = f"Previous verdict: <b>{prev.get('verdict') or 'none'}</b>{edited}"
        else:
            verdict_lbl.value = "Not reviewed yet"
        note.value = prev.get("note", "") if prev else ""
        status.value = progress_text()
        viewer.title = f"Soma mask review — {img_path.name}"

    def go(step):
        if is_dirty() and not state["dirty_warned"]:
            state["dirty_warned"] = True
            status.value = "⚠ Unsaved mask edits! Press Save, or press Previous/Next again to discard."
            return
        state["i"] = (state["i"] + step) % len(pairs)
        show(state["i"])

    def set_verdict(v):
        img_path, _ = pairs[state["i"]]
        ids, counts = label_summary(state["loaded"])        # mask as saved on disk
        old = log.get(img_path.name, {})
        log[img_path.name] = dict(file=img_path.name, verdict=v, note=note.value,
                                  mask_edited=old.get("mask_edited") or "no",
                                  saved_at=old.get("saved_at", ""),
                                  n_somas=int(ids.size), volumes_voxels=";".join(map(str, counts)),
                                  reviewed_at=datetime.now().isoformat(timespec="seconds"))
        write_log(log)
        if is_dirty():
            status.value = f"Marked '{v}' — but mask edits are NOT saved yet (press Save)."
            verdict_lbl.value = f"Verdict: <b>{v}</b>"
            return
        go(+1)   # move straight to the next image

    def save():
        L = lab_layer()
        if L is None:
            return
        _, lab_path = pairs[state["i"]]
        BACKUP_DIR.mkdir(exist_ok=True)
        backup = BACKUP_DIR / lab_path.name
        if not backup.exists():
            shutil.copy2(lab_path, backup)
        data = np.asarray(L.data)
        dtype = np.uint16 if data.max() < 65536 else np.uint32
        tifffile.imwrite(str(lab_path), data.astype(dtype), compression="zlib")
        state["loaded"] = data.copy()
        state["dirty_warned"] = False
        img_path = pairs[state["i"]][0]
        ids, counts = label_summary(data)
        entry = log.get(img_path.name, dict(file=img_path.name, verdict="", note=note.value))
        entry.update(mask_edited="yes", saved_at=datetime.now().isoformat(timespec="seconds"),
                     n_somas=int(ids.size), volumes_voxels=";".join(map(str, counts)))
        log[img_path.name] = entry
        write_log(log)
        status.value = f"Saved {lab_path.name} (original kept in {BACKUP_DIR.name})"

    def toggle_contour():
        L = lab_layer()
        if L is not None:
            L.contour = 0 if L.contour else OUTLINE_WIDTH

    b_prev.changed.connect(lambda *_: go(-1))
    b_next.changed.connect(lambda *_: go(+1))
    b_good.changed.connect(lambda *_: set_verdict("good"))
    b_fix.changed.connect(lambda *_: set_verdict("needs fix"))
    b_save.changed.connect(lambda *_: save())
    b_contour.changed.connect(lambda *_: toggle_contour())

    for key, fn in (("PageUp", lambda v: go(-1)), ("PageDown", lambda v: go(+1)),
                    ("Shift-G", lambda v: set_verdict("good")),
                    ("Shift-X", lambda v: set_verdict("needs fix")),
                    ("Shift-S", lambda v: save()), ("Shift-C", lambda v: toggle_contour())):
        viewer.bind_key(key, fn, overwrite=True)

    show(state["i"])
    napari.run()

    print("\n" + progress_text())
    fixes = [r["file"] for r in log.values() if r.get("verdict") == "needs fix"]
    if fixes:
        print("Needs fix:")
        for f in fixes:
            print("   ", f)
    print(f"Review log: {LOG_PATH}")


if __name__ == "__main__":
    main()
