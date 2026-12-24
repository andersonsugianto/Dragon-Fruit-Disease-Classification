"""ROI cropping - crop every image to a SQUARE (1:1) placed over the most lesion area.

The square is as large as possible: its side equals the image's short side, so
nothing is shrunk and only the extra part of the long side is removed. The
square is slid along the long side to where it covers the most lesion pixels.

Lesion pixels are found by colour with OpenCV (no annotations, no labels, no model):
    discoloured (not healthy green; brown, grey, yellow, white)
    + in focus (textured; the blurred background fails this)
    + next to green tissue
    - sky / blue backgrounds, and long thin lines such as the stem's edge rim
If an image has no lesion pixels (most Healthy stems), the square is placed over
the most stem instead. The class label is never used.

prepare_data.py runs this automatically. It can also be run on its own:
    python roi_crop.py                        # asks for the folders
    python roi_crop.py --src "Original Images" --out "Original Images - ROI crops" --preview 24

Output: <out>/<class>/<same file name>, plus <out>_log.csv (one row per image).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import config

# ============================ SETTINGS ============================
DETECT_MAX_SIDE = 1024           # detection runs on a copy at most this big; the crop uses full size
JPEG_QUALITY = 95

# OpenCV HSV ranges: H 0-179, S 0-255, V 0-255
STEM_HSV = ((25, 40, 40), (95, 255, 255))      # stem = green
TISSUE_HSV = ((32, 25, 15), (95, 255, 255))    # healthy tissue (incl. shaded green)
BLUE_HSV_EXCLUDE = (90, 135, 25)               # hue 90-135, saturation >= 25: sky, never lesion
BLACK_V_MAX = 25                               # darker than this = shadow, never lesion

FOCUS_MIN = 0.30                 # lesion must be at least this sharp (vs the image's 95th pct)
FOCUS_WINDOW_FRAC = 0.04         # sharpness averaged over 4% of the short side
NEAR_TISSUE_FRAC = 0.05          # lesion must be within 5% of the short side of green tissue
LESION_MIN_AREA_FRAC = 0.002     # lesion patches smaller than 0.2% of the image are ignored
THIN_LINE_FRAC = 0.03            # shapes thinner than 3% of the short side ...
LONG_LINE_FRAC = 0.10            # ... and longer than 10% of it are edge lines, not lesions
STEM_WEIGHT = 0.10               # 10 stem pixels count as much as 1 lesion pixel
# ================================================================


def _kernel(size):
    size = max(3, int(round(size)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _in_range(hsv, bounds):
    lo, hi = bounds
    return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))


def focus_map(rgb):
    """Local sharpness, scaled so the image's 95th percentile = 1."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F))
    k = max(3, int(min(g.shape) * FOCUS_WINDOW_FRAC) | 1)
    energy = cv2.blur(lap, (k, k))
    return energy / (np.percentile(energy, 95) + 1e-6)


def stem_mask(hsv, short):
    """Largest green region with holes filled (0/1), or None if nothing big enough."""
    green = _in_range(hsv, STEM_HSV)
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, _kernel(5))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, _kernel(short * 0.03))
    contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 0.02 * green.size:
        return None
    out = np.zeros_like(green)
    cv2.drawContours(out, [biggest], -1, 1, thickness=cv2.FILLED)
    return out


def lesion_mask(rgb, hsv, short):
    """0/1 mask of lesion pixels (see the module docstring)."""
    tissue = _in_range(hsv, TISSUE_HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lo, hi, min_s = BLUE_HSV_EXCLUDE
    blue = (h >= lo) & (h <= hi) & (s >= min_s)
    near_tissue = cv2.dilate(tissue, _kernel(short * NEAR_TISSUE_FRAC)) > 0
    raw = ((tissue == 0) & ~blue & (v > BLACK_V_MAX) & near_tissue
           & (focus_map(rgb) >= FOCUS_MIN)).astype(np.uint8) * 255
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, _kernel(short * 0.01))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, _kernel(short * 0.01))

    # Fill each patch (rings -> solid), drop specks and long thin edge lines.
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(raw.shape, np.uint8)
    for c in contours:
        area = cv2.contourArea(c)
        if area < LESION_MIN_AREA_FRAC * raw.size:
            continue
        thickness = 2 * area / max(cv2.arcLength(c, True), 1.0)
        _, _, w, h_ = cv2.boundingRect(c)
        if thickness < THIN_LINE_FRAC * short and max(w, h_) > LONG_LINE_FRAC * short:
            continue
        cv2.drawContours(out, [c], -1, 1, thickness=cv2.FILLED)
    return out


def square_box(rgb):
    """Square crop box (x0, y0, x1, y1) in full-size pixels, plus how it was chosen."""
    H, W = rgb.shape[:2]
    side = min(H, W)
    if H == W:
        return (0, 0, W, H), "already_square", 0.0

    scale = min(1.0, DETECT_MAX_SIDE / max(H, W))
    small = cv2.resize(rgb, (round(W * scale), round(H * scale)),
                       interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    short = min(small.shape[:2])
    lesion = lesion_mask(small, hsv, short)
    stem = stem_mask(hsv, short)

    # Collapse to a 1-D profile along the long side, then slide a window of `short` along it.
    axis = 0 if W > H else 1                      # sum over rows -> profile along x (wide image)
    les_prof = lesion.sum(axis=axis).astype(np.float64)
    stem_prof = stem.sum(axis=axis).astype(np.float64) if stem is not None else np.zeros_like(les_prof)
    k = short
    les_win = np.convolve(les_prof, np.ones(k), mode="valid")
    score = les_win + STEM_WEIGHT * np.convolve(stem_prof, np.ones(k), mode="valid")

    if score.max() <= 0:                          # nothing found: centre crop
        start_small, method = (len(les_prof) - k) / 2, "centre"
    else:
        # Among near-best positions, take the one centred closest to the lesion (or stem) mass.
        target = les_prof if les_prof.sum() > 0 else stem_prof
        centre = (np.arange(len(target)) * target).sum() / target.sum() - k / 2
        good = np.flatnonzero(score >= score.max() * 0.995)
        start_small = good[np.argmin(np.abs(good - centre))]
        method = "lesion" if les_win[start_small] > 0 else "stem"

    long_full = max(H, W)
    start = int(round(min(max(start_small / scale, 0), long_full - side)))
    box = (start, 0, start + side, H) if W > H else (0, start, W, start + side)
    lesion_pct = round(100 * float(lesion.sum()) / lesion.size, 2)
    return box, method, lesion_pct


def load_upright(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def save_preview(rows, out_png, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    rows = rows.groupby("label", group_keys=False).head(max(1, n // rows["label"].nunique()))
    cols = 4
    nr = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(3.4 * cols, 3 * nr), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, rows.itertuples()):
        ax.imshow(load_upright(r.src))
        ax.add_patch(patches.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0,
                                       fill=False, edgecolor="yellow", linewidth=2.5))
        ax.set_title(f"{r.label} | {r.method}\n{Path(r.src).name}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    print(f"Preview -> {out_png}")


def crop_log_path(out_dir: Path) -> Path:
    return out_dir.parent / f"{out_dir.name}_log.csv"


def crop_folder(src: Path, out: Path, preview: int = 0) -> pd.DataFrame:
    """Square-crop every image in src/<class>/ into out/<class>/ and write the log CSV."""
    if out.resolve() == src.resolve():
        raise ValueError("The crop folder must be different from the original images folder.")

    rows = []
    items = list(config.iter_class_images(src))
    print(f"ROI cropping {len(items)} images from {src}")
    for i, (label, path) in enumerate(items, 1):
        img = load_upright(path)
        box, method, lesion_pct = square_box(np.asarray(img))
        dst = out / label / path.relative_to(src / label)
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop = img.crop(box)
        if dst.suffix.lower() in {".jpg", ".jpeg"}:
            crop.save(dst, quality=JPEG_QUALITY)
        else:
            crop.save(dst)
        rows.append({"label": label, "src": str(path), "dst": str(dst), "method": method,
                     "lesion_area_pct": lesion_pct, "x0": box[0], "y0": box[1],
                     "x1": box[2], "y1": box[3], "crop_w": crop.size[0], "crop_h": crop.size[1]})
        if i % 100 == 0:
            print(f"  {i}/{len(items)}")

    df = pd.DataFrame(rows)
    log = crop_log_path(out)
    df.to_csv(log, index=False)
    print("\nSquare placed by (per class):")
    print(pd.crosstab(df["label"], df["method"]).to_string())
    print(f"\nWrote {len(df)} square crops to {out}\nLog -> {log}")
    if preview:
        save_preview(df, out.parent / f"{out.name}_preview.png", preview)
    return df


def main():
    ap = argparse.ArgumentParser(description="Square ROI crop over the most lesion area")
    ap.add_argument("--src", type=Path, help="original images, one sub-folder per class")
    ap.add_argument("--out", type=Path, help="where to save the crops")
    ap.add_argument("--preview", type=int, default=0, help="also save a preview of N images")
    args = ap.parse_args()

    src = args.src or config.ask_folder("Folder with the original images (one sub-folder per class)")
    out = args.out or config.ask_folder("Folder to save the ROI crops in",
                                        default=config.default_crop_dir(src), must_exist=False)
    crop_folder(src, out, args.preview)


if __name__ == "__main__":
    main()
