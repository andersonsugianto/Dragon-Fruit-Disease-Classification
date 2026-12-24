"""Step 1 - ROI cropping, data checks and a stratified train / val / test split.

1. Asks for the folder of original images (one sub-folder per class).
2. Square-crops every image over the lesion area (roi_crop.py). Crops already
   made by an earlier run are reused; pass --recrop to redo them.
3. Checks the crops and makes a 70/15/15 stratified split.

Usage:
    python prepare_data.py                                  # asks for the folders
    python prepare_data.py --data-dir "/path/to/Original Images"
    python prepare_data.py --data-dir "..." --crop-dir "..." --preview 24
    python prepare_data.py --no-crop                        # use the images as they are

Writes <base folder>/outputs/splits.csv (path, label, split), where the base folder
is the one holding the original images folder. The later steps find it automatically.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import config


def scan_dataset(data_dir: Path) -> pd.DataFrame:
    """Collect every image under each class folder (searches sub-folders too)."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir.resolve()}")
    rows = [{"path": str(p.resolve()), "label": label}
            for label, p in config.iter_class_images(data_dir)]
    if not rows:
        raise RuntimeError(f"No images in class sub-folders of {data_dir.resolve()}")
    return pd.DataFrame(rows)


def drop_unreadable(df: pd.DataFrame) -> pd.DataFrame:
    """Remove images PIL cannot open."""
    bad = []
    for path in df["path"]:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as e:  # noqa: BLE001
            bad.append(path)
            print(f"  [unreadable] {path} ({e})")
    if bad:
        print(f"Dropped {len(bad)} unreadable image(s).")
    return df[~df["path"].isin(bad)].reset_index(drop=True)


def report_counts(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().sort_index()
    print("\nImages per class:")
    for label, n in counts.items():
        expected = config.EXPECTED_COUNTS.get(label.replace("_", " "))
        note = "" if expected is None else (
            "  (matches proposal)" if expected == n else f"  (proposal says {expected})")
        print(f"  {label:<20} {n:>4}{note}")
    print(f"  {'TOTAL':<20} {len(df):>4}")
    if len(counts) != 6:
        print(f"\nWARNING: found {len(counts)} classes, expected 6. "
              f"Check the folder you gave holds the class folders.")


def split(df: pd.DataFrame) -> pd.DataFrame:
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["label"], random_state=config.SEED)
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_fraction, stratify=train_val["label"],
        random_state=config.SEED)
    out = pd.concat([train.assign(split="train"), val.assign(split="val"),
                     test.assign(split="test")])
    return out.sort_values(["split", "label", "path"]).reset_index(drop=True)


def roi_crop_step(src: Path, crop_dir: Path | None, recrop: bool, preview: int) -> Path:
    """Crop src into crop_dir (asking where if not given) and return the folder to use."""
    import roi_crop  # needs OpenCV; only imported when cropping

    if crop_dir is None:
        crop_dir = config.ask_folder("Folder to save the ROI crops in (Enter = default)",
                                     default=config.default_crop_dir(src), must_exist=False)
    if roi_crop.crop_log_path(crop_dir).exists() and not recrop:
        print(f"ROI crops already in {crop_dir}, reusing them (use --recrop to redo)")
    else:
        roi_crop.crop_folder(src, crop_dir, preview)
    return crop_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, help="original images, one sub-folder per class")
    parser.add_argument("--crop-dir", type=Path, help="where the ROI crops are saved")
    parser.add_argument("--no-crop", action="store_true", help="skip ROI cropping")
    parser.add_argument("--recrop", action="store_true", help="redo crops that already exist")
    parser.add_argument("--preview", type=int, default=0, help="save a crop preview of N images")
    args = parser.parse_args()

    data_dir = args.data_dir or config.ask_folder(
        "Folder with the original images (one sub-folder per class)")
    config.set_output_dir(data_dir.resolve().parent / "outputs", remember=True)
    if not args.no_crop:
        data_dir = roi_crop_step(data_dir, args.crop_dir, args.recrop, args.preview)

    print(f"\nScanning {data_dir.resolve()}")
    df = scan_dataset(data_dir)
    df = drop_unreadable(df)
    report_counts(df)

    df = split(df)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SPLITS_CSV, index=False)

    print("\nSplit sizes (rows = class):")
    print(pd.crosstab(df["label"], df["split"], margins=True)[["train", "val", "test", "All"]])
    print(f"\nSaved {config.SPLITS_CSV}")


if __name__ == "__main__":
    main()
