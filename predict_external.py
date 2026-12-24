"""Step 6 - Run the best trained pipelines on a NEW, external test folder.

1. Asks for the test folder (one sub-folder per class) and ROI-crops it with roi_crop.py.
2. Extracts features with the backbones the chosen pipelines need (extract_features.py).
3. Refits each chosen pipeline on the TRAINING split with its grid-search settings
   (outputs/results/best_params.json) - the same model train_evaluate.py evaluated.
4. Predicts every test image and scores it against its folder name.

Folder names are matched to the trained classes ignoring case and "_" vs " ";
config.EXTERNAL_LABEL_ALIASES covers other spellings. Folders that match no trained
class are skipped with a warning.

Test images that are copies of a training photo (resized or re-saved) are flagged
"seen_in_training" and scored separately, so they cannot inflate the result.

Usage:
    python predict_external.py                          # asks for the folder, top 3 pipelines
    python predict_external.py --test-dir "Testing/Leaf" --top 1
    python predict_external.py --test-dir "..." --pipelines "fused_all + svm" "efficientnet_b0 + svm"

Outputs: outputs/external/<test folder name>/
    predictions.csv          one row per image: true label, prediction per pipeline, seen flag
    summary.csv              accuracy / macro-F1 per pipeline, for all / new-only / seen-only images
    per_class.csv            per-class precision / recall / F1 per pipeline (all images)
    confusion_matrices/      one PNG per pipeline (all images and new-only)
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

import config
import roi_crop
from extract_features import extract, get_device
from prepare_data import scan_dataset
from train_evaluate import load_feature_set, make_classifier, save_confusion_matrix


# ---- Labels ------------------------------------------------------------------
def _norm(name: str) -> str:
    return name.lower().replace("_", " ").strip()


def map_label(folder: str, classes: list) -> str | None:
    folder = config.EXTERNAL_LABEL_ALIASES.get(folder, folder)
    by_norm = {_norm(c): c for c in classes}
    return by_norm.get(_norm(folder))


# ---- Copies of training photos -----------------------------------------------
def _thumb(path) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L").resize((32, 32))
    a = np.asarray(img, np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def training_originals(splits: pd.DataFrame) -> pd.DataFrame:
    """Original (uncropped) photo, label and split of every training-set image."""
    crop_dir = Path(splits["path"].iloc[0]).parents[1]
    log_path = roi_crop.crop_log_path(crop_dir)
    if not log_path.exists():                     # trained without ROI cropping
        return splits.assign(original=splits["path"])
    log = pd.read_csv(log_path)
    base = log_path.parent
    log["key"] = log["dst"].map(lambda s: "/".join(Path(s).parts[-2:]))
    log["original"] = log["src"].map(lambda s: str(s if Path(s).is_absolute() else base / s))
    keyed = splits.assign(key=splits["path"].map(lambda s: "/".join(Path(s).parts[-2:])))
    return keyed.merge(log[["key", "original"]], on="key", how="left")


def flag_seen(test_originals: list, train: pd.DataFrame) -> pd.DataFrame:
    """For each test image: the most similar training photo and whether it is a copy."""
    print(f"Comparing {len(test_originals)} test images with {len(train)} training photos")
    T = np.stack([_thumb(p) for p in train["original"]])
    rows = []
    for p in test_originals:
        corr = T @ _thumb(p) / T.shape[1]
        i = int(corr.argmax())
        rows.append({"seen_in_training": bool(corr[i] > config.SEEN_IN_TRAINING_CORR),
                     "nearest_train_photo": Path(train["original"].iloc[i]).name,
                     "nearest_train_label": train["label"].iloc[i],
                     "nearest_train_split": train["split"].iloc[i],
                     "nearest_corr": round(float(corr[i]), 3)})
    return pd.DataFrame(rows)


# ---- Pipelines -----------------------------------------------------------------
def choose_pipelines(args) -> list:
    if args.pipelines:
        return args.pipelines
    summary = pd.read_csv(config.RESULTS_DIR / "summary.csv")
    top = summary.sort_values(f"val_{config.SELECTION_METRIC}", ascending=False).head(args.top)
    return [f"{r.feature_set} + {r.classifier}" for r in top.itertuples()]


def refit(pipeline: str, best_params: dict, encoder: LabelEncoder):
    """Refit the tuned pipeline on the training split (same as GridSearchCV's refit)."""
    fs_name, clf_name = pipeline.split(" + ")
    data = load_feature_set(fs_name)
    train = data["splits"] == "train"
    threads = -1 if clf_name == "xgboost" else 1
    params = {f"clf__{k}": v for k, v in best_params[pipeline].items()}
    model = make_classifier(clf_name, threads).set_params(**params)
    return model.fit(data["features"][train], encoder.transform(data["labels"][train]))


def external_features(fs_name: str, df: pd.DataFrame, cache: dict, device) -> np.ndarray:
    members = config.FUSED_FEATURE_SETS.get(fs_name, [fs_name])
    for m in members:
        if m not in cache:
            cache[m], _ = extract(m, df, device)
    return np.concatenate([cache[m] for m in members], axis=1)


def score(y_true, y_pred, subset: str, pipeline: str) -> dict:
    """Macro averages over the classes present in this test set only (a test set with
    no Gray_Blight images should not get a free 0 for Gray_Blight)."""
    row = {"pipeline": pipeline, "images": subset, "n": len(y_true)}
    if len(y_true):
        labels = np.unique(y_true)
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                     average="macro", zero_division=0)
        fw = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                             average="weighted", zero_division=0)[2]
        row.update({"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p,
                    "recall_macro": r, "f1_macro": f, "f1_weighted": fw})
    return row


# ---- Main ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", type=Path, help="test images, one sub-folder per class")
    ap.add_argument("--crop-dir", type=Path, help="where the test ROI crops are saved")
    ap.add_argument("--recrop", action="store_true", help="redo crops that already exist")
    ap.add_argument("--top", type=int, default=3, help="use the N best pipelines by validation")
    ap.add_argument("--pipelines", nargs="+", help='e.g. "fused_all + svm"')
    args = ap.parse_args()
    config.require_output_dir()

    best_params_path = config.RESULTS_DIR / "best_params.json"
    if not best_params_path.exists():
        raise FileNotFoundError("Run train_evaluate.py first.")
    best_params = json.loads(best_params_path.read_text())
    splits = pd.read_csv(config.SPLITS_CSV)
    encoder = LabelEncoder().fit(splits["label"])
    classes = list(encoder.classes_)

    test_dir = args.test_dir or config.ask_folder(
        "Folder with the test images (one sub-folder per class)")
    test_dir = test_dir.resolve()
    crop_dir = (args.crop_dir or config.default_crop_dir(test_dir)).resolve()
    if roi_crop.crop_log_path(crop_dir).exists() and not args.recrop:
        print(f"ROI crops already in {crop_dir}, reusing them (use --recrop to redo)")
    else:
        roi_crop.crop_folder(test_dir, crop_dir)

    # ---- Test images, labels mapped to the trained classes
    df = scan_dataset(crop_dir)
    folder_map = {f: map_label(f, classes) for f in df["label"].unique()}
    for f, c in sorted(folder_map.items()):
        print(f"  {f:<16} -> {c if c else 'NOT A TRAINED CLASS, skipped'}")
    df["folder"] = df["label"]
    df["label"] = df["folder"].map(folder_map)
    df = df[df["label"].notna()].reset_index(drop=True)
    crop_log = pd.read_csv(roi_crop.crop_log_path(crop_dir))
    src_of = {str(Path(d).resolve()): s for d, s in zip(crop_log["dst"], crop_log["src"])}
    df["original"] = df["path"].map(src_of)

    seen = flag_seen(df["original"], training_originals(splits))
    df = pd.concat([df, seen], axis=1)
    print(f"{int(df['seen_in_training'].sum())} of {len(df)} test images are copies of "
          f"training photos (scored separately)")

    # ---- Predict with each pipeline
    pipelines = choose_pipelines(args)
    out_dir = config.OUTPUT_DIR / "external" / test_dir.name
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    cache, summary_rows, per_class_rows = {}, [], []
    y_true = encoder.transform(df["label"])
    new = ~df["seen_in_training"].to_numpy()

    for pipeline in pipelines:
        fs_name, clf_name = pipeline.split(" + ")
        X = external_features(fs_name, df, cache, device)
        y_pred = refit(pipeline, best_params, encoder).predict(X)
        df[f"pred: {pipeline}"] = encoder.inverse_transform(y_pred)

        for subset, mask in (("all", np.ones(len(df), bool)), ("new only", new),
                             ("seen in training", ~new)):
            summary_rows.append(score(y_true[mask], y_pred[mask], subset, pipeline))
        report = classification_report(y_true, y_pred, labels=range(len(classes)),
                                       target_names=classes, output_dict=True,
                                       zero_division=0)
        per_class_rows += [{"pipeline": pipeline, "class": c,
                            "precision": report[c]["precision"], "recall": report[c]["recall"],
                            "f1": report[c]["f1-score"], "support": int(report[c]["support"])}
                           for c in classes if report[c]["support"] > 0]
        name = f"{fs_name}__{clf_name}"
        save_confusion_matrix(y_true, y_pred, classes, f"{pipeline} - {test_dir.name}, all",
                              cm_dir / f"{name}__all.png")
        if new.any():
            save_confusion_matrix(y_true[new], y_pred[new], classes,
                                  f"{pipeline} - {test_dir.name}, new only",
                                  cm_dir / f"{name}__new_only.png")

    df.to_csv(out_dir / "predictions.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(out_dir / "per_class.csv", index=False, float_format="%.4f")

    # ---- Report
    print(f"\nTest images per class (new / seen in training):")
    print(pd.crosstab([df["folder"], df["label"]], df["seen_in_training"]
                      .map({False: "new", True: "seen"})).to_string())
    print(f"\n=== Results on {test_dir.name} ===")
    print(summary[["pipeline", "images", "n", "accuracy", "f1_macro", "f1_weighted"]]
          .to_string(index=False, float_format="%.3f"))
    for pipeline in pipelines:
        print(f"\nPer class, all images - {pipeline}")
        print(per_class[per_class.pipeline == pipeline][["class", "precision", "recall", "f1",
                                                         "support"]]
              .to_string(index=False, float_format="%.3f"))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
