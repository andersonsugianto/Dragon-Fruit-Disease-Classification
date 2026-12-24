"""Steps 3-5 - Tune classifiers with grid search on cached features, evaluate, compare.

Every feature set (4 single backbones + fused sets) x 4 classifiers = 20 pipelines.

For each pipeline:
    1. Default settings: CV macro-F1 on the training set (for reference).
    2. GridSearchCV over config.PARAM_GRIDS, stratified k-fold CV on TRAIN only.
       Identical image files are kept in the same fold (CV_GROUP_DUPLICATES).
    3. Best settings are refit on the whole training set, then scored on VAL and TEST.

The best pipeline is chosen on VALIDATION macro-F1; TEST is reported but never used
for any choice.

Usage:
    python train_evaluate.py
    python train_evaluate.py --feature-sets resnet50 fused_all --classifiers svm knn
    python train_evaluate.py --force          # redo pipelines that already finished

Outputs (outputs/results/ and outputs/figures/):
    summary.csv              one row per pipeline: default vs tuned, val + test metrics, timings
    per_class_test.csv       precision / recall / F1 per class (tuned models)
    best_params.json         best settings per pipeline
    cv_results/              every grid combination with its CV score
    finished/                one file per finished pipeline (lets an interrupted run resume)
    confusion_matrices/      test confusion matrix PNG per pipeline (tuned models)
"""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import config

warnings.filterwarnings("ignore", category=UserWarning)


# ---- Feature loading -------------------------------------------------------
def load_backbone(name: str) -> dict:
    path = config.FEATURES_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run extract_features.py first.")
    d = np.load(path)
    return {k: d[k] for k in ("features", "paths", "labels", "splits")}


def load_feature_set(name: str) -> dict:
    if name in config.BACKBONES:
        return load_backbone(name)
    members = [load_backbone(m) for m in config.FUSED_FEATURE_SETS[name]]
    ref = members[0]
    for m in members[1:]:
        if not np.array_equal(m["paths"], ref["paths"]):
            raise RuntimeError("Cached features are out of order - re-run extraction.")
    return {**ref, "features": np.concatenate([m["features"] for m in members], axis=1)}


def available_feature_sets() -> list:
    sets = [b for b in config.BACKBONES if (config.FEATURES_DIR / f"{b}.npz").exists()]
    for fused, members in config.FUSED_FEATURE_SETS.items():
        if all(m in sets for m in members):
            sets.append(fused)
    return sets


def duplicate_groups(paths) -> np.ndarray:
    """Group id per image: identical files (same MD5) share an id, so CV never splits them."""
    if not config.CV_GROUP_DUPLICATES:
        return np.arange(len(paths))
    hashes = []
    for p in paths:
        try:
            hashes.append(hashlib.md5(Path(p).read_bytes()).hexdigest())
        except OSError:
            hashes.append(str(p))            # file moved: treat as unique
    return pd.factorize(pd.Series(hashes))[0]


# ---- Classifiers -------------------------------------------------------------
def make_classifier(name: str, threads: int = 1):
    """StandardScaler + classifier at default settings. `threads` = cores used inside the model."""
    if name == "svm":
        clf = SVC()
    elif name == "random_forest":
        clf = RandomForestClassifier(random_state=config.SEED, n_jobs=threads)
    elif name == "knn":
        clf = KNeighborsClassifier()
    elif name == "xgboost":
        from xgboost import XGBClassifier
        clf = XGBClassifier(random_state=config.SEED, n_jobs=threads, tree_method="hist")
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def n_combinations(grid) -> int:
    grids = grid if isinstance(grid, list) else [grid]
    return sum(int(np.prod([len(v) for v in g.values()])) for g in grids)


# ---- Metrics ---------------------------------------------------------------
def overall_metrics(y_true, y_pred, prefix: str) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",
                                                 zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted",
                                                  zero_division=0)
    return {
        f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}_precision_macro": p,
        f"{prefix}_recall_macro": r,
        f"{prefix}_f1_macro": f,
        f"{prefix}_f1_weighted": fw,
    }


def macro_f1(y_true, y_pred) -> float:
    return precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]


def save_confusion_matrix(y_true, y_pred, class_names, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- Main loop -------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-sets", nargs="+", default=None)
    ap.add_argument("--classifiers", nargs="+", default=config.CLASSIFIERS)
    ap.add_argument("--force", action="store_true", help="redo pipelines that already finished")
    args = ap.parse_args()
    config.require_output_dir()

    feature_sets = args.feature_sets or available_feature_sets()
    if not feature_sets:
        raise FileNotFoundError("No cached features found - run extract_features.py first.")

    cm_dir = config.FIGURES_DIR / "confusion_matrices"
    cv_dir = config.RESULTS_DIR / "cv_results"
    done_dir = config.RESULTS_DIR / "finished"
    for d in (cm_dir, cv_dir, done_dir):
        d.mkdir(parents=True, exist_ok=True)

    timing_path = config.FEATURES_DIR / "extraction_times.json"
    extraction = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)

    summary_rows, per_class_rows, best_params = [], [], {}
    encoder, groups_cache = None, None

    for fs_name in feature_sets:
        data = load_feature_set(fs_name)
        if encoder is None:
            encoder = LabelEncoder().fit(data["labels"])
            class_names = list(encoder.classes_)
        y = encoder.transform(data["labels"])
        X = data["features"]
        masks = {s: data["splits"] == s for s in ("train", "val", "test")}
        X_tr, y_tr = X[masks["train"]], y[masks["train"]]
        if groups_cache is None:                       # same images for every feature set
            groups_cache = duplicate_groups(data["paths"])
            n_dup = int(masks["train"].sum() - len(np.unique(groups_cache[masks["train"]])))
            print(f"Training images: {masks['train'].sum()} "
                  f"({n_dup} identical copies kept in the same CV fold)")
        g_tr = groups_cache[masks["train"]]

        members = config.FUSED_FEATURE_SETS.get(fs_name, [fs_name])
        extract_ms = sum(extraction.get(m, {}).get("ms_per_image", np.nan) for m in members)

        for clf_name in args.classifiers:
            pipeline_name = f"{fs_name} + {clf_name}"
            done_file = done_dir / f"{fs_name}__{clf_name}.json"
            if done_file.exists() and not args.force:
                saved = json.loads(done_file.read_text())
                summary_rows.append(saved["row"])
                per_class_rows += saved["per_class"]
                best_params[pipeline_name] = saved["params"]
                print(f"\n{pipeline_name}: already done (use --force to redo)")
                continue

            grid = config.PARAM_GRIDS[clf_name]
            print(f"\n{pipeline_name}: {n_combinations(grid)} combinations x {config.CV_FOLDS} "
                  f"folds = {n_combinations(grid) * config.CV_FOLDS} fits "
                  f"({X.shape[1]} features)", flush=True)

            # XGBoost: one fit at a time with all cores inside XGBoost (parallel worker
            # processes + XGBoost threads can hang on macOS). Others: many 1-core fits in parallel.
            is_xgb = clf_name == "xgboost"
            outer_jobs = 1 if is_xgb else config.GRID_N_JOBS
            threads = -1 if is_xgb else 1

            # 1. Default settings, for reference
            cv_default = cross_val_score(make_classifier(clf_name, threads), X_tr, y_tr,
                                         groups=g_tr, cv=cv, scoring=config.CV_SCORING,
                                         n_jobs=outer_jobs).mean()
            default_model = make_classifier(clf_name, threads).fit(X_tr, y_tr)

            # 2. Grid search on TRAIN
            t0 = time.perf_counter()
            search = GridSearchCV(make_classifier(clf_name, threads), grid,
                                  scoring=config.CV_SCORING, cv=cv, n_jobs=outer_jobs,
                                  refit=True, verbose=config.GRID_VERBOSE)
            search.fit(X_tr, y_tr, groups=g_tr)
            search_s = time.perf_counter() - t0
            model = search.best_estimator_
            params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            best_params[pipeline_name] = params

            row = {"feature_set": fs_name, "classifier": clf_name, "feature_dim": X.shape[1],
                   "cv_f1_default": cv_default, "cv_f1_tuned": search.best_score_,
                   "cv_f1_tuned_std": search.cv_results_["std_test_score"][search.best_index_]}

            # 3. Evaluate the tuned model on VAL and TEST
            rows_pc = []
            for split in ("val", "test"):
                X_s, y_s = X[masks[split]], y[masks[split]]
                row[f"{split}_f1_default"] = macro_f1(y_s, default_model.predict(X_s))
                t1 = time.perf_counter()
                y_pred = model.predict(X_s)
                pred_ms = 1000 * (time.perf_counter() - t1) / len(y_s)
                row.update(overall_metrics(y_s, y_pred, split))

                if split == "test":
                    row["predict_ms_per_image"] = pred_ms
                    report = classification_report(
                        y_s, y_pred, labels=range(len(class_names)),
                        target_names=class_names, output_dict=True, zero_division=0)
                    rows_pc = [{"feature_set": fs_name, "classifier": clf_name, "class": cls,
                                "precision": report[cls]["precision"],
                                "recall": report[cls]["recall"],
                                "f1": report[cls]["f1-score"],
                                "support": int(report[cls]["support"])} for cls in class_names]
                    save_confusion_matrix(
                        y_s, y_pred, class_names, f"{pipeline_name} (tuned, test)",
                        cm_dir / f"{fs_name}__{clf_name}.png")

            row["best_params"] = json.dumps(params)
            row["search_seconds"] = search_s
            row["extract_ms_per_image"] = extract_ms
            summary_rows.append(row)
            per_class_rows += rows_pc

            pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
                cv_dir / f"{fs_name}__{clf_name}.csv", index=False)
            done_file.write_text(json.dumps({"row": row, "per_class": rows_pc, "params": params},
                                            default=float))
            print(f"  CV F1 {cv_default:.3f} -> {search.best_score_:.3f} | "
                  f"val F1 {row['val_f1_macro']:.3f} | test F1 {row['test_f1_macro']:.3f} | "
                  f"{search_s:.0f}s | {params}")

    sort_col = f"val_{config.SELECTION_METRIC}"
    summary = pd.DataFrame(summary_rows).sort_values(sort_col, ascending=False)
    summary.to_csv(config.RESULTS_DIR / "summary.csv", index=False, float_format="%.4f")
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(config.RESULTS_DIR / "per_class_test.csv", index=False,
                     float_format="%.4f")
    (config.RESULTS_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2))

    # ---- Report -------------------------------------------------------------
    cols = ["feature_set", "classifier", "cv_f1_default", "cv_f1_tuned", "val_f1_default",
            "val_f1_macro", "test_f1_default", "test_accuracy", "test_f1_macro"]
    print("\n=== All pipelines (sorted by tuned validation macro-F1) ===")
    print(summary[cols].to_string(index=False, float_format="%.3f"))

    best = summary.iloc[0]
    print(f"\n=== Best pipeline (by val {config.SELECTION_METRIC}): "
          f"{best.feature_set} + {best.classifier} ===")
    print(f"Settings: {best.best_params}")
    print(f"CV F1 {best.cv_f1_tuned:.3f} ± {best.cv_f1_tuned_std:.3f} | val F1 {best.val_f1_macro:.3f}")
    print(f"Test accuracy {best.test_accuracy:.3f} | macro P {best.test_precision_macro:.3f}"
          f" | macro R {best.test_recall_macro:.3f} | macro F1 {best.test_f1_macro:.3f}")
    best_pc = per_class[(per_class.feature_set == best.feature_set)
                        & (per_class.classifier == best.classifier)]
    print(best_pc[["class", "precision", "recall", "f1", "support"]]
          .to_string(index=False, float_format="%.3f"))

    print("\nTest macro-F1, tuned - rows: feature set, cols: classifier")
    print(summary.pivot(index="feature_set", columns="classifier", values="test_f1_macro")
          .to_string(float_format="%.3f"))
    print(f"\nSaved results to {config.RESULTS_DIR} and confusion matrices to {cm_dir}")


if __name__ == "__main__":
    main()
