"""Steps 3-5 WITHOUT grid search - default classifier settings, evaluate, compare.

Same 20 pipelines, data and metrics as train_evaluate.py, but every classifier keeps
its library default settings (no tuning). Use it as the untuned baseline.

For each pipeline:
    1. Default settings: CV macro-F1 on the training set (same folds as train_evaluate.py).
    2. Fit on the whole training set, then score on VAL and TEST.

The best pipeline is chosen on VALIDATION macro-F1; TEST is reported but never used
for any choice.

Usage:
    python train_evaluate_default.py
    python train_evaluate_default.py --feature-sets resnet50 fused_all --classifiers svm knn

Outputs (kept apart from the grid-search results):
    outputs/results_default/summary.csv          one row per pipeline: val + test metrics, timings
    outputs/results_default/per_class_test.csv   precision / recall / F1 per class
    outputs/figures/confusion_matrices_default/  test confusion matrix PNG per pipeline
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

import config
from train_evaluate import (available_feature_sets, duplicate_groups, load_feature_set,
                            make_classifier, overall_metrics, save_confusion_matrix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-sets", nargs="+", default=None)
    ap.add_argument("--classifiers", nargs="+", default=config.CLASSIFIERS)
    args = ap.parse_args()
    config.require_output_dir()

    feature_sets = args.feature_sets or available_feature_sets()
    if not feature_sets:
        raise FileNotFoundError("No cached features found - run extract_features.py first.")

    results_dir = config.OUTPUT_DIR / "results_default"
    cm_dir = config.FIGURES_DIR / "confusion_matrices_default"
    for d in (results_dir, cm_dir):
        d.mkdir(parents=True, exist_ok=True)

    timing_path = config.FEATURES_DIR / "extraction_times.json"
    extraction = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)

    summary_rows, per_class_rows = [], []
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
        g_tr = groups_cache[masks["train"]]

        members = config.FUSED_FEATURE_SETS.get(fs_name, [fs_name])
        extract_ms = sum(extraction.get(m, {}).get("ms_per_image", np.nan) for m in members)

        for clf_name in args.classifiers:
            pipeline_name = f"{fs_name} + {clf_name}"
            print(f"\n{pipeline_name}: default settings ({X.shape[1]} features)", flush=True)

            # Same core split as train_evaluate.py: XGBoost uses all cores itself.
            is_xgb = clf_name == "xgboost"
            outer_jobs = 1 if is_xgb else config.GRID_N_JOBS
            threads = -1 if is_xgb else 1

            cv_scores = cross_val_score(make_classifier(clf_name, threads), X_tr, y_tr,
                                        groups=g_tr, cv=cv, scoring=config.CV_SCORING,
                                        n_jobs=outer_jobs)
            t0 = time.perf_counter()
            model = make_classifier(clf_name, threads).fit(X_tr, y_tr)
            fit_s = time.perf_counter() - t0

            row = {"feature_set": fs_name, "classifier": clf_name, "feature_dim": X.shape[1],
                   "cv_f1": cv_scores.mean(), "cv_f1_std": cv_scores.std()}

            for split in ("val", "test"):
                X_s, y_s = X[masks[split]], y[masks[split]]
                t1 = time.perf_counter()
                y_pred = model.predict(X_s)
                pred_ms = 1000 * (time.perf_counter() - t1) / len(y_s)
                row.update(overall_metrics(y_s, y_pred, split))

                if split == "test":
                    row["predict_ms_per_image"] = pred_ms
                    report = classification_report(
                        y_s, y_pred, labels=range(len(class_names)),
                        target_names=class_names, output_dict=True, zero_division=0)
                    per_class_rows += [{"feature_set": fs_name, "classifier": clf_name,
                                        "class": cls,
                                        "precision": report[cls]["precision"],
                                        "recall": report[cls]["recall"],
                                        "f1": report[cls]["f1-score"],
                                        "support": int(report[cls]["support"])}
                                       for cls in class_names]
                    save_confusion_matrix(
                        y_s, y_pred, class_names, f"{pipeline_name} (default, test)",
                        cm_dir / f"{fs_name}__{clf_name}.png")

            row["fit_seconds"] = fit_s
            row["extract_ms_per_image"] = extract_ms
            summary_rows.append(row)
            print(f"  CV F1 {row['cv_f1']:.3f} | val F1 {row['val_f1_macro']:.3f} | "
                  f"test F1 {row['test_f1_macro']:.3f} | fit {fit_s:.1f}s")

    sort_col = f"val_{config.SELECTION_METRIC}"
    summary = pd.DataFrame(summary_rows).sort_values(sort_col, ascending=False)
    summary.to_csv(results_dir / "summary.csv", index=False, float_format="%.4f")
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(results_dir / "per_class_test.csv", index=False, float_format="%.4f")

    # ---- Report -------------------------------------------------------------
    cols = ["feature_set", "classifier", "cv_f1", "val_f1_macro", "test_accuracy",
            "test_f1_macro"]
    print("\n=== All pipelines, default settings (sorted by validation macro-F1) ===")
    print(summary[cols].to_string(index=False, float_format="%.3f"))

    best = summary.iloc[0]
    print(f"\n=== Best pipeline (by val {config.SELECTION_METRIC}): "
          f"{best.feature_set} + {best.classifier} ===")
    print(f"CV F1 {best.cv_f1:.3f} ± {best.cv_f1_std:.3f} | val F1 {best.val_f1_macro:.3f}")
    print(f"Test accuracy {best.test_accuracy:.3f} | macro P {best.test_precision_macro:.3f}"
          f" | macro R {best.test_recall_macro:.3f} | macro F1 {best.test_f1_macro:.3f}")
    best_pc = per_class[(per_class.feature_set == best.feature_set)
                        & (per_class.classifier == best.classifier)]
    print(best_pc[["class", "precision", "recall", "f1", "support"]]
          .to_string(index=False, float_format="%.3f"))

    print("\nTest macro-F1, default - rows: feature set, cols: classifier")
    print(summary.pivot(index="feature_set", columns="classifier", values="test_f1_macro")
          .to_string(float_format="%.3f"))
    print(f"\nSaved results to {results_dir} and confusion matrices to {cm_dir}")


if __name__ == "__main__":
    main()
