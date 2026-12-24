"""Feature separability check (Research Question 3).

For each feature set: a 2-D t-SNE plot coloured by class, plus the silhouette
score in the (standardised) feature space - higher = classes better separated.

Usage:
    python plot_features.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from train_evaluate import available_feature_sets, load_feature_set


def main():
    config.require_output_dir()
    out_dir = config.FIGURES_DIR / "tsne"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name in available_feature_sets():
        data = load_feature_set(name)
        X = StandardScaler().fit_transform(data["features"])
        labels = data["labels"]

        sil = silhouette_score(X, labels)
        rows.append({"feature_set": name, "silhouette": sil})

        emb = TSNE(n_components=2, random_state=config.SEED).fit_transform(X)
        fig, ax = plt.subplots(figsize=(8, 6))
        for cls in sorted(np.unique(labels)):
            m = labels == cls
            ax.scatter(emb[m, 0], emb[m, 1], s=12, alpha=0.75, label=cls)
        ax.set_title(f"t-SNE of {name} features (silhouette = {sil:.3f})")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(markerscale=2, fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=150)
        plt.close(fig)
        print(f"{name:<18} silhouette={sil:.3f}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("silhouette", ascending=False).to_csv(
        config.RESULTS_DIR / "silhouette.csv", index=False, float_format="%.4f")
    print(f"\nSaved t-SNE plots to {out_dir}")


if __name__ == "__main__":
    main()
