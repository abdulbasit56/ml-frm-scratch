"""Step 3: K-means on pixel-PCA scores and on metadata, plus k-means
distance features for XGBoost.

K-means is unsupervised: labels are used only afterwards to check whether
the clusters happen to line up with diagnosis. The honest expectation is
that pixel clusters track brightness/background more than malignancy.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ensure_dirs, fill_oof, inner_split,
                      load_data, load_folds, meta_variant, metrics, oof_array,
                      path, train_xgb)


def read_best_pca_k():
    with open(path("results", "best_pca_k.txt")) as f:
        return int(f.read().strip())


def sweep_k(X, name):
    """Sweep k=2..10, return (chosen_k, table). Chosen by silhouette score;
    inertia is reported so the elbow can be checked alongside it."""
    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, labels)})
        print(
            f"{name} k={k:2d} inertia={km.inertia_:.1f} "
            f"silhouette={rows[-1]['silhouette']:.3f}"
        )
    table = pd.DataFrame(rows)
    chosen = int(table.loc[table["silhouette"].idxmax(), "k"])
    print(f"{name} chosen k={chosen} (highest silhouette; see elbow in the plot)")
    return chosen, table


def cluster_eval(labels, y_true):
    """Cluster sizes / % malignant, plus purity, ARI and NMI vs diagnosis."""
    rows = []
    correct = 0
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        majority = int(round(y_true[mask].mean()))
        correct += int((y_true[mask] == majority).sum())
        rows.append({"cluster": int(cluster), "size": int(mask.sum()),
                     "pct_malignant": 100 * y_true[mask].mean()})
    table = pd.DataFrame(rows)
    table["purity"] = correct / len(y_true)
    table["ari"] = adjusted_rand_score(y_true, labels)
    table["nmi"] = normalized_mutual_info_score(y_true, labels)
    return table


def pixel_kmeans(X_pix, y, dev_idx, best_k):
    # Cluster in PCA space, not raw 4,096 dims: distances in raw pixel space
    # are dominated by noise. Scores are left unstandardised so the leading
    # components (most variance) count most.
    pca = PCA(n_components=best_k, random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_pix[dev_idx])

    chosen_k, sweep = sweep_k(scores, "pixels")
    sweep.to_csv(path("results", "kmeans_pix_sweep.csv"), index=False)
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(scores)

    evaluation = cluster_eval(labels, y[dev_idx])
    evaluation.to_csv(path("results", "kmeans_pix_eval.csv"), index=False)
    print("Pixel clusters:\n", evaluation.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(sweep["k"], sweep["inertia"], marker="o")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("inertia")
    axes[0].set_title("Elbow (pixel PCA scores)")
    axes[1].plot(sweep["k"], sweep["silhouette"], marker="o")
    axes[1].axvline(chosen_k, color="grey", linestyle="--")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("mean silhouette")
    axes[1].set_title("Silhouette (pixel PCA scores)")
    fig.tight_layout()
    fig.savefig(path("figures", "kmeans_pix_k_selection.png"), dpi=150)
    plt.close(fig)

    # Montage: 8 images nearest each centroid, so a human can see what a
    # cluster actually looks like.
    distances = km.transform(scores)
    fig, axes = plt.subplots(chosen_k, 8, figsize=(12, 1.6 * chosen_k))
    axes = np.atleast_2d(axes)
    for cluster in range(chosen_k):
        nearest = np.argsort(distances[:, cluster])[:8]
        for j, row in enumerate(nearest):
            ax = axes[cluster, j]
            ax.imshow(X_pix[dev_idx[row]].reshape(64, 64), cmap="grey",
                      vmin=0, vmax=1)
            ax.axis("off")
            if j == 0:
                pct = evaluation.loc[evaluation["cluster"] == cluster,
                                     "pct_malignant"].iloc[0]
                ax.set_title(f"cluster {cluster}\n{pct:.0f}% malignant", fontsize=9)
    fig.suptitle("Images nearest each pixel-cluster centroid")
    fig.tight_layout()
    fig.savefig(path("figures", "kmeans_pix_montage.png"), dpi=150)
    plt.close(fig)
    return chosen_k


def metadata_kmeans(df, X_meta, y, dev_idx):
    X = meta_variant(X_meta, "B").iloc[dev_idx]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))

    chosen_k, sweep = sweep_k(X_scaled, "metadata")
    sweep.to_csv(path("results", "kmeans_meta_sweep.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(sweep["k"], sweep["inertia"], marker="o")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("inertia")
    axes[0].set_title("Elbow (metadata, variant B)")
    axes[1].plot(sweep["k"], sweep["silhouette"], marker="o")
    axes[1].axvline(chosen_k, color="grey", linestyle="--")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("mean silhouette")
    axes[1].set_title("Silhouette (metadata, variant B)")
    fig.tight_layout()
    fig.savefig(path("figures", "kmeans_meta_k_selection.png"), dpi=150)
    plt.close(fig)
    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_scaled)

    evaluation = cluster_eval(labels, y[dev_idx])
    evaluation.to_csv(path("results", "kmeans_meta_eval.csv"), index=False)
    print("Metadata clusters:\n", evaluation.to_string(index=False))

    # Profiles in original units so they read as patient/lesion types.
    profile_cols = ["age", "diameter", "bleed", "grew", "elevation"]
    region_cols = [c for c in X_meta.columns if c.startswith("region_")]
    profiles = df.iloc[dev_idx][profile_cols + region_cols].copy()
    profiles["cluster"] = labels
    profiles["diagnostic"] = y[dev_idx]
    profile_table = profiles.groupby("cluster").mean(numeric_only=True)
    profile_table.insert(0, "size", pd.Series(labels).value_counts().sort_index())
    profile_table["pct_malignant"] = 100 * profile_table.pop("diagnostic")
    profile_table.to_csv(path("results", "kmeans_meta_profiles.csv"))
    print("Metadata cluster profiles:\n",
          profile_table[["size", "age", "diameter", "bleed", "grew",
                         "elevation", "pct_malignant"]].round(2).to_string())

    # Scatter in metadata PCA 2D space, coloured by cluster.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(scores[:, 0], scores[:, 1], c=labels, s=10,
                         cmap="tab10", alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Metadata k-means clusters (k={chosen_k}) in PCA space")
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    fig.savefig(path("figures", "kmeans_meta_2d.png"), dpi=150)
    plt.close(fig)
    return chosen_k


# --- K-means distance features (section 4.3), reused by ensemble.py ---

def fit_kmeans_features(X_pix, X_meta, idx, best_pca_k, pixel_k, meta_k):
    """Fit metadata and pixel-PCA k-means on idx rows only."""
    X_b = meta_variant(X_meta, "B").iloc[idx]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    meta_scaled = scaler.fit_transform(imputer.fit_transform(X_b))
    meta_km = KMeans(n_clusters=meta_k, n_init=10, random_state=RANDOM_STATE)
    meta_km.fit(meta_scaled)

    pca = PCA(n_components=best_pca_k, random_state=RANDOM_STATE)
    pix_scores = pca.fit_transform(X_pix[idx])
    pix_km = KMeans(n_clusters=pixel_k, n_init=10, random_state=RANDOM_STATE)
    pix_km.fit(pix_scores)

    return {"imputer": imputer, "scaler": scaler, "meta_km": meta_km,
            "pca": pca, "pix_km": pix_km}


def transform_kmeans_features(fitted, X_pix, X_meta, idx):
    """Distance to every centroid (metadata clusters + pixel clusters)."""
    X_b = meta_variant(X_meta, "B").iloc[idx]
    meta_scaled = fitted["scaler"].transform(fitted["imputer"].transform(X_b))
    meta_dist = fitted["meta_km"].transform(meta_scaled)
    pix_scores = fitted["pca"].transform(X_pix[idx])
    pix_dist = fitted["pix_km"].transform(pix_scores)
    columns = (
        [f"km_meta_{i}" for i in range(meta_dist.shape[1])]
        + [f"km_pix_{i}" for i in range(pix_dist.shape[1])]
    )
    return pd.DataFrame(np.hstack([meta_dist, pix_dist]),
                        columns=columns, index=idx)


def xgb_with_kmeans_features(X_pix, X_meta, y, groups, dev_idx, folds,
                             best_pca_k, pixel_k, meta_k):
    """XGBoost on metadata B + k-means distances, per fold (fit on train)."""
    oof, pos = oof_array(dev_idx)
    rows = []
    baseline = pd.read_csv(path("results", "baseline_cv.csv"))
    xgb_b = baseline[(baseline["model"] == "xgb")
                     & (baseline["variant"] == "B")].set_index("fold")

    for fold, (train_idx, val_idx) in enumerate(folds):
        inner_train, inner_val = inner_split(train_idx, y, groups)
        fitted = fit_kmeans_features(X_pix, X_meta, train_idx,
                                     best_pca_k, pixel_k, meta_k)
        X_train = pd.concat(
            [meta_variant(X_meta, "B").iloc[train_idx].set_index(train_idx),
             transform_kmeans_features(fitted, X_pix, X_meta, train_idx)],
            axis=1)
        X_val = pd.concat(
            [meta_variant(X_meta, "B").iloc[val_idx].set_index(val_idx),
             transform_kmeans_features(fitted, X_pix, X_meta, val_idx)],
            axis=1)
        model = train_xgb(X_train.loc[inner_train], y[inner_train],
                          X_train.loc[inner_val], y[inner_val])
        probs = model.predict_proba(X_val)[:, 1]
        fill_oof(oof, pos, val_idx, probs)
        m = metrics(y[val_idx], probs)
        rows.append({"model": "xgb_km", "fold": fold, **m,
                     "xgb_B_auc": xgb_b.loc[fold, "auc"]})
        print(
            f"fold {fold} xgb_km AUC={m['auc']:.3f} "
            f"(plain xgb_B {xgb_b.loc[fold, 'auc']:.3f})"
        )

    pd.DataFrame(rows).to_csv(path("results", "kmeans_features_cv.csv"),
                              index=False)
    assert not np.isnan(oof).any()
    np.save(path("results", "oof_xgb_km.npy"), oof)
    print(
        f"xgb_km mean AUC {np.mean([r['auc'] for r in rows]):.3f} "
        f"vs xgb_B mean AUC {xgb_b['auc'].mean():.3f}"
    )


def read_chosen_ks():
    chosen = {}
    with open(path("results", "kmeans_chosen_k.txt")) as f:
        for line in f:
            key, value = line.strip().split("=")
            chosen[key] = int(value)
    return chosen["pixel_k"], chosen["meta_k"]


def main():
    ensure_dirs()
    df, X_pix, X_meta, y, groups = load_data()
    _, dev_idx, folds = load_folds()
    best_pca_k = read_best_pca_k()
    print("Using best PCA k =", best_pca_k)

    pixel_k = pixel_kmeans(X_pix, y, dev_idx, best_pca_k)
    meta_k = metadata_kmeans(df, X_meta, y, dev_idx)
    with open(path("results", "kmeans_chosen_k.txt"), "w") as f:
        f.write(f"pixel_k={pixel_k}\nmeta_k={meta_k}\n")

    xgb_with_kmeans_features(X_pix, X_meta, y, groups, dev_idx, folds,
                             best_pca_k, pixel_k, meta_k)
    print("Saved k-means results, figures and oof_xgb_km.npy")


if __name__ == "__main__":
    main()
