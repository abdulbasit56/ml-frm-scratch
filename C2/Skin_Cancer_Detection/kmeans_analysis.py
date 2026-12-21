"""Step 3: K-means clustering on the images and on the metadata.

K-means does not use the labels. We only look at the labels afterwards, to
check whether the clusters happen to match benign/malignant.

Then we test one practical use: the distance from each row to every cluster
centre is added as extra features for XGBoost ("k-means features").

Saves: results/kmeans_*.csv, results/kmeans_chosen_k.txt, results/oof_xgb_km.npy,
       figures/kmeans_*.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ensure_dirs, inner_split, load_data, load_folds,
                      metadata_B, metrics, path, read_best_pca_k, save_fig, train_xgb)


def make_kmeans(k):
    return KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)


def choose_k(X, name):
    """Try k = 2..10 and pick the k with the highest silhouette score.

    Inertia (for the elbow method) is recorded too, so it can be plotted.
    """
    rows = []
    for k in range(2, 11):
        km = make_kmeans(k)
        labels = km.fit_predict(X)
        silhouette = silhouette_score(X, labels)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette})
        print(f"{name} k={k:2d} inertia={km.inertia_:.1f} silhouette={silhouette:.3f}")

    sweep = pd.DataFrame(rows)
    best_k = int(sweep.loc[sweep["silhouette"].idxmax(), "k"])
    print(f"{name} chosen k={best_k} (highest silhouette)")
    return best_k, sweep


def plot_k_selection(sweep, chosen_k, title, filename):
    """Elbow plot (inertia) and silhouette plot side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(sweep["k"], sweep["inertia"], marker="o")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("inertia")
    axes[0].set_title(f"Elbow ({title})")
    axes[1].plot(sweep["k"], sweep["silhouette"], marker="o")
    axes[1].axvline(chosen_k, color="grey", linestyle="--")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("mean silhouette")
    axes[1].set_title(f"Silhouette ({title})")
    save_fig(fig, filename)


def compare_clusters_with_labels(clusters, y_true):
    """Per cluster: size and % malignant. Plus overall purity, ARI and NMI.

    purity: give each cluster its majority label; fraction of rows that are right.
    ARI / NMI: 0 = clusters unrelated to diagnosis, 1 = clusters equal diagnosis.
    """
    rows = []
    correct = 0
    for c in np.unique(clusters):
        in_cluster = clusters == c
        pct_malignant = 100 * y_true[in_cluster].mean()
        majority_label = 1 if pct_malignant > 50 else 0
        correct += (y_true[in_cluster] == majority_label).sum()
        rows.append({"cluster": int(c), "size": int(in_cluster.sum()), "pct_malignant": pct_malignant})

    table = pd.DataFrame(rows)
    table["purity"] = correct / len(y_true)
    table["ari"] = adjusted_rand_score(y_true, clusters)
    table["nmi"] = normalized_mutual_info_score(y_true, clusters)
    return table


def scale_metadata(X):
    """Fill missing values with the median, then standardise. Returns (imputer, scaler, X_scaled)."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))
    return imputer, scaler, X_scaled


# ---------------- clustering the images ----------------

def pixel_kmeans(X_pix, y, dev_idx, n_components):
    # Cluster in PCA space, not on the raw 4,096 pixels: raw pixel distances are mostly noise.
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_pix[dev_idx])

    k, sweep = choose_k(scores, "pixels")
    sweep.to_csv(path("results", "kmeans_pix_sweep.csv"), index=False)
    plot_k_selection(sweep, k, "pixel PCA scores", "kmeans_pix_k_selection.png")

    km = make_kmeans(k)
    clusters = km.fit_predict(scores)

    table = compare_clusters_with_labels(clusters, y[dev_idx])
    table.to_csv(path("results", "kmeans_pix_eval.csv"), index=False)
    print("Pixel clusters:\n", table.to_string(index=False))

    # montage: the 8 images closest to each cluster centre, to see what a cluster looks like
    distances = km.transform(scores)       # distance of every image to every centre
    fig, axes = plt.subplots(k, 8, figsize=(12, 1.6 * k))
    axes = np.atleast_2d(axes)
    for c in range(k):
        nearest = np.argsort(distances[:, c])[:8]
        for j, i in enumerate(nearest):
            ax = axes[c, j]
            ax.imshow(X_pix[dev_idx[i]].reshape(64, 64), cmap="grey", vmin=0, vmax=1)
            ax.axis("off")
        pct = table.loc[table["cluster"] == c, "pct_malignant"].iloc[0]
        axes[c, 0].set_title(f"cluster {c}\n{pct:.0f}% malignant", fontsize=9)
    fig.suptitle("Images nearest each pixel-cluster centroid")
    save_fig(fig, "kmeans_pix_montage.png")
    return k


# ---------------- clustering the metadata ----------------

def metadata_kmeans(df, X_meta, y, dev_idx):
    _, _, X_scaled = scale_metadata(metadata_B(X_meta).iloc[dev_idx])

    k, sweep = choose_k(X_scaled, "metadata")
    sweep.to_csv(path("results", "kmeans_meta_sweep.csv"), index=False)
    plot_k_selection(sweep, k, "metadata, variant B", "kmeans_meta_k_selection.png")

    clusters = make_kmeans(k).fit_predict(X_scaled)

    table = compare_clusters_with_labels(clusters, y[dev_idx])
    table.to_csv(path("results", "kmeans_meta_eval.csv"), index=False)
    print("Metadata clusters:\n", table.to_string(index=False))

    # cluster profiles: average of some original columns per cluster (readable units)
    region_cols = [c for c in X_meta.columns if c.startswith("region_")]
    profile_cols = ["age", "diameter", "bleed", "grew", "elevation"] + region_cols
    data = df.iloc[dev_idx][profile_cols].copy()
    data["cluster"] = clusters

    profiles = data.groupby("cluster").mean()
    profiles.insert(0, "size", np.bincount(clusters))
    profiles["pct_malignant"] = [100 * y[dev_idx][clusters == c].mean() for c in profiles.index]
    profiles.to_csv(path("results", "kmeans_meta_profiles.csv"))
    print("Metadata cluster profiles:\n",
          profiles[["size", "age", "diameter", "bleed", "grew", "elevation", "pct_malignant"]]
          .round(2).to_string())

    # show the clusters in 2D (first two PCA components of the metadata)
    scores = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(7, 5))
    points = ax.scatter(scores[:, 0], scores[:, 1], c=clusters, s=10, cmap="tab10", alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Metadata k-means clusters (k={k}) in PCA space")
    fig.colorbar(points, ax=ax, label="cluster")
    save_fig(fig, "kmeans_meta_2d.png")
    return k


# ---------------- k-means distances as extra XGBoost features ----------------
# (also used by ensemble.py)

def fit_kmeans_features(X_pix, X_meta, idx, n_components, pixel_k, meta_k):
    """Fit the metadata k-means and the pixel (PCA) k-means on rows `idx` only."""
    imputer, scaler, meta_scaled = scale_metadata(metadata_B(X_meta).iloc[idx])
    meta_km = make_kmeans(meta_k).fit(meta_scaled)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pix_scores = pca.fit_transform(X_pix[idx])
    pix_km = make_kmeans(pixel_k).fit(pix_scores)

    return {"imputer": imputer, "scaler": scaler, "meta_km": meta_km, "pca": pca, "pix_km": pix_km}


def kmeans_feature_matrix(fitted, X_pix, X_meta, idx):
    """Metadata B columns + distance to every metadata centre + distance to every pixel centre."""
    X_b = metadata_B(X_meta).iloc[idx]
    meta_scaled = fitted["scaler"].transform(fitted["imputer"].transform(X_b))
    meta_dist = fitted["meta_km"].transform(meta_scaled)

    pix_scores = fitted["pca"].transform(X_pix[idx])
    pix_dist = fitted["pix_km"].transform(pix_scores)

    return np.hstack([X_b.to_numpy(dtype=float), meta_dist, pix_dist])


def xgb_with_kmeans_features(X_pix, X_meta, y, groups, dev_idx, folds, n_components, pixel_k, meta_k):
    """5-fold CV of XGBoost on metadata B + k-means distances (k-means fit on the training fold)."""
    baseline = pd.read_csv(path("results", "baseline_cv.csv"))
    xgb_b = baseline[(baseline["model"] == "xgb") & (baseline["variant"] == "B")]
    xgb_b_auc = xgb_b["auc"].to_numpy()       # one AUC per fold, for comparison

    oof = np.zeros(len(y))
    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        inner_train, inner_val = inner_split(train_idx, y, groups)

        fitted = fit_kmeans_features(X_pix, X_meta, train_idx, n_components, pixel_k, meta_k)
        X_inner_train = kmeans_feature_matrix(fitted, X_pix, X_meta, inner_train)
        X_inner_val = kmeans_feature_matrix(fitted, X_pix, X_meta, inner_val)
        X_val = kmeans_feature_matrix(fitted, X_pix, X_meta, val_idx)

        model = train_xgb(X_inner_train, y[inner_train], X_inner_val, y[inner_val])
        probs = model.predict_proba(X_val)[:, 1]
        oof[val_idx] = probs

        m = metrics(y[val_idx], probs)
        rows.append({"model": "xgb_km", "fold": fold, **m, "xgb_B_auc": xgb_b_auc[fold]})
        print(f"fold {fold} xgb_km AUC={m['auc']:.3f} (plain xgb_B {xgb_b_auc[fold]:.3f})")

    pd.DataFrame(rows).to_csv(path("results", "kmeans_features_cv.csv"), index=False)
    np.save(path("results", "oof_xgb_km.npy"), oof[dev_idx])
    print(f"xgb_km mean AUC {np.mean([r['auc'] for r in rows]):.3f} "
          f"vs xgb_B mean AUC {xgb_b_auc.mean():.3f}")


def main():
    ensure_dirs()
    df, X_pix, X_meta, y, groups = load_data()
    _, dev_idx, folds = load_folds()
    n_components = read_best_pca_k()
    print("Using best PCA k =", n_components)

    pixel_k = pixel_kmeans(X_pix, y, dev_idx, n_components)
    meta_k = metadata_kmeans(df, X_meta, y, dev_idx)
    with open(path("results", "kmeans_chosen_k.txt"), "w") as f:
        f.write(f"pixel_k={pixel_k}\nmeta_k={meta_k}\n")

    xgb_with_kmeans_features(X_pix, X_meta, y, groups, dev_idx, folds, n_components, pixel_k, meta_k)


if __name__ == "__main__":
    main()
