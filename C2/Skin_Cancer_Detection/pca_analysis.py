"""Step 2a: PCA on the image pixels and on the metadata (dev rows only).

Questions:
  - Pixels: how many components keep 90% / 95% of the variance, and what do
    the top components ("eigenlesions") look like?
  - Metadata: which features dominate the top components, and does a
    logistic regression on PCA scores beat one on the raw features?

Saves: figures/pca_*.png, results/pca_meta_downstream.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ensure_dirs, load_data, load_folds, metadata_B,
                      metrics, path, save_fig)


def components_needed(cumulative, target):
    """Smallest number of components whose cumulative variance reaches `target`."""
    return int(np.searchsorted(cumulative, target) + 1)


def scatter_by_class(ax, scores, labels):
    """Plot PC1 vs PC2, benign and malignant in different colours."""
    for value, name in [(0, "benign"), (1, "malignant")]:
        mask = labels == value
        ax.scatter(scores[mask, 0], scores[mask, 1], s=6, alpha=0.5, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()


# ---------------- pixels ----------------

def pixel_pca(X_pix, y, dev_idx):
    X = X_pix[dev_idx]
    y_dev = y[dev_idx]

    # pixels are already 0-1, so no scaling needed (PCA subtracts the mean itself)
    pca = PCA(random_state=RANDOM_STATE)
    scores = pca.fit_transform(X)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    k90 = components_needed(cumulative, 0.90)
    k95 = components_needed(cumulative, 0.95)
    print(f"Pixel PCA: {k90} components for 90% variance, {k95} for 95%")
    print(f"Variance in PC1/PC2: {ratio[0]:.3f} / {ratio[1]:.3f}")

    # 1) scree plot: variance per component and cumulative
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ratio[:300], label="explained variance ratio")
    ax.plot(cumulative[:300], label="cumulative")
    ax.axhline(0.90, color="grey", linestyle="--", linewidth=1)
    ax.axhline(0.95, color="grey", linestyle=":", linewidth=1)
    ax.annotate(f"90% at k={k90}", (k90, 0.90), textcoords="offset points", xytext=(5, -12))
    ax.annotate(f"95% at k={k95}", (k95, 0.95), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("component (first 300 shown)")
    ax.set_ylabel("variance ratio")
    ax.set_title("PCA on lesion pixels (dev set)")
    ax.legend()
    save_fig(fig, "pca_pix_scree.png")

    # 2) eigenlesions: each component is 4096 numbers, so it can be shown as a 64x64 image
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(64, 64), cmap="grey")
        ax.set_title(f"PC{i + 1} ({100 * ratio[i]:.1f}%)")
        ax.axis("off")
    fig.suptitle("Top 10 principal components of lesion pixels")
    save_fig(fig, "pca_pix_eigenlesions.png")

    # 3) reconstruction: image ~ mean + (first k scores) x (first k components)
    rng = np.random.default_rng(RANDOM_STATE)
    examples = rng.choice(len(X), size=4, replace=False)
    ks = [10, 50, 100, 200]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    for r, i in enumerate(examples):
        axes[r, 0].imshow(X[i].reshape(64, 64), cmap="grey", vmin=0, vmax=1)
        axes[r, 0].set_title(f"original\ny={y_dev[i]}")
        axes[r, 0].axis("off")
        for c, k in enumerate(ks):
            recon = pca.mean_ + scores[i, :k] @ pca.components_[:k]
            axes[r, c + 1].imshow(recon.reshape(64, 64), cmap="grey", vmin=0, vmax=1)
            axes[r, c + 1].set_title(f"k={k}")
            axes[r, c + 1].axis("off")
    fig.suptitle("PCA reconstruction of lesion images")
    save_fig(fig, "pca_pix_reconstruction.png")

    # 4) do benign and malignant separate in the first two components?
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter_by_class(ax, scores, y_dev)
    ax.set_title("Lesion pixels in PC1-PC2 space (dev set)")
    save_fig(fig, "pca_pix_2d.png")


# ---------------- metadata ----------------

def fit_metadata_pca(X):
    """Fill missing values -> standardise -> PCA. Returns (pca, scores)."""
    X_filled = SimpleImputer(strategy="median").fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X_filled)
    pca = PCA(random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_scaled)
    return pca, scores


def metadata_pca(X_meta, y, dev_idx):
    y_dev = y[dev_idx]
    variants = {"A": X_meta.iloc[dev_idx], "B": metadata_B(X_meta).iloc[dev_idx]}

    fitted = {}
    for name, X in variants.items():
        pca, scores = fit_metadata_pca(X)
        fitted[name] = (pca, scores)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        print(f"Metadata PCA variant {name}: {X.shape[1]} features, "
              f"{components_needed(cumulative, 0.90)} components for 90% variance")

    # 1) cumulative variance for both variants
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, (pca, _) in fitted.items():
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", label="variant " + name)
    ax.axhline(0.90, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA on metadata (dev set)")
    ax.legend()
    save_fig(fig, "pca_meta_scree.png")

    # 2) PC1 vs PC2 for both variants
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, name in zip(axes, ["A", "B"]):
        scatter_by_class(ax, fitted[name][1], y_dev)
        ax.set_title("Metadata variant " + name)
    save_fig(fig, "pca_meta_2d.png")

    # 3) loadings for variant B: which original features make up PC1 and PC2?
    pca_b = fitted["B"][0]
    columns = variants["B"].columns
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for pc, ax in enumerate(axes):
        loadings = pd.Series(pca_b.components_[pc], index=columns)
        top10 = loadings[loadings.abs().sort_values(ascending=False).index[:10]]
        top10.sort_values().plot(kind="barh", ax=ax)
        ax.set_title(f"PC{pc + 1} loadings (variant B)")
        print(f"Metadata PC{pc + 1} top features:",
              ", ".join(f"{feat} ({val:+.2f})" for feat, val in top10.items()))
    save_fig(fig, "pca_meta_loadings.png")


def metadata_downstream(X_meta, y, folds):
    """Logistic regression on raw metadata B vs on its top-k PCA scores (5-fold CV).

    Everything (imputer, scaler, PCA) sits in a Pipeline that is refit inside
    each fold, so the validation fold is never used for fitting.
    """
    X = metadata_B(X_meta)
    configs = {"raw": None, "pca_k5": 5, "pca_k10": 10, "pca_k15": 15}

    rows = []
    for name, k in configs.items():
        aucs = []
        for train_idx, val_idx in folds:
            steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
            if k is not None:
                steps.append(("pca", PCA(n_components=k, random_state=RANDOM_STATE)))
            steps.append(("logreg", LogisticRegression(max_iter=1000)))

            model = Pipeline(steps)
            model.fit(X.iloc[train_idx], y[train_idx])
            probs = model.predict_proba(X.iloc[val_idx])[:, 1]
            aucs.append(metrics(y[val_idx], probs)["auc"])

        mean, std = np.mean(aucs), np.std(aucs, ddof=1)
        rows.append({"config": name, "auc_mean": mean, "auc_std": std})
        print(f"Metadata logreg {name:<8} AUC {mean:.3f} +/- {std:.3f}")

    pd.DataFrame(rows).to_csv(path("results", "pca_meta_downstream.csv"), index=False)


def main():
    ensure_dirs()
    _, X_pix, X_meta, y, _ = load_data()
    _, dev_idx, folds = load_folds()
    pixel_pca(X_pix, y, dev_idx)
    metadata_pca(X_meta, y, dev_idx)
    metadata_downstream(X_meta, y, folds)
    print("Saved PCA figures to figures/")


if __name__ == "__main__":
    main()
