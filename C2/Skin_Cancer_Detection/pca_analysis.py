"""Step 2a: PCA analysis on image pixels and on metadata.

Analysis fits use dev data only (never the held-out test set). The question
is what PCA keeps: for pixels, how many components carry the variance and
what they look like; for metadata, which features dominate the components.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ensure_dirs, load_data, load_folds,
                      meta_variant, metrics, path)


def components_needed(cumulative, target):
    return int(np.searchsorted(cumulative, target) + 1)


def pixel_pca(X_pix, y, dev_idx):
    # Pixels are already 0-1, so no scaling; PCA centres automatically.
    pca = PCA(n_components=None, random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_pix[dev_idx])
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k90 = components_needed(cumulative, 0.90)
    k95 = components_needed(cumulative, 0.95)
    print(f"Pixel PCA: {k90} components for 90% variance, {k95} for 95%")
    print(
        f"Variance in PC1/PC2: {pca.explained_variance_ratio_[0]:.3f} / "
        f"{pca.explained_variance_ratio_[1]:.3f}"
    )

    # Scree + cumulative.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(pca.explained_variance_ratio_[:300], label="explained variance ratio")
    ax.plot(cumulative[:300], label="cumulative")
    ax.axhline(0.90, color="grey", linestyle="--", linewidth=1)
    ax.axhline(0.95, color="grey", linestyle=":", linewidth=1)
    ax.annotate(f"90% at k={k90}", (k90, 0.90), textcoords="offset points",
                xytext=(5, -12))
    ax.annotate(f"95% at k={k95}", (k95, 0.95), textcoords="offset points",
                xytext=(5, 5))
    ax.set_xlabel("component (first 300 shown)")
    ax.set_ylabel("variance ratio")
    ax.set_title("PCA on lesion pixels (dev set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path("figures", "pca_pix_scree.png"), dpi=150)
    plt.close(fig)

    # Eigenlesions: the top components reshaped back to images.
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(64, 64), cmap="grey")
        ax.set_title(
            f"PC{i + 1} ({100 * pca.explained_variance_ratio_[i]:.1f}%)"
        )
        ax.axis("off")
    fig.suptitle("Top 10 principal components of lesion pixels")
    fig.tight_layout()
    fig.savefig(path("figures", "pca_pix_eigenlesions.png"), dpi=150)
    plt.close(fig)

    # Reconstruction of 4 lesions at increasing k.
    rng = np.random.default_rng(RANDOM_STATE)
    chosen = rng.choice(len(dev_idx), size=4, replace=False)
    ks = [10, 50, 100, 200]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8))
    for r, row in enumerate(chosen):
        original = X_pix[dev_idx[row]]
        axes[r, 0].imshow(original.reshape(64, 64), cmap="grey", vmin=0, vmax=1)
        axes[r, 0].set_title(f"original\ny={y[dev_idx[row]]}")
        axes[r, 0].axis("off")
        for c, k in enumerate(ks):
            # Reconstruct from the first k scores: mean + scores @ components.
            recon = pca.mean_ + scores[row, :k] @ pca.components_[:k]
            axes[r, c + 1].imshow(recon.reshape(64, 64), cmap="grey", vmin=0, vmax=1)
            axes[r, c + 1].set_title(f"k={k}")
            axes[r, c + 1].axis("off")
    fig.suptitle("PCA reconstruction of lesion images")
    fig.tight_layout()
    fig.savefig(path("figures", "pca_pix_reconstruction.png"), dpi=150)
    plt.close(fig)

    # PC1 vs PC2 coloured by diagnosis: do the classes separate at all?
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, name in [(0, "benign"), (1, "malignant")]:
        mask = y[dev_idx] == label
        ax.scatter(scores[mask, 0], scores[mask, 1], s=6, alpha=0.5, label=name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Lesion pixels in PC1-PC2 space (dev set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path("figures", "pca_pix_2d.png"), dpi=150)
    plt.close(fig)
    return k90, k95


def meta_pca(X_meta, y, dev_idx, variant):
    """Impute -> standardise -> PCA, fit on dev only. Returns fitted pieces."""
    X = meta_variant(X_meta, variant).iloc[dev_idx]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))
    pca = PCA(n_components=None, random_state=RANDOM_STATE)
    scores = pca.fit_transform(X_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    print(
        f"Metadata PCA variant {variant}: {X.shape[1]} features, "
        f"{components_needed(cumulative, 0.90)} components for 90% variance"
    )
    return X, pca, scores, cumulative


def metadata_pca(X_meta, y, dev_idx):
    fitted = {v: meta_pca(X_meta, y, dev_idx, v) for v in ["A", "B"]}

    fig, ax = plt.subplots(figsize=(8, 5))
    for variant, (_, _, _, cumulative) in fitted.items():
        ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o",
                label="variant " + variant)
    ax.axhline(0.90, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("components")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA on metadata (dev set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path("figures", "pca_meta_scree.png"), dpi=150)
    plt.close(fig)

    # 2D scatter for both variants side by side (B is the headline one).
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=False, sharey=False)
    for ax, variant in zip(axes, ["A", "B"]):
        scores = fitted[variant][2]
        for label, name in [(0, "benign"), (1, "malignant")]:
            mask = y[dev_idx] == label
            ax.scatter(scores[mask, 0], scores[mask, 1], s=8, alpha=0.5, label=name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Metadata variant " + variant)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path("figures", "pca_meta_2d.png"), dpi=150)
    plt.close(fig)

    # Loadings for variant B: which original features dominate PC1 and PC2?
    X, pca, scores, cumulative = fitted["B"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for pc, ax in enumerate(axes):
        loadings = pd.Series(pca.components_[pc], index=X.columns)
        top = loadings.reindex(loadings.abs().sort_values(ascending=False).index)[:10]
        top.sort_values().plot(kind="barh", ax=ax)
        ax.set_title(f"PC{pc + 1} loadings (variant B)")
        print(
            f"Metadata PC{pc + 1} top features:",
            ", ".join(f"{name} ({value:+.2f})" for name, value in top.items()),
        )
    fig.tight_layout()
    fig.savefig(path("figures", "pca_meta_loadings.png"), dpi=150)
    plt.close(fig)


def metadata_downstream(X_meta, y, folds):
    """Logistic regression on raw standardised metadata B vs top-k PCs.

    Pipelines are refit inside each fold, so imputation/scaling/PCA never
    see the validation fold.
    """
    X = meta_variant(X_meta, "B")
    configs = {"raw": None, "pca_k5": 5, "pca_k10": 10, "pca_k15": 15}
    rows = []
    for name, k in configs.items():
        aucs = []
        for train_idx, val_idx in folds:
            steps = [("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())]
            if k is not None:
                steps.append(("pca", PCA(n_components=k, random_state=RANDOM_STATE)))
            steps.append(("logreg", LogisticRegression(max_iter=1000)))
            model = Pipeline(steps)
            model.fit(X.iloc[train_idx], y[train_idx])
            probs = model.predict_proba(X.iloc[val_idx])[:, 1]
            aucs.append(metrics(y[val_idx], probs)["auc"])
        rows.append({"config": name, "auc_mean": np.mean(aucs),
                     "auc_std": np.std(aucs, ddof=1)})
        print(
            f"Metadata logreg {name:<8} AUC {np.mean(aucs):.3f} "
            f"+/- {np.std(aucs, ddof=1):.3f}"
        )
    pd.DataFrame(rows).to_csv(path("results", "pca_meta_downstream.csv"),
                              index=False)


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
