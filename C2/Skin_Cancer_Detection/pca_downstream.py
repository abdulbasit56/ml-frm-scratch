"""Step 2b: does PCA help the image model downstream?

In each fold, PCA is fit on the training part only. For each k we train the
same ANN as the raw-pixel model (input = standardised PCA scores) and a
logistic regression. Best k is picked by mean CV AUC of the ANN, since the
ANN is the model PCA would replace the raw pixels for.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ann_predict, ensure_dirs, fill_oof,
                      inner_split, load_data, load_folds, metrics, oof_array,
                      path, train_ann)

K_VALUES = [10, 25, 50, 100, 200]


def main():
    ensure_dirs()
    _, X_pix, _, y, groups = load_data()
    _, dev_idx, folds = load_folds()

    # OOF storage per (model, k), aligned to dev_idx order.
    oof = {}
    pos = None
    for model_name in ["ann", "logreg"]:
        for k in K_VALUES:
            oof[(model_name, k)], pos = oof_array(dev_idx)

    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        inner_train, inner_val = inner_split(train_idx, y, groups)
        # Fit PCA once per fold at the largest k; smaller k = first columns.
        # (PCA components are ordered, so slicing is exact, not an shortcut
        # that changes the result.)
        pca = PCA(n_components=max(K_VALUES), random_state=RANDOM_STATE)
        train_scores = pca.fit_transform(X_pix[train_idx])
        val_scores = pca.transform(X_pix[val_idx])
        # Map full-array rows to positions inside train_scores.
        train_pos = {row: i for i, row in enumerate(train_idx)}
        inner_train_pos = [train_pos[r] for r in inner_train]
        inner_val_pos = [train_pos[r] for r in inner_val]

        for k in K_VALUES:
            # Standardise scores with a scaler fit on training scores only.
            scaler = StandardScaler()
            scaler.fit(train_scores[:, :k])
            X_tr = scaler.transform(train_scores[:, :k]).astype(np.float32)
            X_val = scaler.transform(val_scores[:, :k]).astype(np.float32)

            ann = train_ann(X_tr[inner_train_pos], y[inner_train],
                            X_tr[inner_val_pos], y[inner_val])
            probs = ann_predict(ann, X_val)
            fill_oof(oof[("ann", k)], pos, val_idx, probs)
            m = metrics(y[val_idx], probs)
            rows.append({"model": "ann_pca", "n_components": k, "fold": fold, **m})
            print(f"fold {fold} ann_pca k={k:<3} AUC={m['auc']:.3f}")

            logreg = LogisticRegression(max_iter=1000)
            logreg.fit(X_tr, y[train_idx])
            probs = logreg.predict_proba(X_val)[:, 1]
            fill_oof(oof[("logreg", k)], pos, val_idx, probs)
            m = metrics(y[val_idx], probs)
            rows.append({"model": "logreg_pca", "n_components": k,
                         "fold": fold, **m})
            print(f"fold {fold} logreg_pca k={k:<3} AUC={m['auc']:.3f}")

    results = pd.DataFrame(rows)
    summary = (results.groupby(["model", "n_components"])["auc"]
               .agg(["mean", "std"]).reset_index())
    # Summary (mean +/- std per model and k) is the headline output;
    # fold-level rows are kept alongside it.
    summary.to_csv(path("results", "pca_downstream.csv"), index=False)
    results.to_csv(path("results", "pca_downstream_folds.csv"), index=False)
    print("\nMean +/- std AUC:")
    print(summary.to_string(index=False))

    ann_summary = summary[summary["model"] == "ann_pca"]
    best_k = int(ann_summary.loc[ann_summary["mean"].idxmax(), "n_components"])
    with open(path("results", "best_pca_k.txt"), "w") as f:
        f.write(str(best_k) + "\n")
    print("Best n_components (by ANN mean CV AUC):", best_k)

    for model_name, fname in [("ann", "oof_ann_pca.npy"),
                              ("logreg", "oof_logreg_pca.npy")]:
        arr = oof[(model_name, best_k)]
        assert not np.isnan(arr).any()
        np.save(path("results", fname), arr)

    # Line plot with the raw-pixel ANN as a horizontal reference.
    baseline = pd.read_csv(path("results", "baseline_cv.csv"))
    raw_auc = baseline[baseline["model"] == "ann_raw"]["auc"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name in ["ann_pca", "logreg_pca"]:
        sub = summary[summary["model"] == model_name]
        ax.errorbar(sub["n_components"], sub["mean"], yerr=sub["std"],
                    marker="o", capsize=3, label=model_name)
    ax.axhline(raw_auc, color="grey", linestyle="--",
               label=f"raw-pixel ANN ({raw_auc:.3f})")
    ax.set_xlabel("PCA components")
    ax.set_ylabel("mean CV AUC")
    ax.set_title("Image model AUC vs number of PCA components")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path("figures", "pca_components_vs_auc.png"), dpi=150)
    plt.close(fig)
    print("Saved results/pca_downstream.csv, best_pca_k.txt, OOF arrays, figure")


if __name__ == "__main__":
    main()
