"""Step 2b: does PCA help the image model?

For each fold, PCA is fit on the training part only. For each number of
components k, two models are trained on the (standardised) PCA scores:
  - the same ANN as the raw-pixel model
  - a logistic regression
The best k is the one with the highest mean CV AUC for the ANN.

Saves: results/pca_downstream.csv (mean/std per model and k),
       results/pca_downstream_folds.csv (every fold),
       results/best_pca_k.txt, results/oof_ann_pca.npy, results/oof_logreg_pca.npy,
       figures/pca_components_vs_auc.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cv_utils import (RANDOM_STATE, ann_predict, ensure_dirs, inner_split, load_data,
                      load_folds, metrics, path, save_fig, train_ann)

K_VALUES = [10, 25, 50, 100, 200]


def main():
    ensure_dirs()
    _, X_pix, _, y, groups = load_data()
    _, dev_idx, folds = load_folds()

    # OOF predictions for each (model, k); one slot per row of the full data
    oof = {}
    for model_name in ["ann", "logreg"]:
        for k in K_VALUES:
            oof[(model_name, k)] = np.zeros(len(y))

    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        inner_train, inner_val = inner_split(train_idx, y, groups)

        # Fit PCA once with the largest k. Components are ordered by variance,
        # so the first k columns are exactly what PCA(n_components=k) would give.
        pca = PCA(n_components=max(K_VALUES), random_state=RANDOM_STATE)
        train_scores = pca.fit_transform(X_pix[train_idx])
        val_scores = pca.transform(X_pix[val_idx])

        # which rows of the training fold belong to the inner (early-stopping) split
        is_inner_train = np.isin(train_idx, inner_train)
        is_inner_val = np.isin(train_idx, inner_val)

        for k in K_VALUES:
            # standardise the first k scores (scaler fit on the training fold only)
            scaler = StandardScaler().fit(train_scores[:, :k])
            X_train = scaler.transform(train_scores[:, :k]).astype(np.float32)
            X_val = scaler.transform(val_scores[:, :k]).astype(np.float32)

            # ANN
            ann = train_ann(X_train[is_inner_train], y[inner_train],
                            X_train[is_inner_val], y[inner_val])
            probs = ann_predict(ann, X_val)
            oof[("ann", k)][val_idx] = probs
            m = metrics(y[val_idx], probs)
            rows.append({"model": "ann_pca", "n_components": k, "fold": fold, **m})
            print(f"fold {fold} ann_pca k={k:<3} AUC={m['auc']:.3f}")

            # logistic regression (no early stopping, so it uses the whole training fold)
            logreg = LogisticRegression(max_iter=1000).fit(X_train, y[train_idx])
            probs = logreg.predict_proba(X_val)[:, 1]
            oof[("logreg", k)][val_idx] = probs
            m = metrics(y[val_idx], probs)
            rows.append({"model": "logreg_pca", "n_components": k, "fold": fold, **m})
            print(f"fold {fold} logreg_pca k={k:<3} AUC={m['auc']:.3f}")

    # results: every fold, plus mean and std of AUC per (model, k)
    results = pd.DataFrame(rows)
    results.to_csv(path("results", "pca_downstream_folds.csv"), index=False)

    summary = results.groupby(["model", "n_components"])["auc"].agg(["mean", "std"])
    summary = summary.reset_index()
    summary.to_csv(path("results", "pca_downstream.csv"), index=False)
    print("\nMean +/- std AUC:")
    print(summary.to_string(index=False))

    # best k = highest mean AUC for the ANN
    ann_rows = summary[summary["model"] == "ann_pca"]
    best_row = ann_rows.loc[ann_rows["mean"].idxmax()]
    best_k = int(best_row["n_components"])
    with open(path("results", "best_pca_k.txt"), "w") as f:
        f.write(str(best_k) + "\n")
    print("Best n_components (by ANN mean CV AUC):", best_k)

    # save the OOF predictions at the best k (dev rows only, in dev_idx order)
    np.save(path("results", "oof_ann_pca.npy"), oof[("ann", best_k)][dev_idx])
    np.save(path("results", "oof_logreg_pca.npy"), oof[("logreg", best_k)][dev_idx])

    # plot AUC vs k, with the raw-pixel ANN from baseline_cv.py as a reference line
    baseline = pd.read_csv(path("results", "baseline_cv.csv"))
    raw_auc = baseline[baseline["model"] == "ann_raw"]["auc"].mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name in ["ann_pca", "logreg_pca"]:
        part = summary[summary["model"] == model_name]
        ax.errorbar(part["n_components"], part["mean"], yerr=part["std"],
                    marker="o", capsize=3, label=model_name)
    ax.axhline(raw_auc, color="grey", linestyle="--", label=f"raw-pixel ANN ({raw_auc:.3f})")
    ax.set_xlabel("PCA components")
    ax.set_ylabel("mean CV AUC")
    ax.set_title("Image model AUC vs number of PCA components")
    ax.legend()
    save_fig(fig, "pca_components_vs_auc.png")


if __name__ == "__main__":
    main()
