"""Step 4: ensemble learning, then the one-time test on the held-out test set.

Base models (deliberately different kinds, so they make different mistakes):
  xgb_B       boosting (XGBoost) on metadata B          from baseline_cv.py
  rf_B        bagging (random forest) on metadata B     trained here
  logreg_B    linear model on metadata B                trained here
  xgb_km      XGBoost + k-means distance features       from kmeans_analysis.py
  bag_tree_B  bagging of decision trees on metadata B   trained here
  ann_raw     ANN on raw pixels                         from baseline_cv.py
  ann_pca     ANN on PCA scores of the pixels           from pca_downstream.py

Ensemble strategies compared (all on dev OOF predictions):
  best_single, simple_average, weighted_tabular_image, soft_voting_metadata,
  and stacking (a logistic regression that learns how much to trust each base model).

The stacking score is "nested": the stacking model for fold i is trained on
the OOF predictions of the other 4 folds, so it is never scored on rows it
learned from. Only after choosing everything on dev do we predict the test set, once.

Saves: results/oof_rf_B.npy, oof_logreg_B.npy, oof_bag_tree_B.npy, oof_stack_*.npy,
       results/ensemble_base_cv.csv, ensemble_comparison.csv, stacking_coefficients.csv,
       results/final_ensemble.txt, final_test.csv, final_test_probs.npy,
       figures/ensemble_oof_corr.png, figures/ensemble_comparison.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cv_utils import (RANDOM_STATE, ann_predict, ensure_dirs, inner_split, load_data,
                      load_folds, metadata_B, metrics, path, pick_threshold, read_best_pca_k,
                      read_chosen_ks, save_fig, train_ann, train_xgb)
from kmeans_analysis import fit_kmeans_features, kmeans_feature_matrix

BASE_MODELS = ["xgb_B", "rf_B", "logreg_B", "xgb_km", "bag_tree_B", "ann_raw", "ann_pca"]

# three stacking versions: which base models the stacking model may use
STACK_VARIANTS = {
    "stack_all": BASE_MODELS,
    "stack_metadata": ["xgb_B", "rf_B", "logreg_B"],
    "stack_no_pixel": ["xgb_B", "rf_B", "logreg_B", "xgb_km", "bag_tree_B"],
}


# ---------------- the three new metadata models ----------------

def make_rf():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE)),
    ])


def make_logreg():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000)),
    ])


def make_bag_tree():
    tree = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bag", BaggingClassifier(estimator=tree, n_estimators=100, random_state=RANDOM_STATE)),
    ])


NEW_MODELS = {"rf_B": make_rf, "logreg_B": make_logreg, "bag_tree_B": make_bag_tree}


# ---------------- helpers ----------------

def load_oof(name, dev_idx, n_rows):
    """Load a saved OOF file (dev rows only) into an array with one slot per row of the full data."""
    full = np.zeros(n_rows)
    full[dev_idx] = np.load(path("results", f"oof_{name}.npy"))
    return full


def nested_stacking(matrix, y, folds):
    """OOF predictions of a stacking model (logistic regression on the base-model predictions).

    matrix has one row per row of the full data and one column per base model.
    For each fold, the stacking model is trained on the other folds only.
    """
    nested = np.zeros(len(y))
    for train_idx, val_idx in folds:
        stacker = LogisticRegression(max_iter=1000)
        stacker.fit(matrix[train_idx], y[train_idx])
        nested[val_idx] = stacker.predict_proba(matrix[val_idx])[:, 1]
    return nested


def summarise(name, detail, probs, y, dev_idx, folds):
    """Two result rows for one strategy: at threshold 0.5 and at the 97%-recall threshold."""
    fold_aucs = [metrics(y[val_idx], probs[val_idx])["auc"] for _, val_idx in folds]
    y_dev, p_dev = y[dev_idx], probs[dev_idx]

    rows = []
    for threshold_type, threshold in [("0.5", 0.5), ("recall97", pick_threshold(y_dev, p_dev, 0.97))]:
        m = metrics(y_dev, p_dev, threshold)
        rows.append({"strategy": name, "detail": detail,
                     "threshold_type": threshold_type, "threshold": threshold,
                     "auc_oof": m["auc"], "auc_fold_mean": np.mean(fold_aucs),
                     "auc_fold_std": np.std(fold_aucs, ddof=1),
                     "accuracy": m["accuracy"], "recall": m["recall"],
                     "precision": m["precision"], "fn": m["fn"], "fp": m["fp"]})
    return rows


def test_predictions(X_pix, X_meta, y, groups, dev_idx, test_idx, n_components, pixel_k, meta_k):
    """Retrain every base model on ALL dev rows and predict the test rows.

    Early stopping (XGBoost, ANN) still uses an inner patient-grouped split of dev.
    Returns {model name: probabilities for test_idx}.
    """
    inner_train, inner_val = inner_split(dev_idx, y, groups)
    X_b = metadata_B(X_meta)
    test_probs = {}

    # XGBoost on metadata B
    xgb = train_xgb(X_b.iloc[inner_train], y[inner_train], X_b.iloc[inner_val], y[inner_val])
    test_probs["xgb_B"] = xgb.predict_proba(X_b.iloc[test_idx])[:, 1]

    # random forest, logistic regression, bagged trees
    for name, make_model in NEW_MODELS.items():
        model = make_model().fit(X_b.iloc[dev_idx], y[dev_idx])
        test_probs[name] = model.predict_proba(X_b.iloc[test_idx])[:, 1]

    # XGBoost with k-means distance features (k-means fit on dev)
    fitted = fit_kmeans_features(X_pix, X_meta, dev_idx, n_components, pixel_k, meta_k)
    xgb_km = train_xgb(kmeans_feature_matrix(fitted, X_pix, X_meta, inner_train), y[inner_train],
                       kmeans_feature_matrix(fitted, X_pix, X_meta, inner_val), y[inner_val])
    test_probs["xgb_km"] = xgb_km.predict_proba(kmeans_feature_matrix(fitted, X_pix, X_meta, test_idx))[:, 1]

    # ANN on raw pixels
    ann_raw = train_ann(X_pix[inner_train], y[inner_train], X_pix[inner_val], y[inner_val])
    test_probs["ann_raw"] = ann_predict(ann_raw, X_pix[test_idx])

    # ANN on standardised PCA scores (PCA and scaler fit on dev)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    dev_scores = scaler.fit_transform(pca.fit_transform(X_pix[dev_idx])).astype(np.float32)
    is_inner_train = np.isin(dev_idx, inner_train)
    is_inner_val = np.isin(dev_idx, inner_val)
    ann_pca = train_ann(dev_scores[is_inner_train], y[inner_train], dev_scores[is_inner_val], y[inner_val])
    test_scores = scaler.transform(pca.transform(X_pix[test_idx])).astype(np.float32)
    test_probs["ann_pca"] = ann_predict(ann_pca, test_scores)

    return test_probs


# ---------------- main ----------------

def main():
    ensure_dirs()
    _, X_pix, X_meta, y, groups = load_data()
    test_idx, dev_idx, folds = load_folds()
    y_dev = y[dev_idx]
    n_components = read_best_pca_k()
    pixel_k, meta_k = read_chosen_ks()

    # ---- 1. OOF predictions of all 7 base models (one slot per row of the full data) ----
    oof = {}
    for name in ["xgb_B", "xgb_km", "ann_raw", "ann_pca"]:
        oof[name] = load_oof(name, dev_idx, len(y))

    X_b = metadata_B(X_meta)
    for name, make_model in NEW_MODELS.items():
        oof[name] = np.zeros(len(y))
        for train_idx, val_idx in folds:
            model = make_model().fit(X_b.iloc[train_idx], y[train_idx])
            oof[name][val_idx] = model.predict_proba(X_b.iloc[val_idx])[:, 1]
        np.save(path("results", f"oof_{name}.npy"), oof[name][dev_idx])
        print(f"{name} OOF AUC={metrics(y_dev, oof[name][dev_idx])['auc']:.3f}")

    for name in BASE_MODELS:
        print(f"base {name:<10} OOF AUC={metrics(y_dev, oof[name][dev_idx])['auc']:.3f}")

    # per-fold results of each base model
    base_rows = []
    for name in BASE_MODELS:
        for fold, (_, val_idx) in enumerate(folds):
            m = metrics(y[val_idx], oof[name][val_idx])
            base_rows.append({"model": name, "fold": fold, **m})
    pd.DataFrame(base_rows).to_csv(path("results", "ensemble_base_cv.csv"), index=False)

    # ---- 2. Diversity: how correlated are the base models' predictions? ----
    corr = pd.DataFrame({name: oof[name][dev_idx] for name in BASE_MODELS}).corr()
    print("\nOOF probability correlations:\n", corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(BASE_MODELS)), BASE_MODELS, rotation=45, ha="left")
    ax.set_yticks(range(len(BASE_MODELS)), BASE_MODELS)
    for i in range(len(BASE_MODELS)):
        for j in range(len(BASE_MODELS)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Correlation of base-model OOF probabilities")
    fig.colorbar(image, ax=ax)
    save_fig(fig, "ensemble_oof_corr.png")

    # ---- 3. Ensemble strategies: name -> (probabilities, description) ----
    strategies = {}

    # a) best single model
    best_single, best_single_auc = None, -1
    for name in BASE_MODELS:
        auc = metrics(y_dev, oof[name][dev_idx])["auc"]
        if auc > best_single_auc:
            best_single, best_single_auc = name, auc
    strategies["best_single"] = (oof[best_single], best_single)

    # b) simple average of all 7 models
    average = np.mean([oof[name] for name in BASE_MODELS], axis=0)
    strategies["simple_average"] = (average, "all 7 base models")

    # c) midterm-style fusion: w * xgb_B + (1 - w) * ann_raw, try w = 0, 0.05, ..., 1
    best_w, best_auc = None, -1
    for w in np.arange(0, 1.01, 0.05):
        fused = w * oof["xgb_B"] + (1 - w) * oof["ann_raw"]
        auc = metrics(y_dev, fused[dev_idx])["auc"]
        if auc > best_auc:
            best_w, best_auc = round(float(w), 2), auc
    fused = best_w * oof["xgb_B"] + (1 - best_w) * oof["ann_raw"]
    strategies["weighted_tabular_image"] = (fused, f"weight {best_w:.2f} on xgb_B")
    print("Weighted fusion best weight on xgb_B:", best_w)

    # d) soft voting = average of the three metadata models
    voting = np.mean([oof["xgb_B"], oof["rf_B"], oof["logreg_B"]], axis=0)
    strategies["soft_voting_metadata"] = (voting, "xgb_B + rf_B + logreg_B")

    # e) stacking, three versions
    coef_rows = []
    for variant, cols in STACK_VARIANTS.items():
        matrix = np.column_stack([oof[name] for name in cols])
        nested = nested_stacking(matrix, y, folds)
        np.save(path("results", f"oof_{variant}.npy"), nested[dev_idx])
        strategies[variant] = (nested, "meta-LogReg on " + ", ".join(cols))
        print(f"{variant} nested OOF AUC={metrics(y_dev, nested[dev_idx])['auc']:.3f}")

        # weights of the stacking model trained on all dev rows: which models does it trust?
        stacker = LogisticRegression(max_iter=1000).fit(matrix[dev_idx], y_dev)
        for col, coef in zip(cols, stacker.coef_[0]):
            coef_rows.append({"variant": variant, "base_model": col, "coefficient": coef})

    coefficients = pd.DataFrame(coef_rows)
    coefficients.to_csv(path("results", "stacking_coefficients.csv"), index=False)
    print(coefficients.round(3).to_string(index=False))

    # ---- 4. Compare all strategies ----
    rows = []
    for name, (probs, detail) in strategies.items():
        rows += summarise(name, detail, probs, y, dev_idx, folds)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(path("results", "ensemble_comparison.csv"), index=False)
    print("\nEnsemble comparison (OOF, dev):")
    print(comparison.round(3).to_string(index=False))

    at_half = comparison[comparison["threshold_type"] == "0.5"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(at_half["strategy"], at_half["auc_oof"], yerr=at_half["auc_fold_std"], capsize=3)
    ax.set_ylabel("OOF AUC (dev)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Ensemble strategies compared on dev OOF predictions")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, "ensemble_comparison.png")

    # ---- 5. Choose the final ensemble using dev only ----
    chosen, chosen_auc = None, -1
    for variant in STACK_VARIANTS:
        auc = metrics(y_dev, strategies[variant][0][dev_idx])["auc"]
        if auc > chosen_auc:
            chosen, chosen_auc = variant, auc
    chosen_cols = STACK_VARIANTS[chosen]
    threshold = pick_threshold(y_dev, strategies[chosen][0][dev_idx], 0.97)
    print("\nChosen final ensemble:", chosen, chosen_cols)
    print(f"Threshold from dev OOF (recall>=0.97): {threshold:.4f}")
    with open(path("results", "final_ensemble.txt"), "w") as f:
        f.write(f"variant={chosen}\nbase_models={','.join(chosen_cols)}\n"
                f"threshold={threshold:.6f}\nbest_single={best_single}\n"
                f"weighted_fusion_weight={best_w:.2f}\n")

    # ---- 6. The one and only test-set evaluation ----
    test_probs = test_predictions(X_pix, X_meta, y, groups, dev_idx, test_idx,
                                  n_components, pixel_k, meta_k)

    # stacking model trained on all dev OOF predictions, applied to the test predictions
    stacker = LogisticRegression(max_iter=1000)
    stacker.fit(np.column_stack([oof[name][dev_idx] for name in chosen_cols]), y_dev)
    ensemble_probs = stacker.predict_proba(np.column_stack([test_probs[name] for name in chosen_cols]))[:, 1]
    np.save(path("results", "final_test_probs.npy"), ensemble_probs)

    single_threshold = pick_threshold(y_dev, oof[best_single][dev_idx], 0.97)
    checks = [
        ("best_single:" + best_single, test_probs[best_single], 0.5, "0.5"),
        ("best_single:" + best_single, test_probs[best_single], single_threshold, "recall97_dev"),
        ("final_ensemble:" + chosen, ensemble_probs, 0.5, "0.5"),
        ("final_ensemble:" + chosen, ensemble_probs, threshold, "recall97_dev"),
    ]
    final_rows = []
    for name, probs, thr, thr_name in checks:
        m = metrics(y[test_idx], probs, thr)
        final_rows.append({"model": name, "threshold_type": thr_name, "threshold": thr, **m})
        print(f"{name} @ {thr_name} (thr={thr:.3f}): AUC={m['auc']:.3f} acc={m['accuracy']:.3f} "
              f"recall={m['recall']:.3f} FN={m['fn']} FP={m['fp']}")
        print(f"  confusion [[TN,FP],[FN,TP]] = [[{m['tn']},{m['fp']}],[{m['fn']},{m['tp']}]]")
    pd.DataFrame(final_rows).to_csv(path("results", "final_test.csv"), index=False)


if __name__ == "__main__":
    main()
