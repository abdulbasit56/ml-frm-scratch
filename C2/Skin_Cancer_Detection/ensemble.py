"""Step 4: ensemble learning, then the one-time held-out test evaluation.

Base models are diverse on purpose: boosting (XGBoost), bagging (random
forest, bagged trees), a linear model, k-means-feature XGBoost, and two
image ANNs. Strategies are compared on OOF predictions over dev; stacking
performance is estimated with a second grouped CV layer over the OOF matrix
so the meta-learner is never judged on rows it was trained on. The test set
is predicted exactly once, at the very end.
"""
import matplotlib
matplotlib.use("Agg")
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

from cv_utils import (RANDOM_STATE, ann_predict, ensure_dirs, fill_oof,
                      inner_split, load_data, load_folds, meta_variant, metrics,
                      oof_array, path, pick_threshold, train_ann, train_xgb)
from kmeans_analysis import (fit_kmeans_features, read_best_pca_k,
                             read_chosen_ks, transform_kmeans_features)

BASE_MODELS = ["xgb_B", "rf_B", "logreg_B", "xgb_km", "bag_tree_B",
               "ann_raw", "ann_pca"]
STACK_VARIANTS = {
    "stack_all": BASE_MODELS,
    "stack_metadata": ["xgb_B", "rf_B", "logreg_B"],
    # Tabular models only: metadata three + k-means XGBoost + bagged trees.
    "stack_no_pixel": ["xgb_B", "rf_B", "logreg_B", "xgb_km", "bag_tree_B"],
}


def make_rf():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                      random_state=RANDOM_STATE)),
    ])


def make_logreg():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000)),
    ])


def make_bag_tree():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bag", BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
            n_estimators=100, random_state=RANDOM_STATE)),
    ])


def train_new_base_models(X_meta, y, dev_idx, folds):
    """rf_B / logreg_B / bag_tree_B OOF probabilities (bagging + linear)."""
    X_b = meta_variant(X_meta, "B")
    makers = {"rf_B": make_rf, "logreg_B": make_logreg,
              "bag_tree_B": make_bag_tree}
    oof = {}
    for name, make in makers.items():
        arr, pos = oof_array(dev_idx)
        for train_idx, val_idx in folds:
            model = make()
            model.fit(X_b.iloc[train_idx], y[train_idx])
            probs = model.predict_proba(X_b.iloc[val_idx])[:, 1]
            fill_oof(arr, pos, val_idx, probs)
        assert not np.isnan(arr).any()
        np.save(path("results", f"oof_{name}.npy"), arr)
        oof[name] = arr
        print(f"{name} OOF AUC={metrics(y[dev_idx], arr)['auc']:.3f}")
    return oof


def load_oof(name):
    return np.load(path("results", f"oof_{name}.npy"))


def stacking_oof(oof_matrix, y_dev, dev_idx, folds):
    """Nested estimate: meta-learner trained on 4 folds of OOF predictions,
    evaluated on the 5th. Reuses the same grouped folds (mapped to dev
    positions), which is the standard stacking CV estimate."""
    pos = {row: i for i, row in enumerate(dev_idx)}
    nested = np.full(len(dev_idx), np.nan)
    for train_idx, val_idx in folds:
        train_pos = [pos[r] for r in train_idx]
        val_pos = [pos[r] for r in val_idx]
        meta = LogisticRegression(max_iter=1000)
        meta.fit(oof_matrix[train_pos], y_dev[train_pos])
        nested[val_pos] = meta.predict_proba(oof_matrix[val_pos])[:, 1]
    assert not np.isnan(nested).any()
    return nested


def strategy_rows(name, probs, y_dev, dev_idx, folds, detail=""):
    """Overall OOF metrics + per-fold AUC mean/std, at 0.5 and at the
    recall-0.97 threshold picked from dev OOF predictions."""
    pos = {row: i for i, row in enumerate(dev_idx)}
    fold_aucs = []
    for _, val_idx in folds:
        val_pos = [pos[r] for r in val_idx]
        fold_aucs.append(metrics(y_dev[val_pos], probs[val_pos])["auc"])
    rows = []
    for thr_name, thr in [("0.5", 0.5),
                          ("recall97", pick_threshold(y_dev, probs, 0.97))]:
        m = metrics(y_dev, probs, thr)
        rows.append({"strategy": name, "detail": detail,
                     "threshold_type": thr_name, "threshold": thr,
                     "auc_oof": m["auc"], "auc_fold_mean": np.mean(fold_aucs),
                     "auc_fold_std": np.std(fold_aucs, ddof=1),
                     "accuracy": m["accuracy"], "recall": m["recall"],
                     "precision": m["precision"], "fn": m["fn"], "fp": m["fp"]})
    return rows


def refit_base_models(X_pix, X_meta, y, groups, dev_idx, best_pca_k,
                      pixel_k, meta_k):
    """Refit every base model on all of dev. Returns {name: predict_fn},
    where predict_fn(idx) gives P(malignant) for those full-array rows.
    Early stopping still uses an inner grouped split of dev."""
    inner_train, inner_val = inner_split(dev_idx, y, groups)
    X_b = meta_variant(X_meta, "B")
    predictors = {}

    xgb = train_xgb(X_b.iloc[inner_train], y[inner_train],
                    X_b.iloc[inner_val], y[inner_val])
    predictors["xgb_B"] = lambda idx: xgb.predict_proba(X_b.iloc[idx])[:, 1]

    for name, make in [("rf_B", make_rf), ("logreg_B", make_logreg),
                       ("bag_tree_B", make_bag_tree)]:
        model = make()
        model.fit(X_b.iloc[dev_idx], y[dev_idx])
        predictors[name] = (lambda m: lambda idx:
                            m.predict_proba(X_b.iloc[idx])[:, 1])(model)

    fitted_km = fit_kmeans_features(X_pix, X_meta, dev_idx,
                                    best_pca_k, pixel_k, meta_k)

    def km_frame(idx):
        return pd.concat(
            [X_b.iloc[idx].set_index(idx),
             transform_kmeans_features(fitted_km, X_pix, X_meta, idx)], axis=1)

    xgb_km = train_xgb(km_frame(inner_train), y[inner_train],
                       km_frame(inner_val), y[inner_val])
    predictors["xgb_km"] = lambda idx: xgb_km.predict_proba(km_frame(idx))[:, 1]

    ann_raw = train_ann(X_pix[inner_train], y[inner_train],
                        X_pix[inner_val], y[inner_val])
    predictors["ann_raw"] = lambda idx: ann_predict(ann_raw, X_pix[idx])

    # PCA + scaler fit on dev only, then the ANN on standardised scores.
    pca = PCA(n_components=best_pca_k, random_state=RANDOM_STATE)
    dev_scores = pca.fit_transform(X_pix[dev_idx])
    scaler = StandardScaler()
    dev_scores = scaler.fit_transform(dev_scores).astype(np.float32)
    pos = {row: i for i, row in enumerate(dev_idx)}
    ann_pca = train_ann(dev_scores[[pos[r] for r in inner_train]],
                        y[inner_train],
                        dev_scores[[pos[r] for r in inner_val]], y[inner_val])

    def predict_ann_pca(idx):
        scores = scaler.transform(pca.transform(X_pix[idx])).astype(np.float32)
        return ann_predict(ann_pca, scores)

    predictors["ann_pca"] = predict_ann_pca
    return predictors


def main():
    ensure_dirs()
    _, X_pix, X_meta, y, groups = load_data()
    test_idx, dev_idx, folds = load_folds()
    y_dev = y[dev_idx]
    best_pca_k = read_best_pca_k()
    pixel_k, meta_k = read_chosen_ks()

    # --- Base model OOF probabilities (all aligned to dev_idx order) ---
    oof = {
        "xgb_B": load_oof("xgb_B"),
        "xgb_km": load_oof("xgb_km"),
        "ann_raw": load_oof("ann_raw"),
        "ann_pca": load_oof("ann_pca"),
    }
    oof.update(train_new_base_models(X_meta, y, dev_idx, folds))
    oof = {name: oof[name] for name in BASE_MODELS}
    for name in BASE_MODELS:
        assert len(oof[name]) == len(dev_idx)
        print(f"base {name:<10} OOF AUC={metrics(y_dev, oof[name])['auc']:.3f}")

    # Per-fold base results, derived from the OOF arrays.
    pos = {row: i for i, row in enumerate(dev_idx)}
    base_rows = []
    for name in BASE_MODELS:
        for fold, (_, val_idx) in enumerate(folds):
            val_pos = [pos[r] for r in val_idx]
            m = metrics(y_dev[val_pos], oof[name][val_pos])
            base_rows.append({"model": name, "fold": fold, **m})
    pd.DataFrame(base_rows).to_csv(path("results", "ensemble_base_cv.csv"),
                                   index=False)

    # --- Diversity: correlation of OOF probabilities ---
    corr = pd.DataFrame(oof).corr()
    print("\nOOF probability correlations:\n", corr.round(2).to_string())
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(corr.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(BASE_MODELS)), BASE_MODELS, rotation=45, ha="left")
    ax.set_yticks(range(len(BASE_MODELS)), BASE_MODELS)
    for i in range(len(BASE_MODELS)):
        for j in range(len(BASE_MODELS)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color="white", fontsize=8)
    ax.set_title("Correlation of base-model OOF probabilities")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path("figures", "ensemble_oof_corr.png"), dpi=150)
    plt.close(fig)

    # --- Ensemble strategies, all compared on dev OOF predictions ---
    strategies = {}
    best_single = max(BASE_MODELS, key=lambda n: metrics(y_dev, oof[n])["auc"])
    strategies["best_single"] = (oof[best_single], best_single)
    strategies["simple_average"] = (
        np.mean([oof[n] for n in BASE_MODELS], axis=0), "all 7 base models")

    # Midterm-style weighted fusion: grid the tabular weight, pick by OOF AUC.
    best_w, best_auc = None, -1
    for w in np.arange(0, 1.01, 0.05):
        fused = w * oof["xgb_B"] + (1 - w) * oof["ann_raw"]
        auc = metrics(y_dev, fused)["auc"]
        if auc > best_auc:
            best_w, best_auc = round(float(w), 2), auc
    strategies["weighted_tabular_image"] = (
        best_w * oof["xgb_B"] + (1 - best_w) * oof["ann_raw"],
        f"weight {best_w:.2f} on xgb_B")
    print("Weighted fusion best weight on xgb_B:", best_w)

    strategies["soft_voting_metadata"] = (
        np.mean([oof[n] for n in ["xgb_B", "rf_B", "logreg_B"]], axis=0),
        "xgb_B + rf_B + logreg_B")

    coef_rows = []
    for variant, cols in STACK_VARIANTS.items():
        matrix = np.column_stack([oof[n] for n in cols])
        nested = stacking_oof(matrix, y_dev, dev_idx, folds)
        np.save(path("results", f"oof_{variant}.npy"), nested)
        strategies[variant] = (nested, "meta-LogReg on " + ", ".join(cols))
        # Coefficients from the meta-learner fit on the full OOF matrix:
        # which base models does stacking trust?
        meta = LogisticRegression(max_iter=1000)
        meta.fit(matrix, y_dev)
        for col, coef in zip(cols, meta.coef_[0]):
            coef_rows.append({"variant": variant, "base_model": col,
                              "coefficient": coef})
        print(f"{variant} nested OOF AUC={metrics(y_dev, nested)['auc']:.3f}")
    pd.DataFrame(coef_rows).to_csv(path("results", "stacking_coefficients.csv"),
                                   index=False)
    print(pd.DataFrame(coef_rows).round(3).to_string(index=False))

    rows = []
    for name, (probs, detail) in strategies.items():
        rows.extend(strategy_rows(name, probs, y_dev, dev_idx, folds, detail))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(path("results", "ensemble_comparison.csv"), index=False)
    print("\nEnsemble comparison (OOF, dev):")
    print(comparison.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    chart = comparison[comparison["threshold_type"] == "0.5"]
    ax.bar(chart["strategy"], chart["auc_oof"],
           yerr=chart["auc_fold_std"], capsize=3)
    ax.set_ylabel("OOF AUC (dev)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Ensemble strategies compared on dev OOF predictions")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path("figures", "ensemble_comparison.png"), dpi=150)
    plt.close(fig)

    # --- Final choice from dev only, then test exactly once ---
    chosen_variant = max(STACK_VARIANTS,
                         key=lambda v: metrics(y_dev, strategies[v][0])["auc"])
    chosen_cols = STACK_VARIANTS[chosen_variant]
    threshold = pick_threshold(y_dev, strategies[chosen_variant][0], 0.97)
    print("\nChosen final ensemble:", chosen_variant, chosen_cols)
    print(f"Threshold from dev OOF (recall>=0.97): {threshold:.4f}")
    with open(path("results", "final_ensemble.txt"), "w") as f:
        f.write(
            f"variant={chosen_variant}\nbase_models={','.join(chosen_cols)}\n"
            f"threshold={threshold:.6f}\nbest_single={best_single}\n"
            f"weighted_fusion_weight={best_w:.2f}\n"
        )

    predictors = refit_base_models(X_pix, X_meta, y, groups, dev_idx,
                                   best_pca_k, pixel_k, meta_k)
    # Meta-learner refit on the full OOF matrix.
    oof_matrix = np.column_stack([oof[n] for n in chosen_cols])
    meta = LogisticRegression(max_iter=1000)
    meta.fit(oof_matrix, y_dev)

    # The single test-set prediction pass. Nothing is tuned after this.
    test_probs = {name: predictors[name](test_idx) for name in BASE_MODELS}
    test_matrix = np.column_stack([test_probs[n] for n in chosen_cols])
    ensemble_test_probs = meta.predict_proba(test_matrix)[:, 1]
    np.save(path("results", "final_test_probs.npy"), ensemble_test_probs)

    single_threshold = pick_threshold(y_dev, oof[best_single], 0.97)
    final_rows = []
    for name, probs, thr, thr_name in [
            ("best_single:" + best_single, test_probs[best_single], 0.5, "0.5"),
            ("best_single:" + best_single, test_probs[best_single],
             single_threshold, "recall97_dev"),
            ("final_ensemble:" + chosen_variant, ensemble_test_probs, 0.5, "0.5"),
            ("final_ensemble:" + chosen_variant, ensemble_test_probs,
             threshold, "recall97_dev")]:
        m = metrics(y[test_idx], probs, thr)
        final_rows.append({"model": name, "threshold_type": thr_name,
                           "threshold": thr, **m})
        print(
            f"{name} @ {thr_name} (thr={thr:.3f}): AUC={m['auc']:.3f} "
            f"acc={m['accuracy']:.3f} recall={m['recall']:.3f} "
            f"FN={m['fn']} FP={m['fp']}"
        )
        print(
            f"  confusion [[TN,FP],[FN,TP]] = "
            f"[[{m['tn']},{m['fp']}],[{m['fn']},{m['tp']}]]"
        )
    pd.DataFrame(final_rows).to_csv(path("results", "final_test.csv"),
                                    index=False)
    print("Saved results/ensemble_comparison.csv and results/final_test.csv")


if __name__ == "__main__":
    main()
