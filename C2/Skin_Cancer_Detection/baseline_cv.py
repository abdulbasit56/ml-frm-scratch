"""Step 1b: re-evaluate the midterm models with patient-grouped K-fold.

XGBoost is run on metadata variant A (all columns) and variant B (the five
columns whose missingness leaks the label dropped). The raw-pixel ANN is run
once, since it does not use metadata. OOF probabilities over dev are saved
for the ensemble step.
"""
import numpy as np
import pandas as pd

from cv_utils import (ann_predict, ensure_dirs, fill_oof, inner_split,
                      load_data, load_folds, meta_variant, metrics, oof_array,
                      path, train_ann, train_xgb)


def main():
    ensure_dirs()
    _, X_pix, X_meta, y, groups = load_data()
    _, dev_idx, folds = load_folds()

    oof = {}
    pos = None
    for name in ["oof_xgb_A", "oof_xgb_B", "oof_ann_raw"]:
        oof[name], pos = oof_array(dev_idx)

    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        # Early stopping uses an inner grouped split of the training fold,
        # never the validation fold itself.
        inner_train, inner_val = inner_split(train_idx, y, groups)

        for variant in ["A", "B"]:
            X = meta_variant(X_meta, variant)
            model = train_xgb(X.iloc[inner_train], y[inner_train],
                              X.iloc[inner_val], y[inner_val])
            probs = model.predict_proba(X.iloc[val_idx])[:, 1]
            fill_oof(oof["oof_xgb_" + variant], pos, val_idx, probs)
            m = metrics(y[val_idx], probs)
            rows.append({"model": "xgb", "variant": variant, "fold": fold, **m})
            print(
                f"fold {fold} xgb_{variant}  AUC={m['auc']:.3f} "
                f"recall={m['recall']:.3f} FN={m['fn']} FP={m['fp']}"
            )

        ann = train_ann(X_pix[inner_train], y[inner_train],
                        X_pix[inner_val], y[inner_val])
        probs = ann_predict(ann, X_pix[val_idx])
        fill_oof(oof["oof_ann_raw"], pos, val_idx, probs)
        m = metrics(y[val_idx], probs)
        rows.append({"model": "ann_raw", "variant": "image", "fold": fold, **m})
        print(
            f"fold {fold} ann_raw AUC={m['auc']:.3f} "
            f"recall={m['recall']:.3f} FN={m['fn']} FP={m['fp']}"
        )

    results = pd.DataFrame(rows)
    results.to_csv(path("results", "baseline_cv.csv"), index=False)
    for name, arr in oof.items():
        assert not np.isnan(arr).any(), name + " has missing OOF entries"
        np.save(path("results", name + ".npy"), arr)

    print("\nMean +/- std over 5 folds (threshold 0.5):")
    for (model, variant), grp in results.groupby(["model", "variant"]):
        print(
            f"{model}_{variant}: AUC {grp['auc'].mean():.3f} "
            f"+/- {grp['auc'].std():.3f}   "
            f"recall {grp['recall'].mean():.3f} +/- "
            f"{grp['recall'].std():.3f}"
        )
    print(f"Saved results/baseline_cv.csv and OOF arrays (len {len(dev_idx)})")


if __name__ == "__main__":
    main()
