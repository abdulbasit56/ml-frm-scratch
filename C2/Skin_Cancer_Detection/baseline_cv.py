"""Step 1b: re-test the midterm models with patient-grouped 5-fold cross-validation.

Models:
  xgb_A   XGBoost on all metadata columns
  xgb_B   XGBoost without the five leaky columns
  ann_raw the midterm ANN on raw pixels

For every dev row we keep the OOF prediction (made by the fold model that
did not train on it). ensemble.py uses these later.

Saves: results/baseline_cv.csv, results/oof_xgb_A.npy, oof_xgb_B.npy, oof_ann_raw.npy
"""
import numpy as np
import pandas as pd

from cv_utils import (ann_predict, ensure_dirs, inner_split, load_data, load_folds,
                      metadata_B, metrics, path, train_ann, train_xgb)


def main():
    ensure_dirs()
    _, X_pix, X_meta, y, groups = load_data()
    _, dev_idx, folds = load_folds()

    feature_sets = {"A": X_meta, "B": metadata_B(X_meta)}

    # OOF predictions, one slot per row of the full data (only dev rows get filled)
    oof = {
        "oof_xgb_A": np.zeros(len(y)),
        "oof_xgb_B": np.zeros(len(y)),
        "oof_ann_raw": np.zeros(len(y)),
    }

    rows = []
    for fold, (train_idx, val_idx) in enumerate(folds):
        # early stopping uses a small part of the training fold, never the validation fold
        inner_train, inner_val = inner_split(train_idx, y, groups)

        for variant, X in feature_sets.items():
            model = train_xgb(X.iloc[inner_train], y[inner_train], X.iloc[inner_val], y[inner_val])
            probs = model.predict_proba(X.iloc[val_idx])[:, 1]
            oof["oof_xgb_" + variant][val_idx] = probs

            m = metrics(y[val_idx], probs)
            rows.append({"model": "xgb", "variant": variant, "fold": fold, **m})
            print(f"fold {fold} xgb_{variant}  AUC={m['auc']:.3f} recall={m['recall']:.3f} "
                  f"FN={m['fn']} FP={m['fp']}")

        ann = train_ann(X_pix[inner_train], y[inner_train], X_pix[inner_val], y[inner_val])
        probs = ann_predict(ann, X_pix[val_idx])
        oof["oof_ann_raw"][val_idx] = probs

        m = metrics(y[val_idx], probs)
        rows.append({"model": "ann_raw", "variant": "image", "fold": fold, **m})
        print(f"fold {fold} ann_raw AUC={m['auc']:.3f} recall={m['recall']:.3f} "
              f"FN={m['fn']} FP={m['fp']}")

    results = pd.DataFrame(rows)
    results.to_csv(path("results", "baseline_cv.csv"), index=False)

    # save only the dev rows, in dev_idx order
    for name, preds in oof.items():
        np.save(path("results", name + ".npy"), preds[dev_idx])

    print("\nMean +/- std over 5 folds (threshold 0.5):")
    for (model, variant), group in results.groupby(["model", "variant"]):
        print(f"{model}_{variant}: AUC {group['auc'].mean():.3f} +/- {group['auc'].std():.3f}   "
              f"recall {group['recall'].mean():.3f} +/- {group['recall'].std():.3f}")


if __name__ == "__main__":
    main()
