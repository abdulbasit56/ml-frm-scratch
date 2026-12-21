"""Step 1a: build the patient-grouped held-out test set + 5 dev folds once.

Why grouped: 1,373 patients produced 2,298 images, so a random split puts
the same patient in train and test and inflates the score. Grouping by
patient means every fold is evaluated on patients the model never saw.
"""
import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from cv_utils import RANDOM_STATE, ensure_dirs, load_data, path


def main():
    ensure_dirs()
    df, X_pix, X_meta, y, groups = load_data()
    print("rows:", len(df), "patients:", len(np.unique(groups)),
          "malignant:", int(y.sum()), "benign:", int((y == 0).sum()))

    indices = np.arange(len(df))

    # Held-out test set: first validation fold of a 7-fold grouped split (~14%).
    # It is touched exactly once, in ensemble.py's final step.
    splitter7 = StratifiedGroupKFold(n_splits=7, shuffle=True,
                                     random_state=RANDOM_STATE)
    dev_idx, test_idx = next(splitter7.split(indices, y, groups))
    dev_idx = np.sort(dev_idx)
    test_idx = np.sort(test_idx)

    # 5-fold CV inside dev. Fold indices are stored as positions into the
    # full 2,298-row arrays, so every script indexes the same way.
    splitter5 = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                     random_state=RANDOM_STATE)
    folds = []
    for train_pos, val_pos in splitter5.split(dev_idx, y[dev_idx], groups[dev_idx]):
        folds.append((np.sort(dev_idx[train_pos]), np.sort(dev_idx[val_pos])))

    # Assertions: no patient in both dev and test, or in two validation folds.
    assert not set(groups[dev_idx]) & set(groups[test_idx]), "patient in dev+test"
    seen_val_patients = set()
    for train_idx, val_idx in folds:
        assert not set(groups[train_idx]) & set(groups[val_idx]), "patient in train+val"
        assert not seen_val_patients & set(groups[val_idx]), "patient in two val folds"
        seen_val_patients |= set(groups[val_idx])
    # Every dev row is validated exactly once (so OOF coverage is complete).
    all_val = np.concatenate([val for _, val in folds])
    assert np.array_equal(np.sort(all_val), dev_idx)

    save = {"test_idx": test_idx, "dev_idx": dev_idx}
    for i, (train_idx, val_idx) in enumerate(folds):
        save["fold%d_train" % i] = train_idx
        save["fold%d_val" % i] = val_idx
    np.savez(path("splits_cv", "folds.npz"), **save)

    def balance(name, idx):
        print("%s: n=%d  malignant=%d (%.1f%%)  patients=%d"
              % (name, len(idx), int(y[idx].sum()),
                 100 * y[idx].mean(), len(np.unique(groups[idx]))))

    balance("dev ", dev_idx)
    balance("test", test_idx)
    for i, (train_idx, val_idx) in enumerate(folds):
        balance("fold %d val" % i, val_idx)
    print("Saved", os.path.join("splits_cv", "folds.npz"))


if __name__ == "__main__":
    main()
