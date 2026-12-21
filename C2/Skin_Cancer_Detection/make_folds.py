"""Step 1a: make the held-out test set and the 5 cross-validation folds (run once).

Why split by patient: 1,373 patients produced 2,298 images. With a random
split, photos of the same patient land in both train and test, and the score
looks better than it really is. Here a patient is always on one side only.

Saves: splits_cv/folds.npz
"""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from cv_utils import RANDOM_STATE, ensure_dirs, load_data, path


def describe(name, idx, y, groups):
    print(f"{name}: n={len(idx)}  malignant={int(y[idx].sum())} ({100 * y[idx].mean():.1f}%)  "
          f"patients={len(np.unique(groups[idx]))}")


def main():
    ensure_dirs()
    _, _, _, y, groups = load_data()
    rows = np.arange(len(y))
    print("rows:", len(y), "patients:", len(np.unique(groups)),
          "malignant:", int(y.sum()), "benign:", int((y == 0).sum()))

    # 1) Test set = one fold out of 7 (~14% of the data), grouped by patient
    #    and stratified (same % malignant). Used only once, in ensemble.py.
    splitter7 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(splitter7.split(rows, y, groups))
    dev_idx = np.sort(dev_idx)
    test_idx = np.sort(test_idx)

    # 2) 5 folds inside the dev rows. split() returns positions inside dev_idx,
    #    so dev_idx[...] turns them back into row numbers of the full data.
    splitter5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for train_pos, val_pos in splitter5.split(dev_idx, y[dev_idx], groups[dev_idx]):
        folds.append((np.sort(dev_idx[train_pos]), np.sort(dev_idx[val_pos])))

    # 3) Sanity checks
    dev_patients = set(groups[dev_idx])
    test_patients = set(groups[test_idx])
    assert len(dev_patients & test_patients) == 0, "a patient is in both dev and test"

    for train_idx, val_idx in folds:
        assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0, "a patient is in train and val"

    # every dev row is in exactly one validation fold
    all_val = np.sort(np.concatenate([val_idx for _, val_idx in folds]))
    assert np.array_equal(all_val, dev_idx), "validation folds do not cover dev exactly once"

    # 4) Save
    to_save = {"test_idx": test_idx, "dev_idx": dev_idx}
    for i, (train_idx, val_idx) in enumerate(folds):
        to_save[f"fold{i}_train"] = train_idx
        to_save[f"fold{i}_val"] = val_idx
    np.savez(path("splits_cv", "folds.npz"), **to_save)

    describe("dev ", dev_idx, y, groups)
    describe("test", test_idx, y, groups)
    for i, (_, val_idx) in enumerate(folds):
        describe(f"fold {i} val", val_idx, y, groups)
    print("Saved splits_cv/folds.npz")


if __name__ == "__main__":
    main()
