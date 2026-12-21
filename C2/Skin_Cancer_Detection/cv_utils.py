"""Shared helpers for the final-project extensions.

Why this file exists: every new script needs the same data loading, the same
patient-grouped folds and the same metrics. Keeping them in one place means
the folds and the OOF alignment cannot drift apart between scripts.
"""
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42

# The five columns whose missingness leaks the label (see FINALS_GUIDE.md 1):
# every malignant row has them filled in, 804 benign rows have them all missing.
LEAKY_COLS = ["smoke", "gender", "skin_cancer_history", "fitspatrick", "diameter"]


def path(*parts):
    return os.path.join(BASE_DIR, *parts)


def load_data():
    """Return df, X_pix (2298, 4096), X_meta (no img_id/diagnostic), y, groups."""
    df = pd.read_csv(path("metadata_cleaned.csv"))
    X_pix = np.load(path("images_greyscale.npy"))
    ids = np.load(path("images_ids.npy"))
    # Row order of the image array must match the metadata rows exactly.
    assert np.array_equal(ids, df["img_id"].values.astype(str)), \
        "images_ids.npy does not match metadata_cleaned.csv row order"
    assert X_pix.shape == (len(df), 4096), X_pix.shape
    X_meta = df.drop(columns=["img_id", "diagnostic"])
    y = df["diagnostic"].to_numpy()
    # img_id looks like PAT_<patient>_<lesion>_<image>.png
    groups = df["img_id"].str.split("_").str[1].to_numpy()
    return df, X_pix, X_meta, y, groups


def load_folds():
    """Return test_idx, dev_idx, folds (list of 5 (train_idx, val_idx)).

    All indices are row positions into the full 2,298-row arrays.
    """
    data = np.load(path("splits_cv", "folds.npz"))
    folds = [(data[f"fold{i}_train"], data[f"fold{i}_val"]) for i in range(5)]
    return data["test_idx"], data["dev_idx"], folds


def metrics(y, p, thr=0.5):
    """AUC / accuracy / recall / precision / FN / FP at a threshold."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float).flatten()
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "tp": int(tp),
    }


def pick_threshold(y, p, target_recall=0.97):
    """Highest threshold that still reaches target recall.

    Mirrors the logic in fusion.py: missing a cancer is far worse than a
    false alarm, so we trade false positives for recall, but no further
    than needed.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float).flatten()
    # Candidate thresholds are the observed probabilities, highest first.
    for thr in np.sort(np.unique(p))[::-1]:
        pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp / (tp + fn) >= target_recall:
            return float(thr)
    return float(p.min())


def inner_split(idx, y, groups):
    """Carve a patient-grouped ~15% inner split out of idx (for early stopping).

    The validation fold must never be used for early stopping, so each
    training fold gives up a small grouped slice of itself instead.
    Returns (inner_train_idx, inner_val_idx) as full-array row positions.
    """
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True,
                                     random_state=RANDOM_STATE)
    inner_train, inner_val = next(splitter.split(idx, y[idx], groups[idx]))
    return idx[inner_train], idx[inner_val]


def meta_variant(X_meta, variant):
    """Variant A = all metadata columns. Variant B = leaky columns dropped."""
    if variant == "A":
        return X_meta
    if variant == "B":
        return X_meta.drop(columns=LEAKY_COLS)
    raise ValueError("variant must be 'A' or 'B'")


def train_xgb(X_train, y_train, X_es, y_es):
    """XGBoost with the same hyperparameters as xgb.py.

    X_es/y_es is the inner early-stopping split (never the validation fold).
    """
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        verbosity=0,
        random_state=RANDOM_STATE,
        early_stopping_rounds=50,
    )
    model.fit(X_train, y_train, eval_set=[(X_es, y_es)], verbose=False)
    return model


def train_ann(X_train, y_train, X_es, y_es, epochs=50):
    """The midterm ANN recipe (ANN.py), with input width = X_train.shape[1].

    Same architecture for raw pixels and PCA scores, so the comparison in
    pca_downstream.py is about the input representation, not the network.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.models import Sequential

    tf.random.set_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.keras.backend.clear_session()

    model = Sequential([
        Dense(128, activation="relu",
              kernel_regularizer=tf.keras.regularizers.l2(0.0001), name="L1"),
        Dense(64, activation="relu",
              kernel_regularizer=tf.keras.regularizers.l2(0.0001), name="L2"),
        Dense(1, activation="sigmoid", name="L3"),
    ], name="Simple_ANN")
    model.compile(loss=tf.keras.losses.BinaryCrossentropy(),
                  optimizer=tf.keras.optimizers.Adam(0.001),
                  metrics=["accuracy"])
    es = EarlyStopping(monitor="val_accuracy", patience=7,
                       restore_best_weights=True)
    model.fit(np.asarray(X_train, dtype=np.float32), y_train,
              validation_data=(np.asarray(X_es, dtype=np.float32), y_es),
              epochs=epochs, callbacks=[es], verbose=0)
    return model


def ann_predict(model, X):
    return model.predict(np.asarray(X, dtype=np.float32), verbose=0).flatten()


def oof_array(dev_idx):
    """Empty OOF probability array aligned to dev_idx order, plus a lookup
    from full-array row position -> position inside dev_idx."""
    pos = {row: i for i, row in enumerate(dev_idx)}
    return np.full(len(dev_idx), np.nan), pos


def fill_oof(oof, pos, val_idx, probs):
    for row, p in zip(val_idx, probs):
        oof[pos[row]] = p
    return oof


def ensure_dirs():
    os.makedirs(path("results"), exist_ok=True)
    os.makedirs(path("figures"), exist_ok=True)
    os.makedirs(path("splits_cv"), exist_ok=True)
