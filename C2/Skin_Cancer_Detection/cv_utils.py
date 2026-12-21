"""Shared helpers used by every final-project script.

Keeping data loading, folds, metrics and model recipes in one file means
every script uses exactly the same data, the same folds and the same models.

Two words used everywhere:
  dev  = the rows we are allowed to train and tune on (~86% of the data)
  test = the held-out rows, used only once at the very end (ensemble.py)
  OOF  = "out-of-fold" prediction: the prediction for a row made by a model
         that did NOT see that row (or that patient) during training.
"""
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # quieter, reproducible TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")                        # save plots to files, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42

# These five columns "leak" the label through missing values: every malignant
# row has them filled in, while 804 benign rows have all five missing.
# "Variant B" of the metadata drops them.
LEAKY_COLS = ["smoke", "gender", "skin_cancer_history", "fitspatrick", "diameter"]


def path(*parts):
    """Build a path inside the project folder, e.g. path("results", "a.csv")."""
    return os.path.join(BASE_DIR, *parts)


def ensure_dirs():
    os.makedirs(path("results"), exist_ok=True)
    os.makedirs(path("figures"), exist_ok=True)
    os.makedirs(path("splits_cv"), exist_ok=True)


# ---------------- data ----------------

def load_data():
    """Return df, X_pix (images, 2298 x 4096), X_meta (metadata), y, groups.

    groups = patient id of each row, so a patient never ends up on both
    sides of a split.
    """
    df = pd.read_csv(path("metadata_cleaned.csv"))
    X_pix = np.load(path("images_greyscale.npy"))
    ids = np.load(path("images_ids.npy"))

    # image row i must belong to metadata row i
    assert np.array_equal(ids, df["img_id"].values.astype(str)), "image order does not match metadata"

    X_meta = df.drop(columns=["img_id", "diagnostic"])
    y = df["diagnostic"].to_numpy()

    # img_id looks like PAT_<patient>_<lesion>_<image>.png -> take <patient>
    groups = df["img_id"].str.split("_").str[1].to_numpy()
    return df, X_pix, X_meta, y, groups


def metadata_B(X_meta):
    """Metadata without the five leaky columns."""
    return X_meta.drop(columns=LEAKY_COLS)


def load_folds():
    """Return test_idx, dev_idx and the 5 folds made by make_folds.py.

    Every index is a row number in the full 2,298-row data.
    folds = [(train_idx, val_idx), ...] (5 pairs).
    """
    data = np.load(path("splits_cv", "folds.npz"))
    folds = []
    for i in range(5):
        folds.append((data[f"fold{i}_train"], data[f"fold{i}_val"]))
    return data["test_idx"], data["dev_idx"], folds


def inner_split(idx, y, groups):
    """Split rows `idx` into a bigger part (~85%) and a small part (~15%), by patient.

    The small part is used for early stopping, so the validation fold is
    never used to decide when to stop training.
    """
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=RANDOM_STATE)
    train_pos, val_pos = next(splitter.split(idx, y[idx], groups[idx]))
    return idx[train_pos], idx[val_pos]


# ---------------- metrics ----------------

def metrics(y, p, thr=0.5):
    """AUC, accuracy, recall, precision and confusion counts at threshold `thr`."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float).flatten()
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    return {
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "recall": recall,
        "precision": precision,
        "fn": int(fn), "fp": int(fp), "tn": int(tn), "tp": int(tp),
    }


def pick_threshold(y, p, target_recall=0.97):
    """Highest threshold that still catches at least `target_recall` of cancers.

    Missing a cancer is much worse than a false alarm, so we lower the
    threshold until recall is high enough, but no lower than needed.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float).flatten()
    n_malignant = (y == 1).sum()

    # try every predicted probability as a threshold, from highest to lowest
    for thr in np.sort(np.unique(p))[::-1]:
        caught = ((p >= thr) & (y == 1)).sum()
        if caught / n_malignant >= target_recall:
            return float(thr)
    return float(p.min())


# ---------------- models ----------------

def train_xgb(X_train, y_train, X_es, y_es):
    """XGBoost with the same settings as xgb.py. (X_es, y_es) is for early stopping."""
    from xgboost import XGBClassifier

    model = XGBClassifier(n_estimators=300, learning_rate=0.1, verbosity=0,
                          random_state=RANDOM_STATE, early_stopping_rounds=50)
    model.fit(X_train, y_train, eval_set=[(X_es, y_es)], verbose=False)
    return model


def train_ann(X_train, y_train, X_es, y_es, epochs=50):
    """The midterm ANN (ANN.py): 128 -> 64 -> 1, with early stopping on (X_es, y_es).

    The same network is used for raw pixels and for PCA scores, so any
    difference in results comes from the input, not the network.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.regularizers import l2

    tf.random.set_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.keras.backend.clear_session()

    model = Sequential([
        Dense(128, activation="relu", kernel_regularizer=l2(0.0001)),
        Dense(64, activation="relu", kernel_regularizer=l2(0.0001)),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy",
                  optimizer=tf.keras.optimizers.Adam(0.001),
                  metrics=["accuracy"])
    early_stop = EarlyStopping(monitor="val_accuracy", patience=7, restore_best_weights=True)
    model.fit(np.asarray(X_train, dtype=np.float32), y_train,
              validation_data=(np.asarray(X_es, dtype=np.float32), y_es),
              epochs=epochs, callbacks=[early_stop], verbose=0)
    return model


def ann_predict(model, X):
    """Probability of malignant for each row."""
    return model.predict(np.asarray(X, dtype=np.float32), verbose=0).flatten()


# ---------------- small file helpers ----------------

def save_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(path("figures", filename), dpi=150)
    plt.close(fig)


def read_best_pca_k():
    """Number of PCA components chosen by pca_downstream.py."""
    with open(path("results", "best_pca_k.txt")) as f:
        return int(f.read().strip())


def read_chosen_ks():
    """Number of k-means clusters chosen by kmeans_analysis.py (pixel_k, meta_k)."""
    values = {}
    with open(path("results", "kmeans_chosen_k.txt")) as f:
        for line in f:
            key, value = line.strip().split("=")
            values[key] = int(value)
    return values["pixel_k"], values["meta_k"]
