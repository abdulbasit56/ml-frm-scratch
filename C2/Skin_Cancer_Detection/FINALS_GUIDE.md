# FINALS_GUIDE.md: instructions for the LLM continuing this project

You are extending a midterm project (skin lesion benign/malignant classifier, PAD-UFES-20) into a final project for a Machine Learning course (Andrew Ng's ML Specialization level). Read this whole file, then [README.md](README.md), then the scripts it references, before writing code.

## 0. Scope (strict)

**Add exactly these four topics, and nothing else:**

1. **K-fold cross-validation** (patient-grouped)
2. **PCA**: on the image pixels and on the metadata
3. **K-means**: on the image pixels and on the metadata
4. **Ensemble learning**

**Do NOT add:** CNNs or transfer learning, genetic algorithms, reinforcement learning, Optuna or any other hyperparameter-search library, calibration, or any other new algorithm. If you think something else would help, mention it in your final message instead of building it.

Use only `numpy`, `pandas`, `scikit-learn`, `xgboost`, `tensorflow.keras` (Dense layers only) and `matplotlib`. Do not modify existing scripts' behaviour. Put all new work in new files.

## 1. Existing project (what is already there)

| File | Role |
|---|---|
| `metadata_cleaned.csv` | 2,298 rows. Columns: `img_id`, 5 sparse clinical columns, symptom flags, `age`, `diameter`, 14 `region_*` one-hot columns, label `diagnostic` (0 benign, 1 malignant). |
| `images_greyscale.npy` | shape (2298, 4096): 64×64 greyscale, scaled 0–1, flattened. **Row order = row order of `metadata_cleaned.csv`.** |
| `images_ids.npy` | image ids for those rows. |
| `make_splits.py` | Old single 70/15/15 random split. Leave it alone. Do not reuse it. |
| `xgb.py` | XGBoost on metadata (300 trees, lr 0.1, early stopping 50). |
| `ANN.py` | Keras: Dense(128, relu, L2 1e-4) → Dense(64, relu, L2 1e-4) → Dense(1, sigmoid); BCE; Adam 0.001; EarlyStopping(monitor val_accuracy, patience 7, restore_best_weights). |
| `fusion.py` | Weighted average `w*tree + (1-w)*ann`; picks the highest threshold with recall ≥ 0.97 and the fewest false positives. |
| `app.py` | Streamlit app that loads `models/xgb_model.json`, `models/ann_model.keras`, and the saved fusion weight and threshold. **Do not break it.** |

Midterm numbers (single split, image-level): XGB AUC 0.952, ANN AUC 0.616, fused AUC 0.952, 5 missed cancers out of 167.

### Two problems you must handle (they are part of the K-fold task)

1. **Patient leakage.** `img_id` looks like `PAT_<patient>_<lesion>_<image>.png`. There are 1,373 patients for 2,298 images, so the old random split puts the same patient in train and test. All splitting must be grouped by patient.
2. **Missingness leaks the label.** Every malignant row has all fields filled in. 804 of 1,209 benign rows have `smoke, gender, skin_cancer_history, fitspatrick, diameter` all missing (and `diameter` missing means benign 100% of the time). XGBoost can exploit "is it missing?". You must report results **with and without** these five columns (see 2.3).

## 2. Step 1: patient-grouped K-fold (`cv_utils.py`, `make_folds.py`)

### 2.1 Build the folds once and save them
- Load `metadata_cleaned.csv`; assert `np.load("images_ids.npy")` equals `df.img_id.values` (stop if not).
- `groups = df.img_id.str.split("_").str[1]` (the patient id). `y = df.diagnostic`.
- **Held-out test set:** use `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)`, take the first split's validation indices (~14%) as `test_idx`. The rest is `dev_idx`. **The test set is touched exactly once, in the final step of section 5.**
- **K-fold on dev:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `dev_idx` (using their `y` and `groups`). Save as a list of `(train_idx, val_idx)` pairs holding **row positions into the full 2,298-row arrays**.
- Save everything to `splits_cv/folds.npz` (keys: `test_idx`, `dev_idx`, `fold{i}_train`, `fold{i}_val` for i in 0..4). Do not overwrite the old `splits/` folder.
- Assert: no patient appears in two different folds or in both dev and test. Print class balance per fold.

### 2.2 Helper API in `cv_utils.py`
```python
load_data()          # -> df, X_pix (2298,4096), X_meta (DataFrame, no img_id/diagnostic), y, groups
load_folds()         # -> test_idx, dev_idx, folds (list of 5 (train_idx, val_idx))
metrics(y, p, thr=0.5)  # -> dict: auc, accuracy, recall, precision, fn, fp
pick_threshold(y, p, target_recall=0.97)  # highest threshold with recall >= target, mirroring fusion.py logic
```

### 2.3 Baseline re-evaluation with K-fold (`baseline_cv.py`)
For each of the 5 folds, train and evaluate on the validation fold:
- XGBoost on metadata (same hyperparameters as `xgb.py`; for early stopping, carve a patient-grouped 15% inner split out of the *training* part of the fold. Never early-stop on the validation fold).
- The raw-pixel ANN (same architecture and training recipe as `ANN.py`; early stopping on an inner split as above).

Do this for **two metadata variants**: (A) all columns; (B) with `smoke, gender, skin_cancer_history, fitspatrick, diameter` dropped.
Output `results/baseline_cv.csv` (rows = model × variant × fold) and print mean ± std of AUC and recall. **Collect out-of-fold (OOF) probabilities** for every sample in `dev_idx` and save them as `results/oof_xgb_A.npy`, `oof_xgb_B.npy`, `oof_ann_raw.npy` (length = len(dev_idx), aligned to `dev_idx` order).

Everything downstream should use variant B as the headline metadata set (it is the honest one), with A reported alongside for comparison.

## 3. Step 2: PCA (`pca_analysis.py`)

**Leakage rule for everything in this guide: every scaler, imputer, PCA and k-means is `.fit` on the training portion of a fold only, then `.transform`ed on the validation part. For plots/analysis scripts that are not evaluating a model, fitting on `dev_idx` only is fine. Never fit on `test_idx`.**

### 3.1 PCA on image pixels
1. `PCA(n_components=None)` fit on `X_pix[dev_idx]` (centering is automatic; pixels are already 0–1, no scaling).
2. Plots saved to `figures/`:
   - `pca_pix_scree.png`: explained variance ratio and cumulative explained variance (mark 90% and 95%).
   - `pca_pix_eigenlesions.png`: top 10 components reshaped to 64×64 as a grid (`imshow`, grey).
   - `pca_pix_reconstruction.png`: 4 random lesions reconstructed with k = 10, 50, 100, 200 components next to the original.
   - `pca_pix_2d.png`: PC1 vs PC2 scatter coloured by `diagnostic`.
3. Print: components needed for 90% and 95% variance.
4. **Downstream use (`pca_downstream.py`):** in each of the 5 folds, fit PCA on the training part, with `n_components` in **[10, 25, 50, 100, 200]**. Train the ANN (same architecture as raw ANN but input = PCA scores, standardised with a `StandardScaler` fit on training scores) and a `LogisticRegression`. Output `results/pca_downstream.csv` (mean ± std AUC per n_components and model) plus a line plot `figures/pca_components_vs_auc.png` with a horizontal line for the raw-pixel ANN. Pick the best n_components by mean CV AUC and store it in `results/best_pca_k.txt`. Save OOF probabilities for the best setting: `results/oof_ann_pca.npy`, `results/oof_logreg_pca.npy`.
5. Expected honest outcome: pixel models stay weak (AUC maybe 0.55–0.70). Report what you actually get. Do not tune until it looks good.

### 3.2 PCA on metadata
1. Use variant B columns (plus a second run with variant A for comparison). Pipeline: `SimpleImputer(strategy="median")` → `StandardScaler` → `PCA`. All fit on `dev_idx`.
2. Plots: scree plot (`pca_meta_scree.png`), PC1 vs PC2 coloured by diagnosis (`pca_meta_2d.png`), and a bar chart of the top-loading features for PC1 and PC2 (`pca_meta_loadings.png`).
3. Short printed interpretation: which original features dominate the first components.
4. Downstream: an optional comparison of `LogisticRegression` on raw standardised metadata vs on the top-k PCs (5-fold, report AUC). Metadata has only ~25 columns, so say honestly if PCA does not help.

## 4. Step 3: K-means (`kmeans_analysis.py`)

### 4.1 K-means on pixels
- Do **not** run it on the raw 4,096 dims. Run it on the PCA scores (best n_components from 3.1, standardised or not, but be consistent) fit on `dev_idx`.
- Sweep k = 2…10 with `KMeans(n_clusters=k, n_init=10, random_state=42)`. Plot inertia (elbow) and mean silhouette score vs k (`kmeans_pix_k_selection.png`). Choose k by silhouette and the elbow, and justify it in one sentence.
- Evaluate clusters against the labels (labels are used for evaluation only, never for fitting): table of cluster size, % malignant, plus purity, Adjusted Rand Index, and Normalised Mutual Information. Save as `results/kmeans_pix_eval.csv`.
- Visual: for each cluster, a montage of the 8 images nearest the centroid (`kmeans_pix_montage.png`; load greyscale from `X_pix`, reshape 64×64).
- Expected honest outcome: clusters probably reflect brightness or background more than diagnosis, so ARI will be near 0. State that if so.

### 4.2 K-means on metadata
- Same pipeline as 3.2 (variant B, impute → standardise), optionally on the top PCA components. Same k sweep, same evaluation table.
- Cluster profile table: mean of each key feature (age, diameter, bleed, grew, elevation, top regions) per cluster, plus % malignant (`results/kmeans_meta_profiles.csv`). Add 2–3 sentences interpreting them as patient/lesion profiles.
- Scatter of clusters in PCA 2D space (`kmeans_meta_2d.png`).

### 4.3 K-means as engineered features (this is what connects it to the ensemble)
Define a function that, given a training set, fits `KMeans` (metadata variant B and pixel-PCA space separately) and returns for any rows: the **distance to each centroid** (k columns each). Inside each CV fold, fit it on the training part only. Then train `XGBoost` on metadata B + these distance columns (`xgb_km`). Report fold-wise AUC vs plain XGBoost B. Save OOF probabilities as `results/oof_xgb_km.npy`.

## 5. Step 4: ensemble learning (`ensemble.py`)

Goal: show how combining the diverse models above beats any single one, and compare ensemble strategies fairly.

### 5.1 Base models (all produce OOF probabilities over `dev_idx` from the same 5 folds)
| Name | Input | Model | OOF file |
|---|---|---|---|
| `xgb_B` | metadata B | XGBoost (boosting) | from 2.3 |
| `rf_B` | metadata B (median-imputed) | `RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42)` (bagging) | new |
| `logreg_B` | metadata B (imputed + scaled) | `LogisticRegression(max_iter=1000)` | new |
| `xgb_km` | metadata B + k-means distances | XGBoost | from 4.3 |
| `ann_raw` | raw pixels | ANN | from 2.3 |
| `ann_pca` | PCA pixels | ANN | from 3.1 |

Also include a `bag_tree_B`: `BaggingClassifier(DecisionTreeClassifier(max_depth=5), n_estimators=100)`, so plain bagging is represented.

### 5.2 Diversity analysis
- Correlation matrix of OOF probabilities across base models (`figures/ensemble_oof_corr.png`, heatmap with `imshow`). Short comment: which models are redundant, which are diverse.

### 5.3 Ensemble strategies (compare all, all evaluated on OOF predictions of `dev_idx`)
1. **Best single model** (baseline).
2. **Simple average** of all base-model probabilities.
3. **Weighted average of tabular + image** (the midterm approach, from `fusion.py`: grid over weights).
4. **Soft voting over the metadata models only** (`xgb_B`, `rf_B`, `logreg_B`).
5. **Stacking:** meta-learner `LogisticRegression` on the matrix of OOF probabilities (columns = base models). Estimate its performance **properly**: run another grouped 5-fold on `dev_idx` over the OOF matrix (train meta-learner on 4 folds of OOF predictions, predict the 5th). Report meta-learner coefficients (which models it trusts).
6. Stacking variants: all models vs metadata-only vs without the weak pixel models. Say which is best and why.

Report for each: AUC, accuracy, recall, FN, FP (mean ± std over the 5 folds where per-fold is possible, plus overall OOF numbers) at threshold 0.5 and at the recall-0.97 threshold. Save `results/ensemble_comparison.csv` and a bar chart `figures/ensemble_comparison.png`.

### 5.4 Final, one-time test-set evaluation (do this last, once)
1. Choose the final ensemble (best stacking variant by OOF AUC) and the threshold via `pick_threshold(y_dev, oof_stack, 0.97)`. Both are decided from dev data only.
2. Refit every base model on **all of `dev_idx`** (including PCA, scaler and k-means fits), refit the meta-learner on the full OOF matrix, then predict `test_idx` **once**.
3. Print and save `results/final_test.csv`: best single model vs final ensemble: AUC, accuracy, recall, FN, FP, with confusion matrices.
4. Do not tune anything after seeing these numbers.

## 6. Deliverables and structure

New files (nothing else is modified except README additions and `requirements.txt` if a new import needs it):
```
cv_utils.py  make_folds.py  baseline_cv.py
pca_analysis.py  pca_downstream.py
kmeans_analysis.py
ensemble.py
splits_cv/folds.npz     results/*.csv|npy|txt     figures/*.png
```
Run order: `make_folds` → `baseline_cv` → `pca_analysis` → `pca_downstream` → `kmeans_analysis` → `ensemble`. Every script must run from the project folder with `python <script>.py`, print its key numbers, and use `random_state=42` / `tf.random.set_seed(42)` throughout. Keep the code style simple and readable, in the same plain style as the existing scripts, with short comments explaining the *why*. Cap the Keras epochs (50) so the whole pipeline runs in a reasonable time on a laptop CPU.

Finally, **add a section to README.md** ("Final Project Extensions") containing: a table of K-fold results (mean ± std) for every model and variant A vs B; the PCA, k-means and ensemble findings in a few sentences each, with the figures embedded; the final test table from 5.4; and an "Honest findings" list that says what did not work (expected: pixel models, plus the missingness leak inflating the midterm numbers). Update the "Course concepts" table with K-fold CV, PCA, K-means and ensemble learning (bagging, boosting, stacking). Leave the midterm sections intact and label them as the midterm results.

## 7. Rules and gotchas
- Report negative results truthfully. If PCA or k-means does not help, say so; do not tweak things until they look good.
- Fit-on-train-only for all preprocessing, in every fold (section 3 rule). Test set once.
- Row positions in `folds.npz` index into the **full** arrays. OOF arrays are aligned to `dev_idx` order. Keep that mapping explicit.
- XGBoost handles NaN natively, but `RandomForest`, `LogisticRegression`, PCA and k-means need imputation (median, fit on train).
- `app.py` and the saved models in `models/` must keep working. If you want the app to use the new ensemble, that is optional and last.
- Windows machine. Use `os.path.join` and relative paths, and avoid shell-specific scripts.
- When finished, send the user a summary: the headline numbers, which findings were negative, and anything you were unsure about.
