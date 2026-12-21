# Skin Cancer Detector

> Course 2 Project · [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction) · XGBoost + Neural Network, fused · Final project: patient-grouped K-fold CV, PCA, K-means, ensemble learning

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit)](https://cancer-c2.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3-189FDD)](https://xgboost.readthedocs.io/)

> ⚠️ **Learning project only, not a medical tool.** See a dermatologist about any lesion you're worried about.

---

## What This Is

A web app that predicts whether a skin lesion is **benign** or **malignant**, using two kinds of information:

1. **Patient details:** age, whether the lesion bleeds, itches, has grown, etc. → scored by an **XGBoost** model
2. **A photo of the lesion** → scored by a **neural network**

The two probabilities are **combined (fused)**. The decision threshold is set low **on purpose, so the system misses as few cancers as possible**.

**Midterm results** (single random split, image-level — see "Final Project Extensions" below for the patient-grouped re-evaluation):

| Model | Input | Test Accuracy | Test AUC | Missed cancers (of 167) |
|---|---|---|---|---|
| XGBoost | Patient metadata | 87.8% | 0.952 | 18 |
| Neural Network | Lesion image | 56.8% | 0.616 | 65 |
| **Fused** | **Both** | **85.5%** | **0.952** | **5** |

The fused model catches **97% of malignant cases** (up from 89%), at the cost of a few more false alarms. For a screening tool, that is the right trade.

**Final project update:** the evaluation was redone with patient-grouped 5-fold
cross-validation, and PCA, K-means and ensemble learning (bagging + stacking)
were tested. The honest headline: the midterm AUC was inflated by patient
leakage and missingness leakage — XGBoost drops from AUC 0.945 (all columns)
to **0.881** once five leaky columns are dropped, PCA lifts the image ANN
from 0.571 to **0.613**, pixel K-means finds no diagnostic clusters
(ARI ≈ 0), and a stacking ensemble reaches **0.887** out-of-fold AUC.
See [Final Project Extensions](#final-project-extensions) below. The live app
still serves the saved midterm fused model and now shows these findings too.

**[→ Try the live app](https://cancer-c2.streamlit.app/)**

---

## How It Works

```
 Patient details ──► XGBoost ──────────► P(malignant) ─┐
                                                       ├─► 0.6 × tree + 0.4 × ANN ──► > 0.3 ? ──► Malignant / Benign
 Lesion photo ──► greyscale 64×64 ──► ANN ──► P(malignant) ─┘
```

### 1. Data
[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1): **2,298** smartphone photos of skin lesions, each with patient metadata. The 6 diagnoses are grouped into 2 classes:

| Class | Diagnoses | Images |
|---|---|---|
| Benign (0) | ACK, SEK, NEV | 1,209 |
| Malignant (1) | MEL (melanoma), BCC, SCC | 1,089 |

### 2. Cleaning ([eda.ipynb](eda.ipynb))
- `"UNK"` → missing value (NaN). XGBoost handles missing values natively.
- True/False → 1/0, gender → 0/1, body region → one-hot (14 columns)
- `diameter_1` and `diameter_2` → a single `diameter` (the larger of the two)
- Dropped ID columns, irrelevant columns (water, sewage, pesticide…) and **`biopsed`**. That column is **data leakage**: a lesion is biopsied *because* a doctor already suspects cancer, so the model would learn a shortcut that doesn't exist in real use.

The most useful features turned out to be the classic warning signs: **bleeding, growth, elevation, pain, change and age**.

### 3. Images ([img_processing.py](img_processing.py))
Each photo → greyscale → resized to 64×64 → scaled to 0–1 → flattened into **4,096 numbers**.

### 4. Train / CV / Test split ([make_splits.py](make_splits.py))
**70% / 15% / 15%** (1,608 / 345 / 345). Images and metadata are split with the **same row indices**, so every image stays matched to its patient's details.
- **Train:** models learn from it
- **CV:** used for every decision (early stopping, fusion weight, threshold)
- **Test:** used **once** at the end, for an honest final score

### 5. Model 1: XGBoost on metadata ([xgb.py](xgb.py))
Gradient-boosted decision trees: up to 300 trees, learning rate 0.1, early stopping after 50 rounds without improvement on CV. Trees suit this data well: they handle missing values, need no feature scaling and pick up feature interactions automatically.

### 6. Model 2: Neural network on images ([ANN.py](ANN.py))
```
Input (4,096) → Dense 128 ReLU → Dense 64 ReLU → Dense 1 Sigmoid
```
Binary cross-entropy, Adam (lr = 0.001), L2 regularisation (0.0001), early stopping. ~533k parameters.

### 7. Fusion ([fusion.py](fusion.py))
**Late fusion:** a weighted average of the two probabilities. The weight and threshold are both chosen on the **CV set**:
1. Try tree weights 0.6 → 1.0 (the tree always gets more weight, since it's the stronger model)
2. For each weight, find the **highest threshold that still catches ≥ 97% of malignant cases**
3. Keep the combination with the **fewest false alarms**

**Chosen: 60% XGBoost + 40% ANN, threshold 0.3.**

**Why 0.3 and not 0.5?** Missing a cancer (a false negative) is far worse than a false alarm (a false positive), so the model is tuned for **high recall**.

---

## Honest Findings

- **The image model is weak** (AUC 0.62, close to random). A dense network on flattened greyscale pixels loses what matters in skin lesions: **shape, borders and colour**. This is exactly the problem CNNs were designed to solve.
- **Most of the fusion gain comes from the lower threshold, not from the images.** The tree on its own at a low threshold does almost as well on CV. The fusion pipeline is built so that a better image model can be swapped in without changing anything else.

## Future Work

- Replace the dense network with a **CNN / transfer learning** (e.g. MobileNet, EfficientNet) on **colour** images with augmentation
- ~~Split by **patient**, not by image~~ — done in the final project (patient-grouped folds)
- ~~Use **k-fold cross-validation**~~ — done in the final project (5 patient-grouped folds)
- ~~Try **stacking** instead of a fixed weighted average~~ — done in the final project (stacking 7 base models)
- Fix the missingness leak at the source: collect the same fields for benign and malignant cases
- Deploy the stacking ensemble in the app (currently evaluated offline only)

---

## Project Structure

```
Skin_Cancer_Detection/
├── app.py                  # Streamlit app: upload photo + enter details → prediction (+ final-project findings)
├── requirements.txt
├── eda.ipynb               # Data exploration & cleaning → metadata_cleaned.csv
├── img_processing.py       # Photos → greyscale 64×64 arrays → images_greyscale.npy
├── make_splits.py          # 70/15/15 train/CV/test split for images + metadata
├── xgb.py                  # Train XGBoost on metadata → models/xgb_model.json
├── ANN.py                  # Train neural network on images → models/ann_model.keras
├── fusion.py               # Choose fusion weight + threshold on CV, evaluate on test
├── cv_utils.py             # Final: shared patient-grouped CV helpers
├── make_folds.py           # Final: patient-grouped dev/test + 5 folds → splits_cv/
├── baseline_cv.py          # Final: K-fold baselines (XGBoost A/B, bagging, logreg, ANN)
├── pca_analysis.py         # Final: PCA on pixels + metadata (scree, eigenlesions)
├── pca_downstream.py       # Final: ANN/logreg on PCA components vs k
├── kmeans_analysis.py      # Final: K-means on pixels + metadata, distance features
├── ensemble.py             # Final: averaging, voting, stacking, one-time test eval
├── splits_cv/              # Final: patient-grouped fold indices (folds.npz)
├── results/                # Final: CV tables, OOF probabilities, final test results
├── figures/                # Final: PCA / K-means / ensemble plots (embedded below)
├── test.ipynb              # Scratch notebook used while experimenting with the ANN
├── metadata.csv            # Raw PAD-UFES-20 metadata
├── metadata_cleaned.csv    # Cleaned metadata
├── models/                 # Saved trained models (loaded by the app)
└── splits/                 # Train/CV/test data, saved probabilities, fusion weight + threshold
```

---

## Quickstart

**Run the app** (the trained models are already included):
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Retrain everything from scratch** (optional):

1. Download the PAD-UFES-20 images into an `images/` folder three levels above this project (see `IMAGES_DIR` in `img_processing.py`)
2. Run, in order:
```bash
python img_processing.py   # images → arrays
python make_splits.py      # train / CV / test split
python xgb.py              # train + save XGBoost
python ANN.py              # train + save neural network
python fusion.py           # choose weight + threshold
```

> The large image arrays (`images_greyscale.npy`, `splits/X_*.npy`) are not in the repo. Steps 1–2 regenerate them.

**Run the final-project pipeline** (needs `images_greyscale.npy` +
`images_ids.npy` in the project folder, from step 1 above):
```bash
python make_folds.py       # patient-grouped dev/test split + 5 folds
python baseline_cv.py      # K-fold baselines incl. bagging
python pca_analysis.py     # PCA exploration + figures
python pca_downstream.py   # downstream models on PCA components
python kmeans_analysis.py  # K-means clusters + distance features
python ensemble.py         # stacking + one-time held-out test evaluation
```
Outputs land in `results/` and `figures/`.

---

---

## Final Project Extensions

The final project adds exactly four topics on top of the midterm project:
**patient-grouped K-fold cross-validation, PCA, K-means, and ensemble
learning**. The midterm sections above are unchanged; everything below is
new. All new code is in new files (`cv_utils.py`, `make_folds.py`,
`baseline_cv.py`, `pca_analysis.py`, `pca_downstream.py`,
`kmeans_analysis.py`, `ensemble.py`), run in that order from the project
folder with `python <script>.py`. The saved midterm models in `models/` are
untouched; the Streamlit app still serves the midterm fused model and now
also displays the final-project findings.

### Method: patient-grouped folds and the missingness leak

1,373 patients produced the 2,298 images, so the midterm random split put
the same patient in train and test. The final evaluation instead holds out
a patient-grouped test set (331 images, 193 patients, 47.4% malignant) and
runs 5-fold `StratifiedGroupKFold` cross-validation on the remaining dev
set (1,967 images, 1,180 patients). No patient appears in two folds or in
both dev and test (asserted in `make_folds.py`). The test set was touched
exactly once, in the last step of `ensemble.py`. Every scaler, imputer, PCA
and K-means is fit on the training part of a fold only, and early stopping
uses an inner patient-grouped split of the training fold, never the
validation fold.

There is a second leak: `smoke`, `gender`, `skin_cancer_history`,
`fitspatrick` and `diameter` are filled in for **every** malignant row, but
all five are missing for 804 of the 1,209 benign rows — missing `diameter`
alone means benign 100% of the time. Results are therefore reported for
**variant A** (all metadata columns) and **variant B** (those five columns
dropped). Variant B is the headline, honest metadata set; everything
downstream of the baseline uses B.

> Note on the image arrays: `images_greyscale.npy` / `images_ids.npy` are
> large and excluded from the delivered zip (see `.gitignore`), as are the
> old `splits/X_*.npy` arrays. They were reconstructed exactly from the old
> midterm splits by reproducing `make_splits.py`'s index splits
> (`train_test_split`, `test_size=0.30` then `0.50`, `random_state=42`) and
> scattering `splits/X_train/X_cv/X_test.npy` back to their original row
> positions. The reconstruction was verified before use: reconstructed
> labels and `X_tab_*.csv` rows match `metadata_cleaned.csv` exactly for
> train/CV/test, giving a (2298, 4096) float32 array in metadata row order
> with matching `images_ids.npy`. On a machine with the original arrays (or
> by re-running `img_processing.py`) no reconstruction is needed.

### K-fold results (5 folds, patient-grouped, threshold 0.5)

| Model | Input | AUC (mean ± std) | Recall (mean ± std) | Accuracy (mean ± std) |
|---|---|---|---|---|
| XGBoost, variant A | metadata, all columns | 0.945 ± 0.019 | 0.915 ± 0.034 | 0.882 ± 0.021 |
| XGBoost, variant B | metadata, leaky columns dropped | 0.881 ± 0.021 | 0.771 ± 0.043 | 0.811 ± 0.019 |
| Random Forest (bagging) | metadata B | 0.851 ± 0.014 | 0.733 ± 0.056 | 0.771 ± 0.015 |
| Logistic regression | metadata B | 0.847 ± 0.011 | 0.728 ± 0.039 | 0.766 ± 0.006 |
| Bagged decision trees | metadata B | 0.840 ± 0.016 | 0.708 ± 0.058 | 0.769 ± 0.026 |
| XGBoost + K-means distances | metadata B + cluster distances | 0.878 ± 0.025 | 0.764 ± 0.047 | 0.806 ± 0.024 |
| ANN, raw pixels | 4,096 greyscale pixels | 0.571 ± 0.020 | 0.338 ± 0.211 | 0.554 ± 0.019 |
| ANN, PCA pixels (k=10) | top 10 principal components | 0.613 ± 0.049 | 0.487 ± 0.118 | 0.590 ± 0.041 |
| Logistic regression, PCA pixels (k=10) | top 10 principal components | 0.595 ± 0.048 | 0.392 ± 0.032 | 0.572 ± 0.030 |

The A-vs-B gap is the missingness leak made visible: dropping the five
leaky columns costs XGBoost about 0.06 AUC (0.945 → 0.881) even under
patient-grouped folds. The midterm headline of 0.952 AUC was therefore
inflated by both patient leakage and missingness leakage. The raw-pixel ANN
is also weaker and far less stable under grouped folds than the single
midterm split suggested (0.571 ± 0.020, and in one fold it predicted every
case benign at threshold 0.5, recall 0.000).

### PCA findings

On pixels, variance is highly concentrated: PC1 alone holds 45.8% and PC2
15.8%; 35 components reach 90% of variance and 151 reach 95%. That
concentration is mostly overall brightness/background, not diagnosis — the
PC1-PC2 scatter shows benign and malignant lesions heavily overlapped.
Downstream, however, PCA genuinely helps the weak image model: the ANN on
the top 10 components (83.5% of variance) reaches 0.613 ± 0.049 AUC versus
0.571 ± 0.020 on raw pixels, and performance *falls* as more components are
added (k=200: 0.540 ± 0.044), because the extra components mostly add noise
for a small training set. Logistic regression on PCA scores peaks at k=10
too (0.595 ± 0.048). PCA is a real improvement for the image branch, but the
branch stays weak in absolute terms.

On metadata, PCA does not help. Variant B needs 17 of its 21 components for
90% of variance, PC1 is dominated by symptom flags (bleed, hurt, itch,
elevation) and age, and logistic regression on the top 5/10/15 PCs
(0.825 / 0.827 / 0.834 AUC) is worse than on the raw standardised metadata
(0.847 ± 0.011). With only ~21 meaningful columns, PCA mostly destroys
interpretability for no gain, so it is not used on metadata downstream.

![PCA pixel scree](figures/pca_pix_scree.png)
![PCA eigenlesions](figures/pca_pix_eigenlesions.png)
![PCA reconstruction](figures/pca_pix_reconstruction.png)
![PCA pixels 2D](figures/pca_pix_2d.png)
![PCA components vs AUC](figures/pca_components_vs_auc.png)
![PCA metadata scree](figures/pca_meta_scree.png)
![PCA metadata 2D](figures/pca_meta_2d.png)
![PCA metadata loadings](figures/pca_meta_loadings.png)

### K-means findings

Pixel clusters (on the top-10 PCA scores) carry essentially **no**
diagnostic signal. Silhouette picks k=2, the two clusters are 47.7% and
47.0% malignant, purity is 0.526, and ARI ≈ 0.000 / NMI ≈ 0.000 against the
labels. The centroid montages confirm the clusters split lesions by
brightness/background appearance, not by malignancy — exactly the honest
outcome expected from unsupervised clustering on greyscale pixels.

Metadata clusters (variant B, imputed + standardised) are more structured
but still weak as diagnosis: silhouette keeps rising to the edge of the
sweep at k=10, purity is 0.622, ARI = 0.021, NMI = 0.036. The profiles show
the clusters are dominated by **body region** (most clusters are a single
region: chest, nose, forearm, neck, hand, face, arm, foot, ear), because
standardised one-hot region columns dominate the distance. Within that, the
nose cluster is the most malignant (82.4%, older patients, more bleeding
and growth) and the forearm cluster the least (25.4%). These read as
region/patient profiles, not as discovered disease subtypes. (Diameter in
the profile table is averaged over recorded values only, so it is not
comparable across clusters given the missingness pattern above.)

As engineered features, K-means distances do **not** help: XGBoost on
metadata B + metadata/pixel centroid distances scores 0.878 ± 0.025 AUC
versus 0.881 ± 0.021 for plain XGBoost B. The cluster structure adds nothing
the trees cannot already find.

![K-means pixel k selection](figures/kmeans_pix_k_selection.png)
![K-means pixel montage](figures/kmeans_pix_montage.png)
![K-means metadata 2D](figures/kmeans_meta_2d.png)
![K-means metadata k selection](figures/kmeans_meta_k_selection.png)

### Ensemble findings

Base-model OOF probabilities show clear diversity structure: metadata
models correlate strongly with each other (0.76–0.95; XGBoost vs
K-means-XGBoost 0.95, random forest vs bagged trees 0.94), while the image
ANNs are almost uncorrelated with the metadata models (0.06–0.20) and only
moderately correlated with each other (0.39). The image models are weak but
genuinely diverse, which is what stacking can exploit.

All strategies below are compared on dev out-of-fold predictions; stacking
is estimated with a second grouped 5-fold layer over the OOF matrix, so the
meta-learner is never judged on rows it trained on.

| Strategy | OOF AUC | Fold AUC (mean ± std) | FN / FP at recall-0.97 threshold |
|---|---|---|---|
| Best single (XGBoost B) | 0.877 | 0.881 ± 0.021 | 27 / 739 |
| Simple average (all 7) | 0.883 | 0.887 ± 0.019 | 27 / 604 |
| Weighted tabular + image (best weight 0.95 on XGBoost) | 0.877 | 0.882 ± 0.021 | 27 / 734 |
| Soft voting (metadata only) | 0.882 | 0.884 ± 0.017 | 26 / 623 |
| Stacking, metadata only (3 models) | 0.886 | 0.890 ± 0.021 | 27 / 650 |
| Stacking, no pixel models (5 tabular models) | 0.887 | 0.891 ± 0.022 | 27 / 638 |
| **Stacking, all 7 models** | **0.887** | **0.891 ± 0.023** | **27 / 610** |

Stacking all seven models is the best strategy, but only just: 0.887 OOF
AUC versus 0.887 without the pixel models and 0.886 for metadata-only
stacking. The meta-learner trusts XGBoost B most (coefficient +2.47),
then logistic regression (+2.25), the PCA ANN (+1.38) and K-means XGBoost
(+1.34), while giving the random forest (−0.19), raw ANN (−0.29) and bagged
trees (+0.03) almost no weight — they are redundant given the others. The
practical gain over the best single model is mostly at the screening
threshold: at 97% recall the ensemble needs 610 false alarms on dev versus
739 for XGBoost B alone. The midterm-style weighted fusion, by contrast,
learns to put 95% weight on the tabular model and gains nothing.

![Ensemble OOF correlations](figures/ensemble_oof_corr.png)
![Ensemble comparison](figures/ensemble_comparison.png)

### Final test-set evaluation (held-out patients, touched once)

The final ensemble (stacking, all 7 base models) and its threshold (0.114,
chosen on dev OOF predictions for recall ≥ 0.97) were fixed before the test
set was predicted once. Base models were refit on all of dev; the
meta-learner was refit on the full OOF matrix.

| Model | Threshold | AUC | Accuracy | Recall | Missed cancers (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|
| Best single (XGBoost B) | 0.500 | 0.930 | 0.861 | 0.822 | 28 | 18 |
| Best single (XGBoost B) | 0.069 (dev recall-0.97) | 0.930 | 0.665 | 0.981 | 3 | 108 |
| Final ensemble (stacking) | 0.500 | 0.944 | 0.876 | 0.860 | 22 | 19 |
| Final ensemble (stacking) | 0.114 (dev recall-0.97) | 0.944 | 0.707 | 0.975 | 4 | 93 |

Confusion matrices at the recall-0.97 thresholds: ensemble
[[TN, FP], [FN, TP]] = [[81, 93], [4, 153]]; best single
[[66, 108], [3, 154]]. The ensemble beats the best single model on test AUC
(0.944 vs 0.930) and, at a similar missed-cancer count (4 vs 3 of 157),
produces fewer false alarms (93 vs 108). Test AUCs are higher than dev CV
AUCs for both models, which most likely means this particular held-out
patient group is somewhat easier; the dev K-fold numbers are the more
reliable estimate of generalisation. No tuning was done after seeing these
numbers, and the app still serves the midterm models.

### Honest findings (final project)

- **The midterm numbers were inflated.** Patient leakage plus the
  missingness leak (missing `diameter` ⇒ benign) flattered the metadata
  model. Honest patient-grouped, variant-B XGBoost is 0.881 ± 0.021 AUC,
  not 0.952.
- **The image branch is still weak.** PCA helps it (0.571 → 0.613 AUC at
  k=10) and stacking gives the PCA ANN real weight, but greyscale flattened
  pixels lose colour, shape and borders. Nothing in the final-project scope
  fixes that.
- **K-means found appearance and body region, not disease.** Pixel clusters
  have ARI ≈ 0 against diagnosis; metadata clusters are mostly single body
  regions. K-means distance features did not improve XGBoost
  (0.878 vs 0.881 AUC).
- **PCA on metadata does not help** (logistic regression 0.847 raw vs
  ≤0.834 on PCs) and only costs interpretability.
- **Ensembling helps modestly and honestly.** Stacking gains ~0.01 AUC over
  the best single model on dev and cuts false alarms at 97% recall from 739
  to 610; the bagging models (random forest, bagged trees) are individually
  decent but largely redundant inside the stack.
- **97% recall is expensive.** On dev it means flagging roughly a third of
  benign lesions as false alarms. That is the screening trade-off the
  midterm threshold already implied, now measured properly.


## Course 2 Concepts Used

| Concept | Where |
|---|---|
| Neural networks in TensorFlow (Dense, ReLU, sigmoid, Adam) | `ANN.py` |
| Train / cross-validation / test sets | `make_splits.py` |
| Bias vs variance, regularisation, early stopping | `ANN.py`, `xgb.py` |
| Decision trees, tree ensembles, XGBoost | `xgb.py` |
| Precision / recall trade-off, choosing a threshold | `fusion.py` |
| Patient-grouped K-fold cross-validation, OOF predictions | `make_folds.py`, `baseline_cv.py`, `cv_utils.py` |
| PCA (pixels and metadata), scree / eigenlesions / reconstruction | `pca_analysis.py`, `pca_downstream.py` |
| K-means clustering, elbow / silhouette, purity / ARI / NMI | `kmeans_analysis.py` |
| Ensemble learning: bagging (random forest, bagged trees), boosting (XGBoost), soft voting, stacking | `ensemble.py` |
