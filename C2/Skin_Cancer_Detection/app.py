import os
import sys
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from pathlib import Path
import tensorflow as tf
from xgboost import XGBClassifier

from fusion import fuse

sys.path.insert(0, str(Path(__file__).resolve().parent / "OCR"))
import char_ocr
from streamlit_drawable_canvas import st_canvas


BASE_DIR   = Path(__file__).resolve().parent
IMAGE_SIZE = (64, 64)

# must match the column order the XGBoost model was trained on (splits/X_tab_train.csv)
FEATURE_COLS = ['smoke', 'age', 'gender', 'skin_cancer_history', 'fitspatrick', 'itch', 'grew', 'hurt',
                'changed', 'bleed', 'elevation', 'diameter', 'region_ABDOMEN', 'region_ARM', 'region_BACK',
                'region_CHEST', 'region_EAR', 'region_FACE', 'region_FOOT', 'region_FOREARM', 'region_HAND',
                'region_LIP', 'region_NECK', 'region_NOSE', 'region_SCALP', 'region_THIGH']
REGIONS = [c.replace('region_', '') for c in FEATURE_COLS if c.startswith('region_')]

# "Unknown" -> NaN, XGBoost handles missing values the same way it did in training
YES_NO = {"Unknown": np.nan, "No": 0, "Yes": 1}


st.set_page_config(page_title="Skin Cancer Detector", page_icon="🩺", layout="centered")
st.title("Skin Cancer Detector")
st.caption("XGBoost on patient metadata + ANN on the lesion image, fused into one prediction. "
           "Final project: patient-grouped K-fold, PCA, K-means and ensemble learning (see below).")
st.warning("Learning project only, not a medical tool. See a dermatologist about any lesion you're worried about.")


@st.cache_resource
def get_xgb_model():
    model = XGBClassifier()
    model.load_model(BASE_DIR / "models" / "xgb_model.json")
    return model

@st.cache_resource
def get_ann_model():
    return tf.keras.models.load_model(BASE_DIR / "models" / "ann_model.keras")

@st.cache_resource
def get_fusion_params():
    weight    = float(np.load(BASE_DIR / "splits" / "fusion_weight.npy"))
    threshold = float(np.load(BASE_DIR / "splits" / "fusion_threshold.npy"))
    return weight, threshold


def process_image(uploaded_file):
    # same steps as img_processing.py: greyscale -> 64x64 -> scale to 0-1 -> flatten
    img = Image.open(uploaded_file).convert('L')
    img = img.resize(IMAGE_SIZE)
    to_array_img = np.array(img, dtype=np.float32) / 255.0
    return to_array_img.reshape(1, -1)


def build_tabular_row(inputs, region):
    row = {col: 0 for col in FEATURE_COLS}
    row.update(inputs)
    row[f"region_{region}"] = 1
    return pd.DataFrame([row], columns=FEATURE_COLS)


tab_skin, tab_ocr = st.tabs(["Skin cancer detector", "Character OCR"])

with tab_skin:
    # ── INPUTS ───────────────────────────────────────────────────────────────────
    st.subheader("1. Lesion image")
    uploaded_file = st.file_uploader("Upload a photo of the lesion", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        st.image(uploaded_file, width=250)

    st.subheader("2. Patient details")
    col1, col2 = st.columns(2)
    with col1:
        age         = st.number_input("Age", min_value=1, max_value=110, value=50)
        gender      = st.selectbox("Gender", options=["Unknown", "Female", "Male"])
        fitspatrick = st.selectbox("Fitzpatrick skin type", options=["Unknown", 1, 2, 3, 4, 5, 6])
        region      = st.selectbox("Body region", options=REGIONS, format_func=lambda x: x.title())
        diameter    = st.number_input("Lesion diameter (mm)", min_value=0.0, max_value=100.0, value=None,
                                      step=1.0, placeholder="Type a number, or leave empty if unknown",
                                      help="Click inside the field and type the diameter in mm, "
                                           "then press Enter. Leave it empty if unknown.")
        smoke       = st.selectbox("Smokes", options=list(YES_NO))
        history     = st.selectbox("Previous skin cancer", options=list(YES_NO))
    with col2:
        itch      = st.selectbox("Itches", options=list(YES_NO))
        grew      = st.selectbox("Has grown", options=list(YES_NO))
        hurt      = st.selectbox("Hurts", options=list(YES_NO))
        changed   = st.selectbox("Has changed", options=list(YES_NO))
        bleed     = st.selectbox("Bleeds", options=list(YES_NO))
        elevation = st.selectbox("Raised / elevated", options=list(YES_NO))


    # ── PREDICTION ───────────────────────────────────────────────────────────────
    if st.button("Predict", use_container_width=True):
        if uploaded_file is None:
            st.error("Please upload a lesion image first.")
        else:
            try:
                xgb_model         = get_xgb_model()
                ann_model         = get_ann_model()
                weight, threshold = get_fusion_params()

                inputs = {
                    'smoke':               YES_NO[smoke],
                    'age':                 age,
                    'gender':              {"Unknown": np.nan, "Female": 0, "Male": 1}[gender],
                    'skin_cancer_history': YES_NO[history],
                    'fitspatrick':         np.nan if fitspatrick == "Unknown" else fitspatrick,
                    'itch':                YES_NO[itch],
                    'grew':                YES_NO[grew],
                    'hurt':                YES_NO[hurt],
                    'changed':             YES_NO[changed],
                    'bleed':               YES_NO[bleed],
                    'elevation':           YES_NO[elevation],
                    'diameter':            np.nan if diameter is None else diameter,
                }
                X_tab = build_tabular_row(inputs, region)
                X_img = process_image(uploaded_file)

                tree_prob  = float(xgb_model.predict_proba(X_tab)[0, 1])
                ann_prob   = float(ann_model.predict(X_img, verbose=0).flatten()[0])
                fused_prob = float(fuse(tree_prob, ann_prob, weight))

                m1, m2, m3 = st.columns(3)
                m1.metric("Metadata model", f"{tree_prob:.1%}")
                m2.metric("Image model", f"{ann_prob:.1%}")
                m3.metric("Fused", f"{fused_prob:.1%}")

                if fused_prob > threshold:
                    st.error(f"Flagged as possibly MALIGNANT (fused probability above the {threshold:.0%} threshold).")
                else:
                    st.success(f"Likely BENIGN (fused probability below the {threshold:.0%} threshold).")

                st.caption(f"Fusion: {weight:.0%} metadata model + {1 - weight:.0%} image model. The threshold is set low "
                           f"on purpose so fewer malignant cases are missed, so expect some false alarms.")

            except FileNotFoundError:
                st.error("Saved models not found. Run `xgb.py`, `ANN.py` and then `fusion.py` first.")


    # ── FINAL PROJECT EXTENSIONS ─────────────────────────────────────────────────
    # The prediction above still uses the saved midterm fused model. The final
    # project re-evaluated everything honestly and tested four new topics offline;
    # the stacking ensemble was evaluated but is not the deployed predictor.
    st.divider()
    st.subheader("Final project extensions")
    st.write(
        "For the final project the evaluation was redone with **patient-grouped "
        "5-fold cross-validation** (no patient appears in both train and test), "
        "and **PCA**, **K-means** and **ensemble learning** were tested. "
        "Full details, figures and code are in the README and the new scripts "
        "(`baseline_cv.py`, `pca_analysis.py`, `kmeans_analysis.py`, `ensemble.py`)."
    )

    f1, f2, f3 = st.columns(3)
    f1.metric("XGBoost, honest CV AUC", "0.881", help="Patient-grouped 5-fold, leaky columns dropped. "
              "With all columns it was 0.945 — the gap is missingness leakage in the data.")
    f2.metric("PCA-ANN CV AUC", "0.613", help="Best at 10 principal components, up from 0.571 for the raw-pixel ANN.")
    f3.metric("Stacking ensemble AUC", "0.887", help="Out-of-fold AUC on development patients; 0.944 on the one-time held-out test set.")

    with st.expander("What the final project found"):
        st.markdown(
            "- **The midterm AUC (0.952) was inflated** by patient leakage and by "
            "missingness leakage: every malignant row has all fields filled in, "
            "while 804 of 1,209 benign rows have five fields missing, so missing "
            "values alone predict the label.\n"
            "- **PCA helped the image model a little** (AUC 0.571 → 0.613 at "
            "10 components) but did not help the metadata model.\n"
            "- **K-means found no diagnostic clusters** in the images "
            "(ARI ≈ 0 — clusters track brightness, not diagnosis), and metadata "
            "clusters were mostly body-region profiles. K-means distance "
            "features did not improve XGBoost.\n"
            "- **Stacking** seven base models (including bagging: Random Forest "
            "and bagged trees) beat the best single model out-of-fold "
            "(0.887 vs 0.877) and missed the same number of cancers with far "
            "fewer false alarms at 97% recall.\n"
            "- Catching ~97% of cancers still costs many false alarms — that "
            "trade-off is the honest headline of the project."
        )
        st.caption("The live prediction above uses the original saved midterm models "
                   "(60% XGBoost + 40% ANN, threshold 0.3). The final-project models "
                   "were evaluated offline and are documented in the README.")


# ── CHARACTER OCR TAB ────────────────────────────────────────────────────────
@st.cache_resource
def get_ocr_model():
    return char_ocr.load_model()


def canvas_to_image(rgba):
    """Turn the canvas drawing (RGBA array) into a white-on-black greyscale PIL image.

    Brightness x opacity: white strokes -> white, empty or black background -> black.
    """
    rgba = rgba.astype(np.float32)
    ink = rgba[:, :, :3].mean(axis=2) * (rgba[:, :, 3] / 255.0)
    return Image.fromarray(ink.astype(np.uint8), mode="L")


def show_ocr_result(source):
    """Run the OCR on an uploaded file or a drawn image and show the result."""
    if not char_ocr.model_exists():
        st.error("OCR model not found. Run `python char_ocr.py train` inside the OCR folder first.")
        return
    try:
        best, seen = char_ocr.recognise(source, top_k=3, model=get_ocr_model())
    except ValueError:
        st.info("No character found. Draw or upload a single character first.")
        return

    char, prob = best[0]
    c1, c2 = st.columns(2)
    c1.metric("Predicted character", char)
    c2.metric("Confidence", f"{prob:.1%}")
    st.write("Top guesses: " + ", ".join(f"**{c}** ({p:.1%})" for c, p in best))
    st.caption("Some characters look almost the same when handwritten "
               "(o/O/0, l/I/1, s/S, c/C, x/X), so check the top guesses too.")
    st.image(seen, caption="What the network sees (28x28)", width=140, clamp=True)


with tab_ocr:
    st.subheader("Character OCR")
    st.write("A neural network written from scratch in numpy (no TensorFlow), trained on EMNIST. "
             "It recognises one handwritten character: a digit (0-9), "
             "a capital letter (A-Z) or a small letter (a-z).")

    mode = st.radio("Input", ["Draw on the board", "Upload an image"], horizontal=True, key="ocr_mode")

    if mode == "Draw on the board":
        st.caption("Draw one large character in the middle of the board, then press Recognise. "
                   "Use the bin icon under the board to clear it.")
        brush = st.slider("Brush size", min_value=8, max_value=30, value=18, key="ocr_brush")
        canvas = st_canvas(
            stroke_width=brush,
            stroke_color="#FFFFFF",
            background_color="#000000",
            width=280,
            height=280,
            drawing_mode="freedraw",
            key="ocr_canvas",
        )
        if st.button("Recognise", key="ocr_recognise"):
            if canvas.image_data is None:
                st.info("The board is not ready yet, try again.")
            else:
                show_ocr_result(canvas_to_image(canvas.image_data))

    else:
        ocr_file = st.file_uploader("Upload a character image", type=["png", "jpg", "jpeg"], key="ocr_upload")
        if ocr_file is not None:
            st.image(ocr_file, caption="Uploaded image", width=200)
            show_ocr_result(ocr_file)
