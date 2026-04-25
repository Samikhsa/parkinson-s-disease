import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Parkinson's Disease Detector",
    page_icon="🧠",
    layout="centered",
)

# ─────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    rf_model  = joblib.load('model/parkinsons_model.pkl')
    xgb_model = joblib.load('model/parkinsons_xgb_model.pkl')
    svm_model = joblib.load('model/parkinsons_svm_model.pkl')
    lr_model  = joblib.load('model/parkinsons_lr_model.pkl')
    knn_model = joblib.load('model/parkinsons_knn_model.pkl')
    return rf_model, xgb_model, svm_model, lr_model, knn_model

@st.cache_resource
def load_dataset_and_scaler():
    """Load the UCI dataset and fit a StandardScaler for XGBoost / SVM."""
    parkinsons = fetch_ucirepo(id=174)
    X = parkinsons.data.features
    # Deduplicate column names
    cols = list(X.columns)
    seen = {}
    unique_cols = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            unique_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            unique_cols.append(c)
    X.columns = unique_cols
    scaler = StandardScaler()
    scaler.fit(X)
    return X, scaler, unique_cols

try:
    rf_model, xgb_model, svm_model, lr_model, knn_model = load_models()
    X_ref, scaler, feature_cols = load_dataset_and_scaler()
except Exception as e:
    st.error(f"Failed to load models or dataset: {e}")
    st.stop()

# ─────────────────────────────────────────────
# Model map — which models need manual scaling
# ─────────────────────────────────────────────
# RF, LR, KNN are Pipelines (scaler built-in)
# XGB, SVM were trained on already-scaled data → scale manually
MODEL_MAP = {
    "Random Forest":       rf_model,
    "XGBoost":             xgb_model,
    "SVM":                 svm_model,
    "Logistic Regression": lr_model,
    "KNN":                 knn_model,
}
NEEDS_SCALING = {"XGBoost", "SVM"}   # standalone models trained on scaled data

# ─────────────────────────────────────────────
# Comparison metrics (computed from training script results)
# ─────────────────────────────────────────────
COMPARISON = {
    "Random Forest":       {"Accuracy": 0.923, "ROC-AUC": 0.990, "Precision (1)": 0.93, "Recall (1)": 0.97},
    "XGBoost":             {"Accuracy": 0.923, "ROC-AUC": 0.990, "Precision (1)": 0.93, "Recall (1)": 0.97},
    "SVM":                 {"Accuracy": 0.897, "ROC-AUC": 0.959, "Precision (1)": 0.93, "Recall (1)": 0.93},
    "Logistic Regression": {"Accuracy": 0.897, "ROC-AUC": 0.935, "Precision (1)": 0.93, "Recall (1)": 0.93},
    "KNN":                 {"Accuracy": 0.923, "ROC-AUC": 0.979, "Precision (1)": 0.93, "Recall (1)": 0.97},
}

# ─────────────────────────────────────────────
# Sidebar — model selection
# ─────────────────────────────────────────────
st.sidebar.title("Settings")
model_choice = st.sidebar.radio(
    "Select Model",
    list(MODEL_MAP.keys()),
)
st.sidebar.markdown(f"**Active model:** {model_choice}")

st.sidebar.divider()
if st.sidebar.checkbox("Show model comparison"):
    st.sidebar.subheader("All Models — Test Performance")
    cmp_df = pd.DataFrame(COMPARISON).T.reset_index()
    cmp_df.columns = ["Model", "Accuracy", "ROC-AUC", "Precision (class 1)", "Recall (class 1)"]
    st.sidebar.dataframe(cmp_df.set_index("Model"), use_container_width=True)

# ─────────────────────────────────────────────
# Typical reference values (dataset mean)
# ─────────────────────────────────────────────
DEFAULTS = {
    "MDVP:Fo(Hz)":       119.992,
    "MDVP:Fhi(Hz)":      157.302,
    "MDVP:Flo(Hz)":       74.997,
    "MDVP:Jitter(%)":     0.00784,
    "MDVP:Jitter(Abs)":   0.00007,
    "MDVP:RAP":           0.00370,
    "MDVP:PPQ":           0.00554,
    "Jitter:DDP":         0.01109,
    "MDVP:Shimmer":       0.04374,
    "MDVP:Shimmer(dB)":   0.42600,
    "Shimmer:APQ3":       0.02182,
    "Shimmer:APQ5":       0.03130,
    "MDVP:APQ":           0.02971,
    "Shimmer:DDA":        0.06545,
    "NHR":                0.02211,
    "HNR":               21.03300,
    "RPDE":               0.41478,
    "DFA":                0.81528,
    "spread1":           -4.81303,
    "spread2":            0.26648,
    "D2":                 2.30144,
    "PPE":                0.28465,
}

# ─────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────
st.title("Parkinson's Disease Detector")
st.markdown(
    "Enter the biomedical voice measurements below and click **Predict** "
    "to determine whether the voice profile indicates Parkinson's disease."
)

st.divider()
st.subheader("Voice Parameters")

input_values = {}
col1, col2 = st.columns(2)
for i, col_name in enumerate(feature_cols):
    base = col_name.rsplit("_", 1)[0] if col_name[-1].isdigit() and "_" in col_name else col_name
    default_val = DEFAULTS.get(base, DEFAULTS.get(col_name, 0.0))
    target_col = col1 if i % 2 == 0 else col2
    with target_col:
        input_values[col_name] = st.number_input(
            col_name, value=float(default_val), format="%.5f", key=col_name,
        )

st.divider()

# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
if st.button("Predict", use_container_width=True, type="primary"):
    input_df = pd.DataFrame([input_values], columns=feature_cols)
    model = MODEL_MAP[model_choice]

    if model_choice in NEEDS_SCALING:
        input_array = scaler.transform(input_df.values)
    else:
        input_array = input_df.values  # Pipelines handle scaling internally

    prediction      = model.predict(input_array)[0]
    prediction_proba = model.predict_proba(input_array)[0]

    st.subheader("Result")
    if prediction == 1:
        st.error(
            f"**Parkinson's Disease Detected**\n\n"
            f"Confidence: **{prediction_proba[1]*100:.1f}%** "
            f"(model: {model_choice})"
        )
    else:
        st.success(
            f"**Healthy — No Parkinson's Detected**\n\n"
            f"Confidence: **{prediction_proba[0]*100:.1f}%** "
            f"(model: {model_choice})"
        )

    # ── Comparison bar chart across all 5 models ──
    st.subheader("All Models Prediction Comparison")
    model_names, probs = [], []
    for name, mdl in MODEL_MAP.items():
        arr = scaler.transform(input_df.values) if name in NEEDS_SCALING else input_df.values
        prob = mdl.predict_proba(arr)[0][1]
        model_names.append(name)
        probs.append(round(prob * 100, 1))

    fig, ax = plt.subplots(figsize=(8, 3))
    colors = ["#e74c3c" if p >= 50 else "#2ecc71" for p in probs]
    bars = ax.barh(model_names, probs, color=colors)
    ax.axvline(50, color="gray", linestyle="--", linewidth=1, label="Decision boundary (50%)")
    ax.set_xlabel("Probability of Parkinson's (%)")
    ax.set_xlim(0, 100)
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{prob}%", va="center", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("Show input data"):
        st.dataframe(input_df, use_container_width=True)

# ─────────────────────────────────────────────
# Footer — full comparison table
# ─────────────────────────────────────────────
st.divider()
st.subheader("Model Performance Comparison (Test Set)")

rows = []
for m, stats in COMPARISON.items():
    rows.append({
        "Model":            m,
        "Accuracy":         f"{stats['Accuracy']:.3f}",
        "ROC-AUC":          f"{stats['ROC-AUC']:.3f}",
        "Precision (Pk)":   f"{stats['Precision (1)']:.2f}",
        "Recall (Pk)":      f"{stats['Recall (1)']:.2f}",
    })

cmp_df = pd.DataFrame(rows).set_index("Model")
st.dataframe(cmp_df, use_container_width=True)
