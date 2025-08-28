import io, os, joblib, numpy as np, pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

st.set_page_config(page_title="ML Playground Pro", page_icon="🤖", layout="wide")

# ---- Header ----
col_logo, col_title, col_space = st.columns([0.12, 0.7, 0.18])
with col_title:
    st.title("🤖 ML Playground Pro")
    st.caption("Refresh UI · Safer deploy · Quick experiments")

# ---- Sidebar: Data + Model Controls ----
with st.sidebar:
    st.header("Dataset")
    data_choice = st.radio("Source", ["Built-in Iris", "Upload CSV"], index=0, horizontal=True)
    uploaded = None
    if data_choice == "Upload CSV":
        uploaded = st.file_uploader("Upload CSV (must include target column)", type=["csv"])
        auto_target = st.checkbox("Auto-detect target column", value=True)
        manual_target = None
    else:
        auto_target = True
        manual_target = None

    st.divider()
    st.header("Model")
    model_choice = st.selectbox("Algorithm", ["RandomForest", "LogisticRegression", "SVM (RBF)"], index=0)
    standardize = st.toggle("Standardize features (LR/SVM)", value=True, help="Ignored for RandomForest")
    class_weight_opt = st.toggle("Balance classes", value=False, help="Use class_weight='balanced' where supported")
    test_size = st.slider("Validation split", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random seed", value=42, step=1)

    st.divider()
    st.header("Train / Load")
    train_btn = st.button("Train / Retrain", use_container_width=True)
    st.caption("Or load a previously exported model:")
    model_file = st.file_uploader("Upload model bundle (.pkl)", type=["pkl"], key="model_uploader")

@st.cache_data(show_spinner=False)
def load_iris():
    from sklearn.datasets import load_iris as _load_iris
    data = _load_iris(as_frame=True)
    return data

@st.cache_data(show_spinner=False)
def read_csv(file):
    return pd.read_csv(file)

def ensure_numeric_with_encoders(df, exclude_cols):
    clean = df.copy()
    encoders = {}
    for col in clean.columns:
        if col in exclude_cols:
            continue
        if not pd.api.types.is_numeric_dtype(clean[col]):
            le = LabelEncoder()
            clean[col] = le.fit_transform(clean[col].astype(str))
            encoders[col] = le
    return clean, encoders

def build_model(name, class_weight=None):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight=class_weight)
    elif name == "LogisticRegression":
        return LogisticRegression(max_iter=500, class_weight=class_weight)
    else:
        return SVC(probability=True, class_weight=class_weight)

def safe_get_problem_type(y, df_len):
    try:
        nunique = pd.Series(y).nunique()
        return "classification" if nunique <= max(10, int(0.05*df_len)) else "regression"
    except Exception:
        return "classification"

# ==== DATASET LOADING ====
if data_choice == "Built-in Iris":
    iris = load_iris()
    df_raw = iris.frame.copy()
    df_raw["target"] = iris.target
    target_col = "target"
    target_names = list(iris.target_names)
else:
    if uploaded is None:
        st.info("Upload a CSV to continue.", icon="📄")
        st.stop()
    df_raw = read_csv(uploaded)
    st.write("First 5 rows:", df_raw.head())
    if auto_target:
        # Heuristic: prefer a column literally named 'target' or the last column
        if "target" in df_raw.columns:
            target_col = "target"
        else:
            target_col = df_raw.columns[-1]
        st.success(f"Detected target column: {target_col}")
    else:
        manual_target = st.selectbox("Pick target column", options=list(df_raw.columns))
        if not manual_target:
            st.stop()
        target_col = manual_target
    target_names = None

# ==== PREPROCESSING ====
if target_col not in df_raw.columns:
    st.error("Target column not found in data.")
    st.stop()

df_clean, encoders = ensure_numeric_with_encoders(df_raw, exclude_cols=[])
feature_names_all = [c for c in df_clean.columns if c != target_col]
problem_type = safe_get_problem_type(df_clean[target_col], len(df_clean))
if problem_type != "classification":
    st.warning("Detected possible regression target; this app focuses on classification metrics. Proceeding as classification.", icon="⚠️")

X_all = df_clean[feature_names_all]
y_all = df_clean[target_col]

# ensure y numeric/categorical encodable
if not (pd.api.types.is_integer_dtype(y_all) or pd.api.types.is_bool_dtype(y_all) or pd.api.types.is_categorical_dtype(y_all)):
    try:
        y_all = y_all.astype(int)
    except Exception:
        st.error("Target must be categorical or integer-encodable.")
        st.stop()

# stratify check (≥2 samples per class)
can_stratify = True
try:
    if pd.Series(y_all).value_counts().min() < 2:
        can_stratify = False
except Exception:
    can_stratify = False

split_kwargs = dict(test_size=test_size, random_state=random_state)
if can_stratify:
    split_kwargs["stratify"] = y_all
else:
    st.warning("Not enough samples per class for stratified split. Using random split.", icon="⚠️")

X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, **split_kwargs)

scaler = None
if model_choice in ["LogisticRegression", "SVM (RBF)"] and standardize:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

class_weight = "balanced" if class_weight_opt else None
model_loaded = None
loaded_meta = {}

if model_file is not None:
    try:
        bundle = joblib.load(model_file)
        model_loaded = bundle.get("model")
        loaded_meta = {
            "feature_names": bundle.get("feature_names"),
            "target_names": bundle.get("target_names"),
            "encoders": bundle.get("encoders"),
            "scaler": bundle.get("scaler"),
        }
        st.success("Loaded pre-trained model from file.")
    except Exception as e:
        st.error(f"Failed to load model: {e}")

if train_btn or model_loaded is None:
    model = build_model(model_choice, class_weight=class_weight)
    model.fit(X_train, y_train)
    st.toast("Model trained!", icon="✅")
else:
    model = model_loaded
    st.info("Using loaded pre-trained model.")

# ==== EVALUATION ====
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)

# Top metrics ribbon
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{acc:.3f}")
m2.metric("Precision (weighted)", f"{prec:.3f}")
m3.metric("Recall (weighted)", f"{rec:.3f}")
m4.metric("F1 (weighted)", f"{f1:.3f}")

# Tabs: Insights / Predict / Export
tab_insights, tab_predict, tab_export = st.tabs(["📊 Insights", "🔮 Predict", "💾 Export"])

with tab_insights:
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(ax=ax_cm)
    st.pyplot(fig_cm, use_container_width=True)

    if hasattr(model, "feature_importances_"):
        st.subheader("Feature Importances")
        imp = pd.Series(model.feature_importances_, index=[c for c in feature_names_all]).sort_values(ascending=False)
        st.bar_chart(imp)

with tab_predict:
    st.write("Provide feature values for a single prediction.")
    # Build UI inputs from original df_clean (pre-encoded view is numeric)
    # For categorical columns we kept encoders dict
    user_vals = []
    for feat in feature_names_all:
        col = df_raw[feat] if feat in df_raw.columns else df_clean[feat]
        if feat in encoders:
            opts = list(encoders[feat].classes_)
            choice = st.selectbox(f"{feat}", options=opts, index=0)
            # map to encoded
            user_vals.append(encoders[feat].transform([choice]))
        else:
            default_val = float(pd.to_numeric(col, errors="coerce").dropna().mean()) if pd.api.types.is_numeric_dtype(col) else 0.0
            val = st.number_input(f"{feat}", value=float(default_val))
            user_vals.append(val)

    if st.button("Predict", use_container_width=True):
        arr = np.array(user_vals, dtype=float).reshape(1, -1)
        if scaler is not None and model_choice in ["LogisticRegression", "SVM (RBF)"] and standardize:
            arr = scaler.transform(arr)
        try:
            proba = model.predict_proba(arr) if hasattr(model, "predict_proba") else None
            pred = model.predict(arr)
            st.success(f"Prediction: {pred}")
            if proba is not None:
                st.write("Class probabilities:")
                st.dataframe(pd.DataFrame([proba], columns=[str(c) for c in getattr(model, "classes_", [])]))
        except Exception as e:
            st.error(f"Prediction failed: {e}")

with tab_export:
    st.write("Export and reuse the trained model safely.")
    save_name = st.text_input("File name", value="model_bundle.pkl")
    if st.button("Export model", use_container_width=True):
        bytes_io = io.BytesIO()
        bundle = {
            "model": model,
            "feature_names": feature_names_all,
            "target_names": target_names,
            "encoders": encoders,
            "scaler": scaler,
        }
        joblib.dump(bundle, bytes_io)
        st.download_button("Download model", data=bytes_io.getvalue(), file_name=save_name, mime="application/octet-stream", use_container_width=True)
