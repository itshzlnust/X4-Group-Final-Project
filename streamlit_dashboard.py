"""
streamlit_dashboard.py
======================
Multi-page Streamlit dashboard for Kelompok X4 – Steel Fault Detection.

Requirements:
    pip install streamlit scikit-learn pandas numpy matplotlib seaborn joblib

Run:
    streamlit run streamlit_dashboard.py

pipeline_artifacts.pkl must exist (run kelompok_x4_hybrid_pipeline.py or Notebook cell 13 first).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import classification_report

import sys

try:
    import kelompok_x4_hybrid_pipeline
    from kelompok_x4_hybrid_pipeline import CNN1DClassifier, CNN1DNet
    sys.modules["__main__"].CNN1DClassifier = CNN1DClassifier
    sys.modules["__main__"].CNN1DNet = CNN1DNet
except (ImportError, AttributeError):
    CNN1DClassifier = None
    CNN1DNet = None

warnings.filterwarnings("ignore")

# Page config – MUST be first Streamlit call
st.set_page_config(
    page_title="Steel Fault AI – Kelompok X4",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – steelblue / industrial palette
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1A365D 0%, #2B6CB0 100%);
        color: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
    }
    .eda-hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 18%, rgba(96, 165, 250, 0.32), transparent 28%),
            linear-gradient(128deg, #10243e 0%, #174a75 55%, #256da2 100%);
        border: 1px solid rgba(191, 219, 254, 0.24);
        border-radius: 18px;
        padding: 1.45rem 1.75rem;
        margin: 0.15rem 0 1.1rem;
        box-shadow: 0 12px 30px rgba(15, 43, 70, 0.2);
    }
    .eda-hero:after {
        content: "";
        position: absolute;
        width: 210px;
        height: 210px;
        right: -70px;
        top: -105px;
        border: 1px solid rgba(219, 234, 254, 0.25);
        border-radius: 50%;
        box-shadow: 0 0 0 24px rgba(219, 234, 254, 0.035),
                    0 0 0 48px rgba(219, 234, 254, 0.025);
    }
    .eda-hero-kicker {
        color: #bfdbfe;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .eda-hero h1 {
        color: #f8fafc !important;
        font-size: clamp(1.55rem, 3vw, 2.2rem);
        line-height: 1.15;
        margin: 0;
    }
    .eda-hero p {
        color: #dbeafe;
        font-size: 0.98rem;
        margin: 0.55rem 0 0;
        max-width: 760px;
    }
    .info-box {
        background-color: var(--secondary-background-color, rgba(44, 82, 130, 0.15));
        border: 1px solid rgba(70, 130, 180, 0.35);
        border-left: 5px solid #3B82F6;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin: 0.8rem 0;
        color: var(--text-color, inherit);
        line-height: 1.75;
    }
    .info-box b, .info-box strong {
        color: #60A5FA;
    }
    .priority-accept  {
        background: rgba(46, 204, 113, 0.18);
        border-left: 4px solid #2ECC71;
        color: #2ECC71;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
    }
    .priority-monitor {
        background: rgba(243, 156, 18, 0.18);
        border-left: 4px solid #F1C40F;
        color: #F1C40F;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
    }
    .priority-rework  {
        background: rgba(230, 126, 34, 0.18);
        border-left: 4px solid #E67E22;
        color: #E67E22;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
    }
    .priority-reject  {
        background: rgba(231, 76, 60, 0.18);
        border-left: 4px solid #E74C3C;
        color: #E74C3C;
        padding: 6px 14px;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALL_FEATURES: List[str] = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum",
    "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
    "Length_of_Conveyer", "TypeOfSteel_A300", "TypeOfSteel_A400",
    "Steel_Plate_Thickness", "Edges_Index", "Empty_Index", "Square_Index",
    "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index",
    "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
]
TARGET_CLASSES: List[str] = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
ARTIFACT_FILE  = "pipeline_artifacts.pkl"
DATA_DIR       = Path("data")

# Feature input defaults for real-time prediction
FEAT_CFG: Dict[str, Dict] = {
    "X_Minimum":             {"min": 0.0,  "max": 1700.0,   "default": 50.0,     "step": 1.0},
    "X_Maximum":             {"min": 0.0,  "max": 1700.0,   "default": 100.0,    "step": 1.0},
    "Y_Minimum":             {"min": 0.0,  "max": 7000000.0,"default": 270000.0, "step": 100.0},
    "Y_Maximum":             {"min": 0.0,  "max": 7000000.0,"default": 271000.0, "step": 100.0},
    "Pixels_Areas":          {"min": 0.0,  "max": 150000.0, "default": 500.0,    "step": 10.0},
    "X_Perimeter":           {"min": 0.0,  "max": 1000.0,   "default": 50.0,     "step": 1.0},
    "Y_Perimeter":           {"min": 0.0,  "max": 1000.0,   "default": 50.0,     "step": 1.0},
    "Sum_of_Luminosity":     {"min": 0.0,  "max": 2.5e7,    "default": 100000.0, "step": 1000.0},
    "Minimum_of_Luminosity": {"min": 0.0,  "max": 255.0,    "default": 76.0,     "step": 1.0},
    "Maximum_of_Luminosity": {"min": 0.0,  "max": 255.0,    "default": 150.0,    "step": 1.0},
    "Length_of_Conveyer":    {"min": 0.0,  "max": 1700.0,   "default": 1200.0,   "step": 10.0},
    "TypeOfSteel_A300":      {"min": 0.0,  "max": 1.0,      "default": 1.0,      "step": 1.0},
    "TypeOfSteel_A400":      {"min": 0.0,  "max": 1.0,      "default": 0.0,      "step": 1.0},
    "Steel_Plate_Thickness": {"min": 0.0,  "max": 300.0,    "default": 80.0,     "step": 5.0},
    "Edges_Index":           {"min": 0.0,  "max": 1.0,      "default": 0.5,      "step": 0.01},
    "Empty_Index":           {"min": 0.0,  "max": 1.0,      "default": 0.35,     "step": 0.01},
    "Square_Index":          {"min": 0.0,  "max": 1.0,      "default": 0.2,      "step": 0.01},
    "Outside_X_Index":       {"min": 0.0,  "max": 1.0,      "default": 0.005,    "step": 0.001},
    "Edges_X_Index":         {"min": 0.0,  "max": 1.0,      "default": 0.47,     "step": 0.01},
    "Edges_Y_Index":         {"min": 0.0,  "max": 1.0,      "default": 0.95,     "step": 0.01},
    "Outside_Global_Index":  {"min": 0.0,  "max": 1.0,      "default": 1.0,      "step": 0.01},
    "LogOfAreas":            {"min": 0.0,  "max": 10.0,     "default": 2.43,     "step": 0.01},
    "Log_X_Index":           {"min": 0.0,  "max": 5.0,      "default": 0.9,      "step": 0.01},
    "Log_Y_Index":           {"min": 0.0,  "max": 5.0,      "default": 1.6,      "step": 0.01},
    "Orientation_Index":     {"min": -1.0, "max": 1.0,      "default": 0.82,     "step": 0.01},
    "Luminosity_Index":      {"min": -1.0, "max": 0.0,      "default": -0.29,    "step": 0.01},
    "SigmoidOfAreas":        {"min": 0.0,  "max": 1.0,      "default": 0.58,     "step": 0.01},
}

# ---------------------------------------------------------------------------
# Data + artifact loaders (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model dan artefak …")
def load_artifacts() -> Optional[Dict[str, Any]]:
    if not os.path.exists(ARTIFACT_FILE):
        return None
    return joblib.load(ARTIFACT_FILE)


@st.cache_data(show_spinner="Memuat dataset dari file lokal …")
def load_raw_data() -> pd.DataFrame:
    all_col_names = ALL_FEATURES + TARGET_CLASSES
    df = pd.read_csv(DATA_DIR / "Faults.NNA", sep=r"\s+", header=None, names=all_col_names)
    return df


# ---------------------------------------------------------------------------
# Fuzzy helper (inline – no dependency on pipeline module)
# ---------------------------------------------------------------------------
SEVERITY_MAP: Dict[str, float] = {
    "Stains": 0.35, "Dirtiness": 0.40, "Other_Faults": 0.55,
    "Bumps": 0.70,  "Pastry": 0.75,    "Z_Scratch": 0.88, "K_Scatch": 0.95,
}

def _trapmf(x, a, b, c, d):
    eps = 1e-9
    if x <= a or x >= d: return 0.0
    if b <= x <= c:      return 1.0
    if a < x < b:        return (x - a) / max(b - a, eps)
    return (d - x) / max(d - c, eps)

def _trimf(x, a, b, c):
    eps = 1e-9
    if x <= a or x >= c: return 0.0
    if x <= b: return (x - a) / max(b - a, eps)
    return (c - x) / max(c - b, eps)

def fuzzy_decision(pred_cls: str, conf: float, norm_area: float):
    crit      = SEVERITY_MAP.get(pred_cls, 0.55)
    prob_low  = _trapmf(conf, 0.0, 0.0, 0.35, 0.55)
    prob_high = _trapmf(conf, 0.70, 0.85, 1.0, 1.0)
    area_sm   = _trapmf(norm_area, 0.0, 0.0, 0.25, 0.45)
    area_lg   = _trapmf(norm_area, 0.65, 0.80, 1.0, 1.0)
    r_accept  = min(prob_low, area_sm) * (1.0 - 0.5 * crit)
    r_reject  = min(prob_high, area_lg) * (0.6 + 0.4 * crit)
    risk = 0.40 * conf + 0.30 * norm_area + 0.30 * crit
    if r_reject > 0.5:                   risk = max(risk, 0.82)
    elif r_accept > 0.5 and crit < 0.45: risk = min(risk, 0.25)
    if   risk < 0.30: decision = "Accept"
    elif risk < 0.55: decision = "Monitor"
    elif risk < 0.78: decision = "Rework"
    else:             decision = "Reject"
    return decision, round(float(risk), 4)


def build_fuzzy_test_results(artifact_data: Dict[str, Any]) -> pd.DataFrame:
    """Rebuild labeled fuzzy rows when an older artifact only saved risk and priority."""
    model = artifact_data.get("final_model")
    X_test_ga = artifact_data.get("X_test_ga")
    X_test_orig = artifact_data.get("X_test_orig")
    y_test = artifact_data.get("y_test")
    label_encoder = artifact_data.get("le")
    if any(value is None for value in (model, X_test_ga, X_test_orig, y_test, label_encoder)):
        return pd.DataFrame()
    if not isinstance(X_test_orig, pd.DataFrame) or "LogOfAreas" not in X_test_orig:
        return pd.DataFrame()
    if not hasattr(model, "predict_proba"):
        return pd.DataFrame()

    try:
        predictions = np.asarray(model.predict(X_test_ga), dtype=int)
        probabilities = np.asarray(model.predict_proba(X_test_ga), dtype=float)
        y_test = np.asarray(y_test, dtype=int)
        raw_areas = X_test_orig["LogOfAreas"].to_numpy(dtype=float)
        if (len(predictions) != len(y_test) or len(probabilities) != len(y_test)
                or len(raw_areas) != len(y_test) or not len(y_test)):
            return pd.DataFrame()

        area_min, area_max = float(raw_areas.min()), float(raw_areas.max())
        area_span = max(area_max - area_min, 1e-9)
        true_classes = label_encoder.inverse_transform(y_test)
        predicted_classes = label_encoder.inverse_transform(predictions)
    except (ValueError, TypeError, AttributeError, IndexError):
        return pd.DataFrame()

    rows = []
    for i, (true_class, predicted_class) in enumerate(zip(true_classes, predicted_classes)):
        confidence = float(np.max(probabilities[i]))
        normalized_area = float((raw_areas[i] - area_min) / area_span)
        priority, risk = fuzzy_decision(predicted_class, confidence, normalized_area)
        rows.append({
            "Sample_ID": i + 1,
            "True_Class": true_class,
            "Predicted_Defect": predicted_class,
            "Confidence": confidence,
            "LogOfAreas_Norm": normalized_area,
            "Fuzzy_Risk_Score": risk,
            "Inspection_Priority": priority,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
PAGES = [
    "🏠  Beranda",
    "📊  Eksplorasi Data",
    "🧬  Genetic Algorithm",
    "🌊  Particle Swarm Optimization",
    "🤖  Model Comparison",
    "🔍  Sistem Fuzzy",
    "🔮  Prediksi Real-Time",
]

with st.sidebar:
    st.markdown("## 🔩 Steel Fault AI")
    st.markdown("**Kelompok X4** | TE2514031")
    st.markdown("Institut Teknologi Kalimantan")
    st.markdown("---")
    page = st.radio("Navigasi Halaman", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Dosen: Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.")
    st.caption("© Semester Gasal 2026/2027")

artifacts = load_artifacts()

def _require_artifacts() -> bool:
    if artifacts is None:
        st.warning(
            "⚠️ **Artefak pipeline belum tersedia.**\n\n"
            "Jalankan pipeline terlebih dahulu:\n"
            "```bash\npython kelompok_x4_hybrid_pipeline.py\n```\n"
            "atau jalankan semua cell di notebook **FIXED** hingga Cell 13.",
            icon="⚠️",
        )
        return False
    return True


# ===========================================================================
# PAGE 1 – BERANDA
# ===========================================================================
if page == PAGES[0]:
    st.markdown(
        """
        <div class="main-header">
            <h1 style="margin:0">🔩 Intelligent Steel Surface Fault Detection</h1>
            <p style="margin:4px 0 0 0; opacity:0.85">
                Hybrid AI: Genetic Algorithm + PSO + Fuzzy System + MLP Neural Network
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("👥 Informasi Tim")
        st.table(pd.DataFrame({
            "": ["Kelompok", "Mata Kuliah", "Dosen", "Dataset", "Jumlah Fitur", "Kelas Target"],
            "Detail": [
                "X4 (Kelas X)",
                "Kecerdasan Buatan (TE2514031)",
                "Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.",
                "Steel Plates Faults – UCI ID 198 (1,941 sampel)",
                "27 (14 Integer + 13 Continuous)",
                "7 jenis cacat permukaan baja",
            ],
        }).set_index(""))

        st.subheader("🏗️ Arsitektur Hybrid Pipeline")
        st.markdown(
            """
            <div class="info-box">
                <div style="font-weight: 700; margin-bottom: 0.75rem; font-size: 1.05rem; color: #60A5FA;">Alur Pipeline:</div>
                <div style="margin-bottom: 0.25rem;">📥 <b>Input</b>: 1,941 sampel × 27 fitur | 7 kelas cacat</div>
                <div style="opacity: 0.6; padding-left: 1.5rem; margin-bottom: 0.25rem;">↓</div>
                <div style="margin-bottom: 0.25rem;">🧬 <b>Genetic Algorithm (GA)</b> – Seleksi fitur (binary chromosome, 3 independent runs)</div>
                <div style="opacity: 0.6; padding-left: 1.5rem; margin-bottom: 0.25rem;">↓ <i>Subset 14 fitur terpilih</i></div>
                <div style="margin-bottom: 0.25rem;">🌊 <b>Particle Swarm Optimization (PSO)</b> – Tuning hyperparameter MLP (h1, h2, lr, α)</div>
                <div style="opacity: 0.6; padding-left: 1.5rem; margin-bottom: 0.25rem;">↓ <i>Hyperparameter optimal</i></div>
                <div style="margin-bottom: 0.25rem;">🤖 <b>Neural Networks (MLP & 1D-CNN)</b> – 6 varian model (A/B/C/D MLP + E/F 1D-CNN PyTorch)</div>
                <div style="opacity: 0.6; padding-left: 1.5rem; margin-bottom: 0.25rem;">↓ <i>Probabilitas kelas</i></div>
                <div style="margin-bottom: 0.25rem;">🔍 <b>Fuzzy Inference System</b> – Risk Score & Inspection Priority</div>
                <div style="opacity: 0.6; padding-left: 1.5rem; margin-bottom: 0.25rem;">↓</div>
                <div>📊 <b>Streamlit Dashboard</b> – Visualisasi & Prediksi Real-Time</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("📋 Info Dataset")
        st.metric("Total Sampel", "1,941")
        st.metric("Fitur Input",  "27")
        st.metric("Kelas Target", "7")
        st.metric("Test Split",   "20%  (388 sampel)")
        st.markdown("**7 Kelas Cacat Baja:**")
        for cls in TARGET_CLASSES:
            st.markdown(f"• `{cls}`")

    if artifacts:
        st.markdown("---")
        st.success("✅ Artefak pipeline berhasil dimuat. Eksplorasi halaman lainnya di sidebar!")
        cm_df = artifacts.get("comparison_df")
        if cm_df is not None:
            best_model = cm_df["F1-Score (Macro)"].idxmax() if "F1-Score (Macro)" in cm_df.columns \
                         else cm_df.iloc[:, 3].idxmax()
            best_row   = cm_df.loc[best_model]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Best Model",    best_model.split(":")[0])
            c2.metric("F1-Macro",      f"{best_row.get('F1-Score (Macro)', 0):.4f}")
            c3.metric("Accuracy",      f"{best_row.get('Accuracy', 0):.4f}")
            sel = artifacts.get("ga_selected_features", [])
            c4.metric("GA Features",   f"{len(sel)}/27")
    else:
        st.info("ℹ️  Jalankan pipeline atau notebook untuk melatih model dan mengisi dashboard.")


# ===========================================================================
# PAGE 2 – EDA
# ===========================================================================
elif page == PAGES[1]:
    try:
        df = load_raw_data()
    except FileNotFoundError:
        st.error(f"File dataset tidak ditemukan di folder `{DATA_DIR}/`. Pastikan `Faults.NNA` tersedia.")
        st.stop()

    y_label = df[TARGET_CLASSES].idxmax(axis=1)
    X_raw   = df[ALL_FEATURES]

    st.markdown(
        """
        <div class="eda-hero">
            <div class="eda-hero-kicker">Steel surface intelligence · Data lab</div>
            <h1>📊 Explore the defect landscape</h1>
            <p>See how the seven defect classes are distributed, compare feature patterns,
               and inspect the descriptive statistics behind the hybrid AI pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    missing_values = int(X_raw.isna().sum().sum())
    metric_cols = st.columns(4)
    metric_cols[0].metric("🔎 Samples", f"{len(df):,}")
    metric_cols[1].metric("🧩 Input features", f"{len(ALL_FEATURES)}")
    metric_cols[2].metric("🏷️ Defect classes", f"{len(TARGET_CLASSES)}")
    metric_cols[3].metric("🧼 Missing feature values", f"{missing_values:,}")

    st.markdown(" ")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["⚖️ Class balance", "🧭 Correlation map", "📦 Feature profiles", "📈 Descriptive stats"]
    )

    with tab1:
        st.subheader("A quick read on class balance")
        counts = y_label.value_counts().sort_values(ascending=False)
        shares = counts / counts.sum() * 100
        chart_col, summary_col = st.columns([1.75, 1])

        with chart_col:
            fig, ax = plt.subplots(figsize=(10, 5.4))
            colors = sns.color_palette("mako", len(counts))
            bars = ax.barh(counts.index, counts.values, color=colors, height=0.68)
            ax.invert_yaxis()
            ax.set_xlim(0, counts.max() * 1.24)
            ax.set_xlabel("Number of samples", labelpad=10)
            ax.set_ylabel("")
            ax.set_title("Defect samples by class", loc="left", fontsize=14, fontweight="bold", pad=14)
            ax.xaxis.grid(True, color="#DCE5EE", linewidth=0.8)
            ax.set_axisbelow(True)
            for bar, cls in zip(bars, counts.index):
                ax.text(
                    bar.get_width() + counts.max() * 0.018,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(counts[cls]):,}  ·  {shares[cls]:.1f}%",
                    va="center", fontsize=9, color="#334155", fontweight="semibold",
                )
            ax.set_facecolor("#F7FAFC")
            fig.patch.set_facecolor("white")
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#CBD5E1")
            ax.tick_params(axis="y", length=0, labelsize=10, pad=8)
            ax.tick_params(axis="x", colors="#64748B")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with summary_col:
            st.markdown("#### Class snapshot")
            st.metric("Largest class", counts.index[0])
            st.caption(f"{int(counts.iloc[0]):,} samples · {shares.iloc[0]:.1f}% of dataset")
            st.metric("Smallest class", counts.index[-1])
            st.caption(f"{int(counts.iloc[-1]):,} samples · {shares.iloc[-1]:.1f}% of dataset")
            st.metric("Largest-to-smallest ratio", f"{counts.iloc[0] / counts.iloc[-1]:.1f}×")
            st.caption("The class distribution is imbalanced, so the model pipeline uses stratified splits and macro F1.")

        st.markdown("---")
        st.markdown("#### STATISTIK DESKRIPTIF DISTRIBUSI 7 KELAS DEFECT")
        class_counts = y_label.value_counts().reindex(TARGET_CLASSES, fill_value=0)
        class_percentages = class_counts.div(len(y_label)).mul(100)
        distribution = pd.DataFrame({
            "Kelas Defect": class_counts.index,
            "Jumlah Data": class_counts.to_numpy(dtype=int),
            "Persentase (%)": class_percentages.to_numpy(),
        })
        distribution = pd.concat(
            [
                distribution,
                pd.DataFrame([{
                    "Kelas Defect": "TOTAL",
                    "Jumlah Data": int(class_counts.sum()),
                    "Persentase (%)": float(class_percentages.sum()),
                }]),
            ],
            ignore_index=True,
        )
        st.dataframe(
            distribution.style.format({
                "Jumlah Data": "{:,.0f}",
                "Persentase (%)": "{:.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"Total Data: {int(class_counts.sum()):,} · "
            f"Total Persentase: {class_percentages.sum():.2f}%"
        )

    with tab2:
        st.subheader("How numeric features move together")
        st.caption("Strong positive and negative correlations can reveal redundant signals in the steel measurements.")
        n_cols = st.slider("Features included in the correlation view", 10, 27, 14)
        corr = X_raw.iloc[:, :n_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=(12, 8.5))
        sns.heatmap(corr, mask=mask, cmap="vlag", center=0, linewidths=0.45,
                    annot=(n_cols <= 14), fmt=".2f", ax=ax, cbar_kws={"shrink": 0.8},
                    annot_kws={"size": 7})
        ax.set_title(f"Correlation matrix · first {n_cols} features", loc="left", fontsize=14, fontweight="bold", pad=14)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab3:
        st.subheader("Compare a feature across all seven defects")
        st.caption("The box shows the middle 50% of observations; the center line marks each class median.")
        feat_sel = st.selectbox("Choose a feature", ALL_FEATURES, index=ALL_FEATURES.index("LogOfAreas"))
        df_plot  = df[[feat_sel]].copy()
        df_plot["Kelas"] = y_label.values
        fig, ax  = plt.subplots(figsize=(12, 5))
        grouped  = {cls: df_plot[df_plot["Kelas"] == cls][feat_sel].dropna().values
                    for cls in TARGET_CLASSES}
        try:
            box = ax.boxplot(list(grouped.values()), tick_labels=list(grouped.keys()), patch_artist=True,
                             medianprops=dict(color="#0F172A", linewidth=2))
        except TypeError:
            box = ax.boxplot(list(grouped.values()), labels=list(grouped.keys()), patch_artist=True,
                             medianprops=dict(color="#0F172A", linewidth=2))
        for patch, color in zip(box["boxes"], sns.color_palette("husl", len(TARGET_CLASSES))):
            patch.set_facecolor(color)
            patch.set_alpha(0.82)
            patch.set_edgecolor("#334155")
        ax.set_xlabel("Defect class", labelpad=10)
        ax.set_ylabel(feat_sel)
        ax.set_title(f"{feat_sel} distribution by class", loc="left", fontsize=14, fontweight="bold", pad=14)
        ax.yaxis.grid(True, color="#DCE5EE", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor("#F7FAFC")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="x", rotation=12, length=0, pad=8)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab4:
        st.subheader("Descriptive statistics from notebook cell 2")
        st.caption("Counts and feature summaries use the same dataset and class labels as `revisi.ipynb`.")

        overall_left, overall_right = st.columns([1.45, 1])
        with overall_left:
            st.markdown("#### Overall feature summary · first five features")
            st.dataframe(
                X_raw.describe().iloc[:, :5].style.format("{:.4f}"),
                use_container_width=True,
            )
        with overall_right:
            st.markdown("#### Dataset shape and class counts")
            st.code(
                f"Feature matrix (X) : {X_raw.shape}\n"
                f"Missing values     : {missing_values}\n"
                f"Number of classes  : {y_label.nunique()}\n\n"
                f"Class distribution:\n{y_label.value_counts().to_string()}",
                language="text",
            )

        with st.expander("View overall statistics for all 27 features"):
            st.dataframe(X_raw.describe().T.style.format("{:.4f}"), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Per-class feature statistics · all 27 features")
        st.caption("Each row reports count, mean, sample standard deviation, minimum, median, and maximum.")

        class_feature_stats = []
        for defect_class in TARGET_CLASSES:
            class_features = X_raw.loc[y_label.eq(defect_class), ALL_FEATURES]
            class_summary = (
                class_features
                .agg(["count", "mean", "std", "min", "median", "max"])
                .T
                .rename_axis("Feature")
                .reset_index()
            )
            class_summary.insert(0, "Defect_Class", defect_class)
            class_feature_stats.append(class_summary)
        class_feature_stats = pd.concat(class_feature_stats, ignore_index=True)
        class_feature_stats["count"] = class_feature_stats["count"].astype(int)
        class_feature_stats = class_feature_stats.rename(columns={
            "Defect_Class": "Defect Class", "count": "Count", "mean": "Mean",
            "std": "Std", "min": "Min", "median": "Median", "max": "Max",
        })

        chart_feature = st.selectbox(
            "Choose a feature to compare across classes",
            ALL_FEATURES,
            index=ALL_FEATURES.index("Pixels_Areas"),
            key="eda_stats_chart_feature",
        )
        selected_stats = (
            class_feature_stats[class_feature_stats["Feature"] == chart_feature]
            .set_index("Defect Class")
            .reindex(TARGET_CLASSES)
        )
        class_colors = dict(zip(TARGET_CLASSES, sns.color_palette("husl", len(TARGET_CLASSES))))
        mean_col, std_col = st.columns(2)
        for container, metric_name, title in [
            (mean_col, "Mean", "Average value by defect class"),
            (std_col, "Std", "Standard deviation by defect class"),
        ]:
            with container:
                fig, ax = plt.subplots(figsize=(8, 4.3))
                plot_stats = selected_stats.sort_values(metric_name, ascending=True)
                colors = [class_colors[label] for label in plot_stats.index]
                bars = ax.barh(plot_stats.index, plot_stats[metric_name], color=colors, height=0.68)
                ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
                ax.set_xlabel(metric_name)
                ax.xaxis.grid(True, color="#DCE5EE", linewidth=0.8)
                ax.set_axisbelow(True)
                ax.set_facecolor("#F7FAFC")
                for spine in ("top", "right", "left"):
                    ax.spines[spine].set_visible(False)
                ax.tick_params(axis="y", length=0)
                min_value = float(plot_stats[metric_name].min())
                max_value = float(plot_stats[metric_name].max())
                span = max(max_value - min_value, abs(min_value), abs(max_value), 1e-9)
                ax.set_xlim(min(0.0, min_value) - span * 0.2, max(0.0, max_value) + span * 0.3)
                for bar, value in zip(bars, plot_stats[metric_name]):
                    label_x = bar.get_width() + span * 0.025 if value >= 0 else bar.get_width() - span * 0.025
                    ax.text(
                        label_x,
                        bar.get_y() + bar.get_height() / 2,
                        f"{value:,.3g}", va="center", fontsize=8, color="#334155",
                        ha="left" if value >= 0 else "right",
                    )
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

        filter_class_col, filter_feature_col = st.columns(2)
        with filter_class_col:
            class_filter = st.selectbox(
                "Filter table by class", ["All classes", *TARGET_CLASSES], key="eda_stats_class_filter"
            )
        with filter_feature_col:
            feature_filter = st.selectbox(
                "Filter table by feature", ["All features", *ALL_FEATURES], key="eda_stats_feature_filter"
            )
        table_view = class_feature_stats
        if class_filter != "All classes":
            table_view = table_view[table_view["Defect Class"] == class_filter]
        if feature_filter != "All features":
            table_view = table_view[table_view["Feature"] == feature_filter]
        table_format = {
            "Count": "{:,.0f}", "Mean": "{:,.4f}", "Std": "{:,.4f}",
            "Min": "{:,.4f}", "Median": "{:,.4f}", "Max": "{:,.4f}",
        }
        st.dataframe(
            table_view.style.format(table_format).background_gradient(cmap="Blues", subset=["Std"]),
            use_container_width=True,
            height=520,
        )


# ===========================================================================
# PAGE 3 – GENETIC ALGORITHM
# ===========================================================================
elif page == PAGES[2]:
    st.header("🧬 Genetic Algorithm – Seleksi Fitur")
    if not _require_artifacts(): st.stop()

    ga_all   = artifacts.get("ga_all_results", [])
    ga_curve = artifacts.get("ga_curve", [])
    sel_feat = artifacts.get("ga_selected_features", [])
    ga_freq  = artifacts.get("ga_feature_freq", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur Asli",      "27")
    c2.metric("Fitur Terpilih",  len(sel_feat))
    c3.metric("Reduksi Dimensi", f"{(1 - len(sel_feat)/27)*100:.1f}%")
    c4.metric("GA Runs",         len(ga_all))

    tab1, tab2, tab3 = st.tabs(["Convergence Curves", "Fitur Terpilih", "Statistik Runs"])

    with tab1:
        palette = ["#4682B4", "#E74C3C", "#2ECC71"]
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        # Per-run curves
        if ga_all:
            for d in ga_all:
                crv = d.get("curve", [])
                r   = d.get("run", 1)
                fitness = d.get("fitness", d.get("best_fitness", 0.0))
                axes[0].plot(range(1, len(crv)+1), crv,
                             label=f"Run {r} (fitness={fitness:.4f})",
                             color=palette[(r-1) % 3], linewidth=2, marker="o", markersize=4)
        axes[0].set_xlabel("Generasi"); axes[0].set_ylabel("Best fitness (F1-Macro − penalty)")
        axes[0].set_title("GA Convergence – 3 Independent Runs", fontweight="bold")
        axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].set_facecolor("#F8FAFC")
        # Best run fill
        if ga_curve:
            axes[1].plot(range(1, len(ga_curve)+1), ga_curve,
                         color="#2C4A6E", linewidth=2.5, marker="o", markersize=4)
            axes[1].fill_between(range(1, len(ga_curve)+1), ga_curve, alpha=0.15, color="#4682B4")
        axes[1].set_xlabel("Generasi"); axes[1].set_ylabel("Best Fitness")
        axes[1].set_title("Best Run – Convergence Detail", fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.5); axes[1].set_facecolor("#F8FAFC")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with tab2:
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.subheader("Fitur Terpilih GA")
            st.dataframe(pd.DataFrame({
                "Fitur": sel_feat,
                "Frekuensi (3 runs)": [round(ga_freq.get(f, 0), 3) for f in sel_feat],
            }), use_container_width=True, height=400)
        with col_b:
            if ga_freq:
                sorted_freq = sorted(ga_freq.items(), key=lambda x: x[1], reverse=True)[:15]
                fig, ax = plt.subplots(figsize=(8, 6))
                names  = [f[0] for f in sorted_freq]
                vals   = [f[1] for f in sorted_freq]
                colors = ["#4682B4" if n in sel_feat else "#B0C4DE" for n in names]
                ax.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
                ax.set_xlabel("Frekuensi (0–1)")
                ax.set_title("Top-15 Frekuensi Seleksi Fitur", fontweight="bold")
                ax.axvline(0.5, color="#E74C3C", linestyle="--", linewidth=1.5, label="Threshold 0.5")
                ax.legend(); ax.set_facecolor("#F8FAFC")
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with tab3:
        if ga_all:
            f1_values = [
                float(d.get("f1_macro", d.get("best_fitness", d.get("fitness", 0.0))))
                for d in ga_all
            ]
            stats = [{
                "Run": d.get("run", i + 1),
                "Best F1-Macro": round(f1_values[i], 4),
                "Fitness": round(float(d.get("fitness", d.get("best_fitness", 0.0))), 4),
                "Jumlah Fitur": d.get("n_features", "—"),
            } for i, d in enumerate(ga_all)]
            st.dataframe(pd.DataFrame(stats), use_container_width=True)
            col_m, col_s = st.columns(2)
            col_m.metric("Mean Best F1-Macro", f"{np.mean(f1_values):.4f}")
            col_s.metric("Std Best F1-Macro", f"{np.std(f1_values):.4f}")
            st.caption("F1-Macro is the unpenalized score; fitness subtracts the feature-count penalty.")


# ===========================================================================
# PAGE 4 – PSO
# ===========================================================================
elif page == PAGES[3]:
    st.header("🌊 Particle Swarm Optimization – Hyperparameter Tuning")
    if not _require_artifacts(): st.stop()

    pso_params = artifacts.get("pso_params", {})
    pso_curve  = artifacts.get("pso_curve", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hidden Layer 1 (h1)", pso_params.get("h1", "—"))
    c2.metric("Hidden Layer 2 (h2)", pso_params.get("h2", "—"))
    c3.metric("Learning Rate",       f"{pso_params.get('lr', 0):.5f}")
    c4.metric("Best CV F1-Macro",     f"{artifacts.get('pso_best_fitness', 0):.4f}")

    tab1, tab2 = st.tabs(["Convergence Curve", "Parameter Comparison"])

    with tab1:
        if pso_curve:
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(range(1, len(pso_curve)+1), pso_curve,
                    color="#2C4A6E", linewidth=2.5, marker="s", markersize=5)
            ax.fill_between(range(1, len(pso_curve)+1), pso_curve, alpha=0.12, color="#4682B4")
            ax.set_xlabel("Iterasi PSO", fontsize=12)
            ax.set_ylabel("Global Best F1-Macro (CV)", fontsize=12)
            ax.set_title("PSO Convergence – MLP Hyperparameter Search", fontsize=13, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.5); ax.set_facecolor("#F8FAFC")
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        else:
            st.info("Data konvergensi PSO tidak tersedia.")

    with tab2:
        compare = pd.DataFrame({
            "Parameter":   ["h1 (Hidden Layer 1)", "h2 (Hidden Layer 2)", "Learning Rate", "Alpha (L2, fixed)"],
            "Baseline MLP": [64, 32, 0.001, 0.0001],
            "PSO Optimal": [
                pso_params.get("h1", "—"),
                pso_params.get("h2", "—"),
                f"{pso_params.get('lr', 0):.5f}",
                "0.0001 (not tuned)",
            ],
        })
        st.table(compare)
        st.markdown(
            """
            <div class="info-box">
            <b>Ruang Pencarian PSO (3-D):</b><br>
            &bull; <b>h1</b>: neuron hidden layer 1 → [32, 128]<br>
            &bull; <b>h2</b>: neuron hidden layer 2 → [16, 96]<br>
            &bull; <b>lr</b>: learning rate → [0.0005, 0.01]<br>
            <br><b>Alpha (L2)</b> adalah regularisasi pada MLP. Nilainya tetap di default 0.0001 pada eksperimen ini;
            PSO hanya mencari h1, h2, dan learning rate.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 5 – MODEL COMPARISON
# ===========================================================================
elif page == PAGES[4]:
    st.header("🤖 Perbandingan Model")
    if not _require_artifacts(): st.stop()

    comp_df   = artifacts.get("comparison_df")
    cm_d      = artifacts.get("confusion_matrix")
    cr_d      = artifacts.get("classification_report", "")
    cls_names = artifacts.get("class_names", TARGET_CLASSES)

    tab1, tab2, tab3 = st.tabs(["Tabel & Bar Chart", "Confusion Matrix", "Classification Report"])

    with tab1:
        st.subheader("Metrik Semua Model")
        try:
            st.dataframe(
                comp_df.style.highlight_max(axis=0, color="#C8E6C9").format("{:.4f}"),
                use_container_width=True,
            )
        except Exception:
            st.dataframe(comp_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Perbandingan F1-Score (Macro)")
        f1_col = "F1-Score (Macro)" if "F1-Score (Macro)" in comp_df.columns else comp_df.columns[3]
        f1_vals = comp_df[f1_col].values
        mod_labels = comp_df.index.tolist()
        palette = ["#B0C4DE", "#7FB3D3", "#4682B4", "#2C4A6E", "#E67E22", "#27AE60"]
        bar_colors = [palette[i % len(palette)] for i in range(len(mod_labels))]
        fig, ax = plt.subplots(figsize=(11, 5))
        bars = ax.bar(range(len(mod_labels)), f1_vals, color=bar_colors, edgecolor="white")
        ax.set_xticks(range(len(mod_labels)))
        ax.set_xticklabels([m.split(":")[0] for m in mod_labels], rotation=10)
        for bar, v in zip(bars, f1_vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.05); ax.set_ylabel("F1-Score (Macro)")
        ax.set_title("Perbandingan F1-Macro per Model (MLP & 1D-CNN)", fontsize=13, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5); ax.set_facecolor("#F8FAFC")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.markdown(
            """<div class="info-box"><b>Keterangan:</b><br>
            &bull; <b>Model A</b>: Baseline MLP, semua 27 fitur<br>
            &bull; <b>Model B</b>: GA feature selection + MLP default<br>
            &bull; <b>Model C</b>: PSO hyperparameter tuning + MLP (semua fitur)<br>
            &bull; <b>Model D</b>: GA + PSO + MLP (Full Hybrid MLP) ✅<br>
            &bull; <b>Model E</b>: 1D-CNN (PyTorch Conv1D), semua 27 fitur<br>
            &bull; <b>Model F</b>: GA + 1D-CNN (Hybrid 1D-CNN) 🚀</div>""",
            unsafe_allow_html=True,
        )

    with tab2:
        cm_d = artifacts.get("confusion_matrix")
        cm_f = artifacts.get("confusion_matrix_cnn")
        cm_options = ["Model D (GA + PSO + MLP)", "Model F (GA + 1D-CNN)"] if cm_f is not None else ["Model D (GA + PSO + MLP)"]
        cm_choice = st.radio("Pilih Confusion Matrix Model:", cm_options, horizontal=True)
        cm_to_show = cm_f if "1D-CNN" in cm_choice and cm_f is not None else cm_d
        title_cm = "Confusion Matrix – Model F (GA + 1D-CNN)" if "1D-CNN" in cm_choice else "Confusion Matrix – Model D (GA + PSO + MLP)"
        if cm_to_show is not None:
            labels = cls_names if len(cls_names) == cm_to_show.shape[0] else [str(i) for i in range(cm_to_show.shape[0])]
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm_to_show, annot=True, fmt="d", cmap="Blues",
                        xticklabels=labels, yticklabels=labels,
                        linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
            ax.set_xlabel("Predicted Label", fontsize=12); ax.set_ylabel("True Label", fontsize=12)
            ax.set_title(title_cm, fontsize=13, fontweight="bold")
            ax.tick_params(axis="x", rotation=15); ax.tick_params(axis="y", rotation=0)
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        else:
            st.info("Confusion matrix tidak tersedia.")

    with tab3:
        cr_d = artifacts.get("classification_report", "")
        cr_f = artifacts.get("classification_report_cnn", "")
        model_b = artifacts.get("all_models", {}).get("Model B: GA + MLP")
        X_test_ga = artifacts.get("X_test_ga")
        y_test = artifacts.get("y_test")
        cr_b = ""
        if model_b is not None and X_test_ga is not None and y_test is not None:
            try:
                pred_b = model_b.predict(X_test_ga)
                cr_b = classification_report(
                    y_test,
                    pred_b,
                    labels=np.arange(len(cls_names)),
                    target_names=list(cls_names),
                    zero_division=0,
                    digits=2,
                )
            except (ValueError, TypeError, AttributeError):
                cr_b = ""

        report_tabs = st.tabs([
            "Model B (GA + MLP)",
            "Model D (GA + PSO + MLP)",
            "Model F (GA + 1D-CNN)",
        ])
        reports = [cr_b, cr_d, cr_f]
        for report_tab, report, model_label in zip(
            report_tabs,
            reports,
            ["Model B", "Model D", "Model F"],
        ):
            with report_tab:
                if report:
                    st.code(report, language="text")
                else:
                    st.info(f"Classification report {model_label} tidak tersedia.")


# ===========================================================================
# PAGE 6 – FUZZY SYSTEM
# ===========================================================================
elif page == PAGES[5]:
    st.header("🔍 Sistem Fuzzy – Inspection Priority")
    if not _require_artifacts(): st.stop()

    fuzzy_df = artifacts.get("fuzzy_results_df", pd.DataFrame())
    if not isinstance(fuzzy_df, pd.DataFrame):
        fuzzy_df = pd.DataFrame(fuzzy_df)
    required_fuzzy_columns = {"True_Class", "Predicted_Defect", "Fuzzy_Risk_Score", "Inspection_Priority"}
    if not required_fuzzy_columns.issubset(fuzzy_df.columns):
        rebuilt_fuzzy_df = build_fuzzy_test_results(artifacts)
        if not rebuilt_fuzzy_df.empty:
            fuzzy_df = rebuilt_fuzzy_df
    if fuzzy_df.empty:
        st.warning("Data fuzzy tidak tersedia atau belum memiliki label hasil prediksi.")
        st.stop()

    st.markdown(
        "<b>Legenda:</b> "
        "<span class='priority-accept'>🟢 Accept</span> &nbsp; "
        "<span class='priority-monitor'>🟡 Monitor</span> &nbsp; "
        "<span class='priority-rework'>🟠 Rework</span> &nbsp; "
        "<span class='priority-reject'>🔴 Reject</span>",
        unsafe_allow_html=True,
    )
    st.markdown("")

    # Determine risk and priority columns
    risk_col = next(
        (c for c in ("Fuzzy_Risk_Score", "Risk_Score") if c in fuzzy_df.columns),
        next((c for c in fuzzy_df.columns if "risk" in c.lower()), None),
    )
    pri_col = next(
        (c for c in ("Inspection_Priority", "Priority") if c in fuzzy_df.columns),
        next((c for c in fuzzy_df.columns if "priority" in c.lower()), None),
    )
    if risk_col is None or pri_col is None:
        st.error("Kolom risk score atau priority tidak ditemukan pada hasil fuzzy.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(["Tabel Hasil", "Distribusi Prioritas", "Risk Score", "Akurasi"])

    with tab1:
        pc_map = {
            "Accept":  "background-color: rgba(46, 204, 113, 0.25); color: #2ecc71; font-weight: 600;",
            "Monitor": "background-color: rgba(243, 156, 18, 0.25); color: #f1c40f; font-weight: 600;",
            "Rework":  "background-color: rgba(230, 126, 34, 0.25); color: #e67e22; font-weight: 600;",
            "Reject":  "background-color: rgba(231, 76, 60, 0.25); color: #e74c3c; font-weight: 600;",
        }
        def _color_pri(val):
            return pc_map.get(val, "")
        try:
            st.dataframe(fuzzy_df.style.applymap(_color_pri, subset=[pri_col]),
                         use_container_width=True, height=420)
        except Exception:
            st.dataframe(fuzzy_df, use_container_width=True, height=420)
        vc = fuzzy_df[pri_col].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accept",  int(vc.get("Accept",  0)))
        c2.metric("Monitor", int(vc.get("Monitor", 0)))
        c3.metric("Rework",  int(vc.get("Rework",  0)))
        c4.metric("Reject",  int(vc.get("Reject",  0)))

    with tab2:
        vc = fuzzy_df[pri_col].value_counts()
        pie_clr = {"Accept": "#2ECC71", "Monitor": "#F39C12", "Rework": "#E67E22", "Reject": "#E74C3C"}
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
               colors=[pie_clr.get(k, "#AAA") for k in vc.index],
               startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 2})
        ax.set_title("Distribusi Inspection Priority", fontsize=14, fontweight="bold")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    with tab3:
        risk_vals = fuzzy_df[risk_col].values.astype(float)
        is_normalized = risk_vals.max() <= 1.0
        thresholds = (0.30, 0.55, 0.78) if is_normalized else (25, 50, 75)
        labels_thr = ("Accept/Monitor", "Monitor/Rework", "Rework/Reject")
        clrs_thr   = ("#2ECC71", "#F39C12", "#E74C3C")

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.hist(risk_vals, bins=25, color="#4682B4", edgecolor="white", alpha=0.85)
        for t, lbl, clr in zip(thresholds, labels_thr, clrs_thr):
            ax.axvline(t, color=clr, linestyle="--", linewidth=1.8, label=f"{lbl} ({t})")
        ax.set_xlabel("Fuzzy Risk Score", fontsize=12); ax.set_ylabel("Frekuensi", fontsize=12)
        ax.set_title("Distribusi Risk Score – Fuzzy System", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9); ax.set_facecolor("#F8FAFC")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean",  f"{risk_vals.mean():.4f}")
        c2.metric("Std",   f"{risk_vals.std():.4f}")
        c3.metric("Min",   f"{risk_vals.min():.4f}")
        c4.metric("Max",   f"{risk_vals.max():.4f}")

    with tab4:
        pred_col = next((c for c in fuzzy_df.columns if "predict" in c.lower()), None)
        true_col = next(
            (c for c in fuzzy_df.columns if "true" in c.lower() or "actual" in c.lower()),
            None,
        )
        if pred_col is None or true_col is None:
            st.info("Label prediksi dan kelas aktual tidak tersimpan pada artefak fuzzy ini.")
        else:
            total = len(fuzzy_df)
            if total:
                correct = int((fuzzy_df[true_col] == fuzzy_df[pred_col]).sum())
                st.metric("Akurasi Model D pada Data Uji", f"{correct}/{total}  ({correct/total*100:.1f}%)")


# ===========================================================================
# PAGE 7 – REAL-TIME PREDICTION
# ===========================================================================
elif page == PAGES[6]:
    st.header("🔮 Prediksi Real-Time")
    if not _require_artifacts(): st.stop()

    scaler      = artifacts["scaler"]
    le          = artifacts["le"]
    ga_chrom    = artifacts["ga_chromosome"]
    final_model = artifacts["final_model"]
    sel_feat    = artifacts.get("ga_selected_features", [])
    cls_names   = artifacts.get("class_names", list(le.classes_))

    # LogOfAreas normalization bounds from training data
    X_test_orig = artifacts.get("X_test_orig", pd.DataFrame())
    area_min = float(X_test_orig["LogOfAreas"].min()) if not X_test_orig.empty else 1.5
    area_max = float(X_test_orig["LogOfAreas"].max()) if not X_test_orig.empty else 4.5

    # Model selection for real-time inference
    model_opts = ["Model D: GA + PSO + MLP (Full Hybrid)", "Model F: GA + 1D-CNN (PyTorch 1D-CNN)"] if "final_model_cnn" in artifacts else ["Model D: GA + PSO + MLP (Full Hybrid)"]
    selected_model_name = st.selectbox("Pilih Model untuk Inferensi:", model_opts, index=0)
    active_model = artifacts.get("final_model_cnn", final_model) if "1D-CNN" in selected_model_name else final_model

    st.markdown(
        f"""<div class="info-box">
        Model aktif: <b>{selected_model_name}</b> &nbsp;|&nbsp;
        Fitur digunakan: <b>{len(sel_feat)}/27 (GA selected)</b> &nbsp;|&nbsp;
        Kelas: <b>{', '.join(cls_names)}</b>
        </div>""",
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.subheader("📋 Input Nilai 27 Fitur")
        input_values: Dict[str, float] = {}
        chunks = [ALL_FEATURES[i:i+3] for i in range(0, len(ALL_FEATURES), 3)]
        for chunk in chunks:
            cols = st.columns(len(chunk))
            for col, feat in zip(cols, chunk):
                cfg = FEAT_CFG.get(feat, {"min": 0.0, "max": 100.0, "default": 0.0, "step": 0.01})
                with col:
                    input_values[feat] = st.number_input(
                        label=feat,
                        min_value=float(cfg["min"]),
                        max_value=float(cfg["max"]),
                        value=float(cfg["default"]),
                        step=float(cfg["step"]),
                        key=f"inp_{feat}",
                    )
        submitted = st.form_submit_button("🔍 Prediksi", use_container_width=True, type="primary")

    if submitted:
        with st.spinner("Memproses …"):
            x_raw = np.array([[input_values.get(f, 0.0) for f in ALL_FEATURES]], dtype=float)
            x_sc  = scaler.transform(x_raw)
            sel_idx = np.where(ga_chrom == 1)[0]
            x_ga  = x_sc[:, sel_idx]
            proba = active_model.predict_proba(x_ga)[0]
            pred_idx  = int(np.argmax(proba))
            pred_cls  = le.inverse_transform([pred_idx])[0]
            confidence = float(proba[pred_idx])
            # Fuzzy
            log_area  = float(input_values.get("LogOfAreas", 2.43))
            norm_area = float((log_area - area_min) / max(area_max - area_min, 1e-9))
            decision, risk = fuzzy_decision(pred_cls, confidence, np.clip(norm_area, 0, 1))

        st.markdown("---")
        st.subheader("🎯 Hasil Prediksi")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Jenis Cacat",  pred_cls)
        c2.metric("Confidence",   f"{confidence*100:.2f}%")
        c3.metric("Risk Score",   f"{risk:.4f}")
        c4.metric("Prioritas",    decision)

        # Confidence bar
        fig, ax = plt.subplots(figsize=(10, 3))
        bar_colors = ["#4682B4" if i == pred_idx else "#B0C4DE" for i in range(len(cls_names))]
        ax.barh(cls_names, proba, color=bar_colors, edgecolor="white")
        ax.set_xlim(0, 1); ax.set_xlabel("Probability")
        ax.set_title("Distribusi Probabilitas Kelas", fontweight="bold")
        for i, v in enumerate(proba):
            ax.text(min(v + 0.01, 0.95), i, f"{v:.3f}", va="center", fontsize=9)
        ax.set_facecolor("#F8FAFC")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        # Priority badge
        pm = {
            "Accept":  ("priority-accept",  "🟢 ACCEPT  – Produk dapat diterima"),
            "Monitor": ("priority-monitor", "🟡 MONITOR – Perlu pemantauan lanjutan"),
            "Rework":  ("priority-rework",  "🟠 REWORK  – Perlu pengerjaan ulang"),
            "Reject":  ("priority-reject",  "🔴 REJECT  – Produk ditolak / tidak lolos QC"),
        }
        css_cls, msg = pm.get(decision, ("info-box", decision))
        st.markdown(
            f'<div class="{css_cls}" style="font-size:1.1rem; font-weight:bold; '
            f'padding:0.9rem 1.4rem; margin-top:0.8rem;">{msg}</div>',
            unsafe_allow_html=True,
        )
