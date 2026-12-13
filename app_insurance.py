import io
import json
import os
import subprocess
import sys
from pathlib import Path

from streamlit.runtime.scriptrunner import get_script_run_ctx

if __name__ == "__main__" and get_script_run_ctx() is None:
    app_dir = str(Path(__file__).resolve().parent)
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=app_dir,
        )
    )

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_insurance_model_tf.keras"
PREPROC_PATH = BASE_DIR / "insurance_preprocessor.joblib"
META_PATH = BASE_DIR / "insurance_model_metadata.json"
DATASET_PATH = BASE_DIR / "patient_churn_dataset.csv"

GENDER_OPTIONS = ["Female", "Male"]
STATE_OPTIONS = ["CA", "FL", "GA", "IL", "MI", "NC", "NY", "OH", "PA", "TX"]
SPECIALTY_OPTIONS = [
    "Cardiology",
    "Family Medicine",
    "General Practice",
    "Internal Medicine",
    "Neurology",
    "Orthopedics",
    "Pediatrics",
]

REQUIRED_COLUMNS = [
    "Age",
    "Gender",
    "State",
    "Tenure_Months",
    "Specialty",
    "Visits_Last_Year",
    "Missed_Appointments",
    "Days_Since_Last_Visit",
    "Overall_Satisfaction",
    "Wait_Time_Satisfaction",
    "Staff_Satisfaction",
    "Provider_Rating",
    "Avg_Out_Of_Pocket_Cost",
    "Billing_Issues",
    "Portal_Usage",
    "Referrals_Made",
    "Distance_To_Facility_Miles",
    "Churned",
]

NUMERIC_COLUMNS = [
    "Age",
    "Tenure_Months",
    "Visits_Last_Year",
    "Missed_Appointments",
    "Days_Since_Last_Visit",
    "Overall_Satisfaction",
    "Wait_Time_Satisfaction",
    "Staff_Satisfaction",
    "Provider_Rating",
    "Avg_Out_Of_Pocket_Cost",
    "Billing_Issues",
    "Portal_Usage",
    "Referrals_Made",
    "Distance_To_Facility_Miles",
    "Churned",
]

INSURANCE_TOKENS = {
    "Medicare": {
        "title": "Medicare",
        "subtitle": "Couverture fédérale (reste à charge généralement plafonné)",
        "fg": "#0369A1",
        "bg": "#E0F2FE",
        "border": "#7DD3FC",
        "bar": "#0284C7",
    },
    "Medicaid": {
        "title": "Medicaid",
        "subtitle": "Programme public d'assurance santé",
        "fg": "#047857",
        "bg": "#ECFDF5",
        "border": "#6EE7B7",
        "bar": "#059669",
    },
    "Private": {
        "title": "Private",
        "subtitle": "Assurance santé privée ou employeur",
        "fg": "#3730A3",
        "bg": "#EEF2FF",
        "border": "#A5B4FC",
        "bar": "#4F46E5",
    },
    "Self-Pay": {
        "title": "Self-Pay",
        "subtitle": "Paiement direct par le patient sans tiers payant",
        "fg": "#B45309",
        "bg": "#FFFBEB",
        "border": "#FCD34D",
        "bar": "#D97706",
    },
}

PRESET_PROFILES = {
    "medicare_typique": {
        "Age": 72,
        "Gender": "Female",
        "State": "FL",
        "Tenure_Months": 64,
        "Specialty": "Cardiology",
        "Visits_Last_Year": 9,
        "Missed_Appointments": 1,
        "Days_Since_Last_Visit": 120,
        "Overall_Satisfaction": 4.2,
        "Wait_Time_Satisfaction": 3.8,
        "Staff_Satisfaction": 4.1,
        "Provider_Rating": 4.5,
        "Avg_Out_Of_Pocket_Cost": 185.0,
        "Billing_Issues": 0,
        "Portal_Usage": 1,
        "Referrals_Made": 2,
        "Distance_To_Facility_Miles": 14.5,
        "Churned": 0,
    },
    "cout_eleve": {
        "Age": 43,
        "Gender": "Female",
        "State": "GA",
        "Tenure_Months": 44,
        "Specialty": "Internal Medicine",
        "Visits_Last_Year": 7,
        "Missed_Appointments": 4,
        "Days_Since_Last_Visit": 254,
        "Overall_Satisfaction": 2.6,
        "Wait_Time_Satisfaction": 3.1,
        "Staff_Satisfaction": 4.0,
        "Provider_Rating": 4.1,
        "Avg_Out_Of_Pocket_Cost": 1680.0,
        "Billing_Issues": 1,
        "Portal_Usage": 0,
        "Referrals_Made": 1,
        "Distance_To_Facility_Miles": 32.0,
        "Churned": 1,
    },
}

COLUMN_DOCUMENTATION = [
    ("Age", "Entier", "18 – 90", "Âge du patient en années"),
    ("Gender", "Catégorielle", "Female, Male", "Genre administratif du patient"),
    ("State", "Catégorielle", "CA, FL, GA, IL, MI, NC, NY, OH, PA, TX", "État de résidence (code US)"),
    ("Tenure_Months", "Entier", "1 – 120", "Ancienneté du patient en mois"),
    ("Specialty", "Catégorielle", "Cardiology, Family Medicine, ...", "Spécialité médicale suivie"),
    ("Visits_Last_Year", "Entier", "0 – 15", "Nombre de consultations sur 12 mois"),
    ("Missed_Appointments", "Entier", "0 – 5", "Rendez-vous non honorés"),
    ("Days_Since_Last_Visit", "Entier", "1 – 730", "Jours écoulés depuis la dernière visite"),
    ("Overall_Satisfaction", "Décimal", "1.0 – 5.0", "Note de satisfaction globale"),
    ("Wait_Time_Satisfaction", "Décimal", "1.0 – 5.0", "Satisfaction sur le temps d'attente"),
    ("Staff_Satisfaction", "Décimal", "1.0 – 5.0", "Satisfaction vis-à-vis de l'équipe"),
    ("Provider_Rating", "Décimal", "1.0 – 5.0", "Évaluation du praticien"),
    ("Avg_Out_Of_Pocket_Cost", "Décimal ($)", "20 – 2000", "Reste à charge moyen par épisode ($)"),
    ("Billing_Issues", "Binaire (0/1)", "0 = Non, 1 = Oui", "Incident de facturation signalé"),
    ("Portal_Usage", "Binaire (0/1)", "0 = Non, 1 = Oui", "Utilisation du portail patient en ligne"),
    ("Referrals_Made", "Entier", "0 – 3", "Nombre d'orientations vers un spécialiste"),
    ("Distance_To_Facility_Miles", "Décimal", "0.5 – 50.0", "Distance domicile-établissement (miles)"),
    ("Churned", "Binaire (0/1)", "0 = Actif, 1 = Parti", "Statut de rétention du patient"),
]

st.set_page_config(
    page_title="Classification Assurance Patient — TensorFlow",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_design_system() -> None:
    st.html(
        """
        <style>
        :root {
            --bg-app: #F8FAFC;
            --bg-surface: #FFFFFF;
            --bg-subtle: #F1F5F9;
            --text-primary: #0F172A;
            --text-secondary: #334155;
            --text-muted: #475569;
            --border-subtle: #E2E8F0;
            --border-strong: #CBD5E1;
            --accent: #1D4ED8;
            --accent-hover: #1E40AF;
            --accent-soft: #EFF6FF;
            --success-fg: #047857;
            --success-bg: #ECFDF5;
            --radius-md: 8px;
            --radius-lg: 12px;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        h1, h2, h3, h4 {
            color: var(--text-primary);
            letter-spacing: -0.015em;
        }

        .tabular {
            font-variant-numeric: tabular-nums;
        }

        .app-header {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 20px 24px;
            margin-bottom: 20px;
        }

        .app-eyebrow {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 4px 10px;
            margin-bottom: 8px;
        }

        .app-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 6px 0;
            line-height: 1.25;
        }

        .app-subtitle {
            font-size: 0.95rem;
            color: var(--text-secondary);
            margin: 0;
            line-height: 1.5;
        }

        .surface-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 20px;
            margin-bottom: 16px;
        }

        .section-label {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--border-subtle);
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
            margin-top: 8px;
        }

        .kpi-box {
            background: var(--bg-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 10px 12px;
        }

        .kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 2px;
        }

        .kpi-val {
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .kpi-card-row {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 16px 18px;
            height: 100%;
        }

        .kpi-card-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 4px;
        }

        .kpi-card-number {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }

        .kpi-card-sub {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-top: 4px;
        }

        .diag-banner {
            border-radius: var(--radius-lg);
            padding: 20px;
            margin-bottom: 16px;
        }

        .diag-kicker {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }

        .diag-main {
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 4px;
        }

        .diag-desc {
            font-size: 0.9rem;
            color: var(--text-secondary);
            margin-bottom: 14px;
        }

        .diag-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            padding-top: 12px;
            border-top: 1px solid rgba(15, 23, 42, 0.1);
            font-size: 0.88rem;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .prob-row {
            margin-bottom: 14px;
        }

        .prob-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            font-size: 0.9rem;
            margin-bottom: 6px;
        }

        .prob-name {
            font-weight: 600;
            color: var(--text-primary);
        }

        .prob-pct {
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .prob-track {
            width: 100%;
            height: 10px;
            background: var(--bg-subtle);
            border-radius: 999px;
            overflow: hidden;
            border: 1px solid var(--border-subtle);
        }

        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        .fe-chip-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin-top: 8px;
        }

        .fe-chip {
            background: var(--bg-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 10px 12px;
        }

        .fe-chip-name {
            font-size: 0.75rem;
            color: var(--text-muted);
            font-weight: 600;
        }

        .fe-chip-val {
            font-size: 1rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
        }

        .status-pill-ok {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--success-fg);
            background: var(--success-bg);
            border: 1px solid #A7F3D0;
            border-radius: 999px;
            padding: 3px 10px;
        }

        .empty-state {
            background: var(--bg-surface);
            border: 1px dashed var(--border-strong);
            border-radius: var(--radius-lg);
            padding: 28px 24px;
            text-align: center;
            color: var(--text-secondary);
        }

        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
            min-height: 44px;
            border-radius: var(--radius-md);
            font-weight: 600;
        }

        .stTabs [data-baseweb="tab"] {
            min-height: 44px;
            font-weight: 600;
            padding-left: 16px;
            padding-right: 16px;
        }

        button:focus-visible, input:focus-visible, select:focus-visible, [role="tab"]:focus-visible {
            outline: 2px solid var(--accent) !important;
            outline-offset: 2px !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .app-title {
                font-size: 1.35rem;
            }
            .diag-main {
                font-size: 1.4rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
            }
        }
        </style>
        """
    )


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["Log_Out_Of_Pocket_Cost"] = np.log1p(np.clip(out["Avg_Out_Of_Pocket_Cost"], a_min=0, a_max=None))
    out["Cost_Per_Visit"] = out["Avg_Out_Of_Pocket_Cost"] / (out["Visits_Last_Year"] + 1.0)
    out["Missed_Appointment_Rate"] = out["Missed_Appointments"] / (
        out["Visits_Last_Year"] + out["Missed_Appointments"] + 1.0
    )
    out["Mean_Satisfaction"] = out[
        ["Overall_Satisfaction", "Wait_Time_Satisfaction", "Staff_Satisfaction", "Provider_Rating"]
    ].mean(axis=1)
    out["Age_x_Cost"] = (out["Age"] * out["Avg_Out_Of_Pocket_Cost"]) / 1000.0
    return out


@st.cache_resource(show_spinner="Chargement du modèle TensorFlow et du préprocesseur...")
def load_artifacts():
    missing_files = [p.name for p in (MODEL_PATH, PREPROC_PATH) if not p.exists()]
    if missing_files:
        return None, None, None, missing_files

    model = tf.keras.models.load_model(MODEL_PATH)
    bundle = joblib.load(PREPROC_PATH)

    metadata = {}
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return model, bundle, metadata, []


def prepare_and_predict(df_input: pd.DataFrame, model, bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_cols = bundle.get("raw_feature_columns", REQUIRED_COLUMNS)
    uses_fe = bool(bundle.get("uses_feature_engineering", True))
    preprocessor = bundle["preprocessor"]
    label_encoder = bundle["label_encoder"]
    class_names = list(label_encoder.classes_)

    work_df = df_input[raw_cols].copy()
    for col in NUMERIC_COLUMNS:
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    fe_df = add_engineered_features(work_df) if uses_fe else work_df
    X_proc = np.asarray(preprocessor.transform(fe_df), dtype=np.float32)

    probas = model.predict(X_proc, verbose=0)
    sorted_indices = np.argsort(probas, axis=1)[:, ::-1]
    top1_idx = sorted_indices[:, 0]
    top2_idx = sorted_indices[:, 1]

    top1_classes = [class_names[i] for i in top1_idx]
    top2_classes = [class_names[i] for i in top2_idx]
    top1_conf = np.take_along_axis(probas, top1_idx[:, None], axis=1).ravel() * 100.0
    top2_conf = np.take_along_axis(probas, top2_idx[:, None], axis=1).ravel() * 100.0

    results = pd.DataFrame(index=df_input.index)
    if "PatientID" in df_input.columns:
        results["PatientID"] = df_input["PatientID"].values

    results["Assurance_Predite_Top1"] = top1_classes
    results["Confiance_Top1 (%)"] = np.round(top1_conf, 2)
    results["Second_Choix_Top2"] = top2_classes
    results["Cumul_Top2 (%)"] = np.round(top1_conf + top2_conf, 2)

    if "Medicare" in class_names:
        med_i = class_names.index("Medicare")
        results["Segment_Medicare"] = np.where(probas[:, med_i] >= 0.5, "Medicare", "Hors Medicare")

    for idx, cname in enumerate(class_names):
        results[f"Prob_{cname} (%)"] = np.round(probas[:, idx] * 100.0, 2)

    if "Insurance_Type" in df_input.columns:
        actual = df_input["Insurance_Type"].astype(str).str.strip().values
        results["Assurance_Reelle"] = actual
        results["Concordance"] = np.where(
            actual == results["Assurance_Predite_Top1"].values,
            "Exact (Top-1)",
            np.where(actual == results["Second_Choix_Top2"].values, "Présent dans Top-2", "Différent"),
        )

    return results, fe_df


def build_template_csv_bytes() -> bytes:
    if DATASET_PATH.exists():
        sample_df = pd.read_csv(DATASET_PATH).head(5)
        cols = ["PatientID"] + REQUIRED_COLUMNS if "PatientID" in sample_df.columns else REQUIRED_COLUMNS
        return sample_df[cols].to_csv(index=False).encode("utf-8-sig")

    fallback = pd.DataFrame([PRESET_PROFILES["medicare_typique"], PRESET_PROFILES["cout_eleve"]])
    return fallback[REQUIRED_COLUMNS].to_csv(index=False).encode("utf-8-sig")


def render_kpi_card(title: str, number: str, subtitle: str) -> None:
    st.html(
        f"""
        <div class="kpi-card-row">
            <div class="kpi-card-title">{title}</div>
            <div class="kpi-card-number">{number}</div>
            <div class="kpi-card-sub">{subtitle}</div>
        </div>
        """
    )


def render_prediction_banner(pred_cls: str, conf_pct: float, second_cls: str, top2_cumul: float, med_prob: float) -> None:
    tok = INSURANCE_TOKENS.get(
        pred_cls,
        {"title": pred_cls, "subtitle": "Régime prédit", "fg": "#1D4ED8", "bg": "#EFF6FF", "border": "#93C5FD"},
    )
    med_segment = "Profil Medicare probable" if med_prob >= 50.0 else "Profil hors Medicare"
    st.html(
        f"""
        <div class="diag-banner" style="background:{tok['bg']};border:1px solid {tok['border']};border-left:5px solid {tok['fg']};">
            <div class="diag-kicker" style="color:{tok['fg']};">Régime d'assurance prédit (Top-1)</div>
            <div class="diag-main" style="color:{tok['fg']};">{tok['title']} — <span class="tabular">{conf_pct:.2f} %</span></div>
            <div class="diag-desc">{tok['subtitle']}</div>
            <div class="diag-meta-row">
                <span><strong>2ᵉ option (Top-2) :</strong> {second_cls}</span>
                <span>•</span>
                <span><strong>Couverture Top-2 :</strong> {top2_cumul:.2f} %</span>
                <span>•</span>
                <span><strong>Orientation binaire :</strong> {med_segment}</span>
            </div>
        </div>
        """
    )


def render_probability_bars(prob_map: dict[str, float]) -> None:
    sorted_probs = sorted(prob_map.items(), key=lambda item: item[1], reverse=True)
    rows_html = ['<div class="surface-card"><div class="section-label">Distribution des probabilités (4 classes)</div>']
    for cname, pct in sorted_probs:
        tok = INSURANCE_TOKENS.get(cname, {"title": cname, "bar": "#1D4ED8"})
        clamped = max(0.0, min(100.0, pct))
        rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-head">
                    <span class="prob-name">{tok['title']}</span>
                    <span class="prob-pct">{pct:.2f} %</span>
                </div>
                <div class="prob-track" role="progressbar" aria-label="Probabilité {tok['title']}" aria-valuenow="{clamped:.1f}" aria-valuemin="0" aria-valuemax="100">
                    <div class="prob-fill" style="width:{clamped:.2f}%;background:{tok['bar']};"></div>
                </div>
            </div>
            """
        )
    rows_html.append("</div>")
    st.html("".join(rows_html))


def init_form_state() -> None:
    default_vals = PRESET_PROFILES["medicare_typique"]
    for key, val in default_vals.items():
        state_key = f"inp_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def apply_profile_to_state(profile: dict) -> None:
    for key, val in profile.items():
        st.session_state[f"inp_{key}"] = val


inject_design_system()
init_form_state()

model, bundle, metadata, missing_artifacts = load_artifacts()

with st.sidebar:
    st.markdown("### 🏥 Modèle TensorFlow")
    if missing_artifacts:
        st.error(f"Fichiers manquants : {', '.join(missing_artifacts)}")
    else:
        model_title = metadata.get("best_model_name", "ANN TensorFlow Régularisé")
        input_dim = metadata.get("input_dim", 39)
        st.html('<span class="status-pill-ok">● Modèle opérationnel</span>')
        st.markdown(f"**{model_title}**")
        st.caption(f"Entrée réseau : `{input_dim}` caractéristiques prétraitées (`StandardScaler` + `OneHotEncoder`).")

        metrics = metadata.get("test_metrics", {})
        if metrics:
            acc_val = metrics.get("accuracy", 0.4425) * 100
            auc_val = metrics.get("roc_auc_ovr", 0.6971)
            f1_val = metrics.get("macro_f1", 0.4119)
            ll_val = metrics.get("log_loss", 1.173)
            st.html(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-box">
                        <div class="kpi-label">Accuracy Test</div>
                        <div class="kpi-val">{acc_val:.2f} %</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">ROC-AUC (OvR)</div>
                        <div class="kpi-val">{auc_val:.4f}</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Macro F1</div>
                        <div class="kpi-val">{f1_val:.4f}</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Log Loss</div>
                        <div class="kpi-val">{ll_val:.4f}</div>
                    </div>
                </div>
                """
            )

    st.divider()
    st.markdown("#### Régimes couverts")
    for cname, tok in INSURANCE_TOKENS.items():
        st.html(
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px;font-size:0.88rem;'>"
            f"<span style='width:10px;height:10px;border-radius:50%;background:{tok['bar']};display:inline-block;'></span>"
            f"<strong>{cname}</strong> — <span style='color:#475569;'>{tok['subtitle'].split('(')[0].strip()}</span>"
            f"</div>"
        )

    st.divider()
    st.download_button(
        label="📥 Télécharger un modèle CSV (5 patients)",
        data=build_template_csv_bytes(),
        file_name="modele_patients_assurance.csv",
        mime="text/csv",
        width="stretch",
    )

st.html(
    """
    <div class="app-header">
        <span class="app-eyebrow">Système d'aide à la qualification administrative</span>
        <h1 class="app-title">Prédiction du Type d'Assurance Santé (TensorFlow ANN)</h1>
        <p class="app-subtitle">
            Testez le réseau de neurones sauvegardé par saisie d'un dossier patient individuel ou par import d'un fichier CSV complet.
        </p>
    </div>
    """
)

if missing_artifacts:
    st.error(
        "Impossible de démarrer l'inférence : exécutez d'abord la **Section 10** du notebook "
        "`Classification_Insurance_Type_TensorFlow.ipynb` pour générer `best_insurance_model_tf.keras` "
        "et `insurance_preprocessor.joblib`."
    )
    st.stop()

class_names = list(bundle["label_encoder"].classes_)

tab_single, tab_batch, tab_docs = st.tabs(
    [
        "👤 Simulation individuelle",
        "📂 Import & Prédiction CSV",
        "📘 Schéma des données & Modèle",
    ]
)

with tab_single:
    st.markdown("##### Pré-remplissage rapide d'un profil de test")
    p_col1, p_col2, p_col3 = st.columns(3)
    if p_col1.button("Charger un profil Medicare (faible reste à charge)", width="stretch"):
        apply_profile_to_state(PRESET_PROFILES["medicare_typique"])
    if p_col2.button("Charger un profil à reste à charge élevé ($1,680)", width="stretch"):
        apply_profile_to_state(PRESET_PROFILES["cout_eleve"])
    if p_col3.button("Tirer un patient aléatoire du dataset local", width="stretch"):
        if DATASET_PATH.exists():
            rnd_row = pd.read_csv(DATASET_PATH).sample(1).iloc[0]
            sampled = {
                c: (int(rnd_row[c]) if c in {"Age", "Tenure_Months", "Visits_Last_Year", "Missed_Appointments", "Days_Since_Last_Visit", "Billing_Issues", "Portal_Usage", "Referrals_Made", "Churned"} else (float(rnd_row[c]) if c in NUMERIC_COLUMNS else str(rnd_row[c])))
                for c in REQUIRED_COLUMNS
            }
            apply_profile_to_state(sampled)
            if "Insurance_Type" in rnd_row:
                st.toast(f"Patient {rnd_row.get('PatientID', '')} chargé (vraie classe : {rnd_row['Insurance_Type']})")

    with st.form("single_patient_form", border=True):
        st.html('<div class="section-label">1. Profil démographique & établissement</div>')
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Âge (ans)", min_value=0, max_value=120, step=1, key="inp_Age")
        gender = c2.selectbox("Genre (Gender)", options=GENDER_OPTIONS, key="inp_Gender")
        state = c3.selectbox("État (State)", options=STATE_OPTIONS, key="inp_State")
        specialty = c4.selectbox("Spécialité médicale", options=SPECIALTY_OPTIONS, key="inp_Specialty")

        c5, c6, c7, c8 = st.columns(4)
        tenure = c5.number_input("Ancienneté (mois)", min_value=0, max_value=240, step=1, key="inp_Tenure_Months")
        distance = c6.number_input(
            "Distance établissement (miles)",
            min_value=0.0,
            max_value=200.0,
            step=0.5,
            format="%.1f",
            key="inp_Distance_To_Facility_Miles",
        )
        portal = c7.selectbox(
            "Portail en ligne (Portal_Usage)",
            options=[0, 1],
            format_func=lambda v: "1 — Utilisateur actif" if v == 1 else "0 — Non utilisé",
            key="inp_Portal_Usage",
        )
        churned = c8.selectbox(
            "Statut patient (Churned)",
            options=[0, 1],
            format_func=lambda v: "1 — Patient parti (Churned)" if v == 1 else "0 — Patient actif",
            key="inp_Churned",
        )

        st.html('<div class="section-label" style="margin-top:12px;">2. Parcours de soins & facturation</div>')
        f1, f2, f3, f4 = st.columns(4)
        cost = f1.number_input(
            "Reste à charge moyen ($)",
            min_value=0.0,
            max_value=10000.0,
            step=10.0,
            format="%.2f",
            help="Indicateur financier principal (Avg_Out_Of_Pocket_Cost).",
            key="inp_Avg_Out_Of_Pocket_Cost",
        )
        billing = f2.selectbox(
            "Litige facturation (Billing_Issues)",
            options=[0, 1],
            format_func=lambda v: "1 — Incident signalé" if v == 1 else "0 — Aucun incident",
            key="inp_Billing_Issues",
        )
        visits = f3.number_input("Visites (12 derniers mois)", min_value=0, max_value=100, step=1, key="inp_Visits_Last_Year")
        missed = f4.number_input("Rendez-vous manqués", min_value=0, max_value=50, step=1, key="inp_Missed_Appointments")

        f5, f6, _, _ = st.columns(4)
        days_last = f5.number_input("Jours depuis la dernière visite", min_value=0, max_value=3650, step=1, key="inp_Days_Since_Last_Visit")
        referrals = f6.number_input("Orientations spécialiste (Referrals)", min_value=0, max_value=20, step=1, key="inp_Referrals_Made")

        st.html('<div class="section-label" style="margin-top:12px;">3. Indicateurs de satisfaction (échelle 1.0 à 5.0)</div>')
        s1, s2, s3, s4 = st.columns(4)
        sat_overall = s1.slider("Satisfaction globale", min_value=1.0, max_value=5.0, step=0.1, key="inp_Overall_Satisfaction")
        sat_wait = s2.slider("Temps d'attente", min_value=1.0, max_value=5.0, step=0.1, key="inp_Wait_Time_Satisfaction")
        sat_staff = s3.slider("Accueil & personnel", min_value=1.0, max_value=5.0, step=0.1, key="inp_Staff_Satisfaction")
        sat_provider = s4.slider("Évaluation praticien", min_value=1.0, max_value=5.0, step=0.1, key="inp_Provider_Rating")

        submitted = st.form_submit_button("Lancer la classification TensorFlow", type="primary", width="stretch")

    single_payload = pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": gender,
                "State": state,
                "Tenure_Months": tenure,
                "Specialty": specialty,
                "Visits_Last_Year": visits,
                "Missed_Appointments": missed,
                "Days_Since_Last_Visit": days_last,
                "Overall_Satisfaction": sat_overall,
                "Wait_Time_Satisfaction": sat_wait,
                "Staff_Satisfaction": sat_staff,
                "Provider_Rating": sat_provider,
                "Avg_Out_Of_Pocket_Cost": cost,
                "Billing_Issues": billing,
                "Portal_Usage": portal,
                "Referrals_Made": referrals,
                "Distance_To_Facility_Miles": distance,
                "Churned": churned,
            }
        ]
    )

    if submitted or "last_single_result" not in st.session_state:
        pred_df, fe_single = prepare_and_predict(single_payload, model, bundle)
        st.session_state["last_single_result"] = (pred_df, fe_single)

    pred_df, fe_single = st.session_state["last_single_result"]
    row0 = pred_df.iloc[0]
    prob_dict = {cname: float(row0[f"Prob_{cname} (%)"]) for cname in class_names}
    med_prob = prob_dict.get("Medicare", 0.0)

    res_left, res_right = st.columns([1.15, 1.0], gap="large")
    with res_left:
        render_prediction_banner(
            pred_cls=str(row0["Assurance_Predite_Top1"]),
            conf_pct=float(row0["Confiance_Top1 (%)"]),
            second_cls=str(row0["Second_Choix_Top2"]),
            top2_cumul=float(row0["Cumul_Top2 (%)"]),
            med_prob=med_prob,
        )

        if "Log_Out_Of_Pocket_Cost" in fe_single.columns:
            fe0 = fe_single.iloc[0]
            st.html(
                f"""
                <div class="surface-card">
                    <div class="section-label">Variables métier calculées automatiquement (Feature Engineering)</div>
                    <div class="fe-chip-grid">
                        <div class="fe-chip">
                            <div class="fe-chip-name">Coût / Visite</div>
                            <div class="fe-chip-val">${fe0['Cost_Per_Visit']:.2f}</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Log(1 + Coût)</div>
                            <div class="fe-chip-val">{fe0['Log_Out_Of_Pocket_Cost']:.3f}</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Taux RDV manqués</div>
                            <div class="fe-chip-val">{fe0['Missed_Appointment_Rate'] * 100:.1f} %</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Satisfaction moy.</div>
                            <div class="fe-chip-val">{fe0['Mean_Satisfaction']:.2f} / 5</div>
                        </div>
                    </div>
                </div>
                """
            )

    with res_right:
        render_probability_bars(prob_dict)

with tab_batch:
    up_col, demo_col = st.columns([1.6, 1.0], gap="large")
    with up_col:
        uploaded_csv = st.file_uploader(
            "Importer un fichier CSV de patients (séparateur virgule `,` ou point-virgule `;`)",
            type=["csv"],
            help="Le fichier doit contenir les 18 colonnes explicatives. Les colonnes supplémentaires comme PatientID ou Insurance_Type sont prises en charge automatiquement.",
        )
    with demo_col:
        st.html("<div style='height:18px;'></div>")
        use_local_sample = st.button(
            "🧪 Tester avec 25 patients du dataset local",
            width="stretch",
            disabled=not DATASET_PATH.exists(),
        )

    batch_input_df = None
    source_caption = ""

    if uploaded_csv is not None:
        raw_bytes = uploaded_csv.getvalue()
        try:
            batch_input_df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
            source_caption = f"Fichier importé : `{uploaded_csv.name}` ({len(batch_input_df)} lignes)"
        except Exception as exc:
            st.error(f"Erreur de lecture du fichier CSV : {exc}")
    elif use_local_sample and DATASET_PATH.exists():
        st.session_state["demo_batch_df"] = pd.read_csv(DATASET_PATH).sample(25, random_state=42).reset_index(drop=True)

    if batch_input_df is None and "demo_batch_df" in st.session_state:
        batch_input_df = st.session_state["demo_batch_df"]
        source_caption = "Échantillon de démonstration : `patient_churn_dataset.csv` (25 patients)"

    if batch_input_df is None:
        st.html(
            """
            <div class="empty-state">
                <h4 style="margin:0 0 6px 0;">Aucun fichier CSV chargé</h4>
                <p style="margin:0;font-size:0.92rem;">
                    Déposez un fichier CSV ci-dessus, téléchargez le modèle CSV dans la barre latérale ou cliquez sur
                    <strong>Tester avec 25 patients du dataset local</strong>.
                </p>
            </div>
            """
        )
    else:
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in batch_input_df.columns]
        if missing_cols:
            st.error(
                f"Schéma CSV incomplet — {len(missing_cols)} colonne(s) obligatoire(s) manquante(s) : "
                f"`{', '.join(missing_cols)}`. Consultez l'onglet **Schéma des données & Modèle** ou téléchargez le gabarit CSV."
            )
        elif batch_input_df.empty:
            st.warning("Le fichier CSV importé ne contient aucune ligne de données.")
        else:
            with st.spinner("Exécution des prédictions TensorFlow sur le lot..."):
                batch_results, _ = prepare_and_predict(batch_input_df, model, bundle)

            st.caption(source_caption)

            k1, k2, k3, k4 = st.columns(4)
            total_rows = len(batch_results)
            top_regime = batch_results["Assurance_Predite_Top1"].value_counts().idxmax()
            top_regime_cnt = int(batch_results["Assurance_Predite_Top1"].value_counts().max())
            mean_conf = float(batch_results["Confiance_Top1 (%)"].mean())

            with k1:
                render_kpi_card("Patients analysés", f"{total_rows}", "Traitement batch terminé")
            with k2:
                render_kpi_card("Régime majoritaire prédit", top_regime, f"{top_regime_cnt} patients ({top_regime_cnt / total_rows * 100:.1f} %)")
            with k3:
                render_kpi_card("Confiance Top-1 moyenne", f"{mean_conf:.2f} %", f"Cumul Top-2 moy. : {batch_results['Cumul_Top2 (%)'].mean():.1f} %")
            with k4:
                if "Concordance" in batch_results.columns:
                    exact_rate = (batch_results["Concordance"] == "Exact (Top-1)").mean() * 100.0
                    top2_rate = batch_results["Concordance"].isin(["Exact (Top-1)", "Présent dans Top-2"]).mean() * 100.0
                    render_kpi_card("Accuracy constatée (CSV)", f"{exact_rate:.1f} %", f"Top-2 Accuracy : {top2_rate:.1f} %")
                else:
                    med_share = (batch_results.get("Segment_Medicare", pd.Series()) == "Medicare").mean() * 100.0
                    render_kpi_card("Part orientée Medicare", f"{med_share:.1f} %", "Seuil probabiliste >= 50 %")

            st.html("<div style='height:8px;'></div>")

            dist_counts = batch_results["Assurance_Predite_Top1"].value_counts().reindex(class_names, fill_value=0)
            dist_pct = {cname: float(dist_counts[cname]) / total_rows * 100.0 for cname in class_names}

            b_left, b_right = st.columns([1.0, 1.8], gap="large")
            with b_left:
                sorted_dist = sorted(dist_pct.items(), key=lambda x: x[1], reverse=True)
                bars_html = ['<div class="surface-card"><div class="section-label">Répartition des prédictions Top-1</div>']
                for cname, pct in sorted_dist:
                    tok = INSURANCE_TOKENS.get(cname, {"title": cname, "bar": "#1D4ED8"})
                    cnt = int(dist_counts[cname])
                    bars_html.append(
                        f"""
                        <div class="prob-row">
                            <div class="prob-head">
                                <span class="prob-name">{tok['title']}</span>
                                <span class="prob-pct">{cnt} ({pct:.1f} %)</span>
                            </div>
                            <div class="prob-track">
                                <div class="prob-fill" style="width:{pct:.2f}%;background:{tok['bar']};"></div>
                            </div>
                        </div>
                        """
                    )
                bars_html.append("</div>")
                st.html("".join(bars_html))

            with b_right:
                filter_col, export_col = st.columns([1.4, 1.0])
                selected_regimes = filter_col.multiselect(
                    "Filtrer par régime prédit",
                    options=class_names,
                    default=class_names,
                )
                filtered_results = batch_results[batch_results["Assurance_Predite_Top1"].isin(selected_regimes)]

                full_export = pd.concat(
                    [batch_results, batch_input_df[REQUIRED_COLUMNS].reset_index(drop=True)],
                    axis=1,
                )
                export_col.html("<div style='height:18px;'></div>")
                export_col.download_button(
                    label=f"📥 Exporter les résultats CSV ({len(batch_results)} lignes)",
                    data=full_export.to_csv(index=False).encode("utf-8-sig"),
                    file_name="predictions_insurance_tensorflow.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )

                st.dataframe(filtered_results, width="stretch", hide_index=True, height=340)

with tab_docs:
    d_col1, d_col2 = st.columns([1.45, 1.0], gap="large")
    with d_col1:
        st.markdown("#### Référentiel des 18 colonnes requises pour l'import CSV")
        doc_df = pd.DataFrame(
            COLUMN_DOCUMENTATION,
            columns=["Colonne CSV", "Type", "Valeurs / Plage", "Description"],
        )
        st.dataframe(doc_df, width="stretch", hide_index=True, height=480)

    with d_col2:
        st.html(
            """
            <div class="surface-card">
                <div class="section-label">Architecture & Prétraitement embarqués</div>
                <p style="font-size:0.9rem;color:#334155;line-height:1.55;">
                    L'application charge exactement le couple sauvegardé depuis le notebook :
                </p>
                <ul style="font-size:0.88rem;color:#334155;line-height:1.6;padding-left:18px;">
                    <li><strong>Réseau TensorFlow :</strong> <code>best_insurance_model_tf.keras</code> (3 couches denses régularisées <code>128 → 64 → 32</code>, <code>BatchNormalization</code>, <code>Dropout</code>, pénalité <code>L2</code> et sortie <code>Softmax</code>).</li>
                    <li><strong>Pipeline Scikit-Learn :</strong> <code>insurance_preprocessor.joblib</code> (imputation médiane/mode, <code>StandardScaler</code> et <code>OneHotEncoder</code> ajustés sans fuite de données, plus 5 variables métier dérivées).</li>
                </ul>
            </div>
            <div class="surface-card">
                <div class="section-label">Guide de lecture des probabilités</div>
                <p style="font-size:0.88rem;color:#334155;line-height:1.6;margin:0;">
                    Conformément à l'étude ANOVA / Chi-2 réalisée dans le notebook, le régime <strong>Medicare</strong> présente une signature économique forte (reste à charge &le; 500 $, détecté avec <strong>&gt; 92 % de sensibilité</strong>).
                    Pour les dossiers au reste à charge supérieur à 500 $ où <em>Medicaid</em>, <em>Private</em> et <em>Self-Pay</em> se recoupent statistiquement, consultez simultanément le <strong>Top-1</strong> et le <strong>Second choix (Top-2)</strong> (couverture réelle de <strong>70.5 %</strong> sur le jeu de test).
                </p>
            </div>
            """
        )
