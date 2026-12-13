import io
import json
import os
import subprocess
import sys
from datetime import datetime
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
GENDER_LABELS = {"Female": "Femme (Female)", "Male": "Homme (Male)"}

STATE_OPTIONS = ["CA", "FL", "GA", "IL", "MI", "NC", "NY", "OH", "PA", "TX"]
STATE_NAMES = {
    "CA": "Californie",
    "FL": "Floride",
    "GA": "Géorgie",
    "IL": "Illinois",
    "MI": "Michigan",
    "NC": "Caroline du Nord",
    "NY": "New York",
    "OH": "Ohio",
    "PA": "Pennsylvanie",
    "TX": "Texas",
}

SPECIALTY_OPTIONS = [
    "Cardiology",
    "Family Medicine",
    "General Practice",
    "Internal Medicine",
    "Neurology",
    "Orthopedics",
    "Pediatrics",
]

SPECIALTY_META = {
    "Cardiology": {"fr": "Cardiologie", "code": "CARD", "accent": "#B91C1C", "bg": "#FEF2F2"},
    "Family Medicine": {"fr": "Médecine familiale", "code": "MFAM", "accent": "#047857", "bg": "#ECFDF5"},
    "General Practice": {"fr": "Médecine générale", "code": "MGEN", "accent": "#1D4ED8", "bg": "#EFF6FF"},
    "Internal Medicine": {"fr": "Médecine interne", "code": "MINT", "accent": "#0369A1", "bg": "#E0F2FE"},
    "Neurology": {"fr": "Neurologie", "code": "NEUR", "accent": "#4338CA", "bg": "#EEF2FF"},
    "Orthopedics": {"fr": "Orthopédie", "code": "ORTH", "accent": "#B45309", "bg": "#FFFBEB"},
    "Pediatrics": {"fr": "Pédiatrie", "code": "PEDI", "accent": "#0F766E", "bg": "#F0FDFA"},
}

DEFAULT_CLINIC_SATISFACTION = {
    "Overall_Satisfaction": 3.26,
    "Wait_Time_Satisfaction": 3.29,
    "Staff_Satisfaction": 3.53,
    "Provider_Rating": 3.74,
}

SATISFACTION_LABELS = {
    "Overall_Satisfaction": "Satisfaction globale",
    "Wait_Time_Satisfaction": "Temps d'attente",
    "Staff_Satisfaction": "Accueil & équipe soignante",
    "Provider_Rating": "Évaluation du praticien",
}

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
        "subtitle": "Couverture fédérale US — reste à charge plafonné (<= 500 $ dans la cohorte)",
        "short": "Fédéral (plafonné)",
        "fg": "#0369A1",
        "bg": "#E0F2FE",
        "border": "#7DD3FC",
        "bar": "#0284C7",
    },
    "Medicaid": {
        "title": "Medicaid",
        "subtitle": "Programme public d'assistance médicale État / Fédéral",
        "short": "Public / Assistance",
        "fg": "#047857",
        "bg": "#ECFDF5",
        "border": "#6EE7B7",
        "bar": "#059669",
    },
    "Private": {
        "title": "Private",
        "subtitle": "Assurance santé privée individuelle ou collective employeur",
        "short": "Assureur privé",
        "fg": "#3730A3",
        "bg": "#EEF2FF",
        "border": "#A5B4FC",
        "bar": "#4F46E5",
    },
    "Self-Pay": {
        "title": "Self-Pay",
        "subtitle": "Facturation directe au patient sans couverture tiers payant",
        "short": "Auto-paiement",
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
        "Days_Since_Last_Visit": 410,
        "Overall_Satisfaction": 2.4,
        "Wait_Time_Satisfaction": 2.1,
        "Staff_Satisfaction": 3.8,
        "Provider_Rating": 4.0,
        "Avg_Out_Of_Pocket_Cost": 1680.0,
        "Billing_Issues": 1,
        "Portal_Usage": 0,
        "Referrals_Made": 1,
        "Distance_To_Facility_Miles": 32.0,
        "Churned": 1,
    },
}

COLUMN_DOCUMENTATION = [
    ("Age", "Entier", "18 – 90", "Âge du patient à l'admission (années)"),
    ("Gender", "Catégorielle", "Female, Male", "Genre administratif enregistré"),
    ("State", "Catégorielle", "CA, FL, GA, IL, MI, NC, NY, OH, PA, TX", "État américain de résidence"),
    ("Tenure_Months", "Entier", "1 – 120", "Ancienneté de suivi dans l'établissement (mois)"),
    ("Specialty", "Catégorielle", "Cardiology, Family Medicine, ...", "Service / spécialité médicale de rattachement"),
    ("Visits_Last_Year", "Entier", "0 – 15", "Consultations honorées sur les 12 derniers mois"),
    ("Missed_Appointments", "Entier", "0 – 5", "Rendez-vous non honorés (absentéisme)"),
    ("Days_Since_Last_Visit", "Entier", "1 – 730", "Jours écoulés depuis la dernière venue"),
    ("Overall_Satisfaction", "Décimal", "1.0 – 5.0", "Score global d'expérience patient"),
    ("Wait_Time_Satisfaction", "Décimal", "1.0 – 5.0", "Perception des délais d'attente"),
    ("Staff_Satisfaction", "Décimal", "1.0 – 5.0", "Qualité de l'accueil et du personnel"),
    ("Provider_Rating", "Décimal", "1.0 – 5.0", "Évaluation médicale du praticien"),
    ("Avg_Out_Of_Pocket_Cost", "Décimal ($)", "20 – 2000", "Reste à charge moyen facturé au patient ($)"),
    ("Billing_Issues", "Binaire (0/1)", "0 = Non, 1 = Oui", "Présence d'un litige ou incident de facturation"),
    ("Portal_Usage", "Binaire (0/1)", "0 = Non, 1 = Oui", "Activation du portail numérique patient"),
    ("Referrals_Made", "Entier", "0 – 3", "Orientations internes vers un spécialiste"),
    ("Distance_To_Facility_Miles", "Décimal", "0.5 – 50.0", "Distance domicile – clinique (en miles)"),
    ("Churned", "Binaire (0/1)", "0 = Actif, 1 = Parti", "Indicateur de décrochage / départ patient"),
]

st.set_page_config(
    page_title="Portail Clinique — Qualification Assurance Patient",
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
            --accent: #0F52BA;
            --accent-soft: #EFF6FF;
            --success-fg: #047857;
            --success-bg: #ECFDF5;
            --warn-fg: #B45309;
            --warn-bg: #FFFBEB;
            --danger-fg: #B91C1C;
            --danger-bg: #FEF2F2;
            --radius-md: 8px;
            --radius-lg: 12px;
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1260px;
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
            border-top: 4px solid var(--accent);
            border-radius: var(--radius-lg);
            padding: 20px 24px;
            margin-bottom: 18px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
        }

        .app-eyebrow {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--accent);
            background: var(--accent-soft);
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 3px 10px;
            margin-bottom: 8px;
        }

        .app-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 4px 0;
            line-height: 1.25;
        }

        .app-subtitle {
            font-size: 0.93rem;
            color: var(--text-secondary);
            margin: 0;
            line-height: 1.5;
        }

        .cohort-chip-group {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .cohort-chip {
            background: var(--bg-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 8px 12px;
            text-align: right;
        }

        .cohort-chip-lbl {
            font-size: 0.72rem;
            color: var(--text-muted);
            font-weight: 600;
            text-transform: uppercase;
        }

        .cohort-chip-val {
            font-size: 1rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .surface-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 18px 20px;
            margin-bottom: 16px;
        }

        .section-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 1px solid var(--border-subtle);
        }

        /* 1. Fiche Bracelet Dossier Patient (EHR) */
        .ehr-banner {
            background: var(--bg-surface);
            border: 1px solid var(--border-strong);
            border-radius: var(--radius-lg);
            padding: 16px 20px;
            margin-bottom: 16px;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 14px;
        }

        .ehr-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }

        .ehr-spec-badge {
            width: 52px;
            height: 52px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            flex-shrink: 0;
        }

        .ehr-patient-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 3px;
        }

        .ehr-patient-meta {
            font-size: 0.86rem;
            color: var(--text-secondary);
            font-variant-numeric: tabular-nums;
        }

        .ehr-alerts {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }

        .clinical-pill {
            font-size: 0.78rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid transparent;
            font-variant-numeric: tabular-nums;
        }

        .pill-ok {
            color: var(--success-fg);
            background: var(--success-bg);
            border-color: #A7F3D0;
        }

        .pill-warn {
            color: var(--warn-fg);
            background: var(--warn-bg);
            border-color: #FDE68A;
        }

        .pill-danger {
            color: var(--danger-fg);
            background: var(--danger-bg);
            border-color: #FECACA;
        }

        .pill-info {
            color: #1E40AF;
            background: #EFF6FF;
            border-color: #BFDBFE;
        }

        /* 2. Jauge Reste à charge 0 -> 2000 $ */
        .gauge-scale-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--text-muted);
            font-variant-numeric: tabular-nums;
            margin-bottom: 6px;
        }

        .gauge-track {
            position: relative;
            height: 24px;
            width: 100%;
            border-radius: 8px;
            overflow: visible;
            display: flex;
            border: 1px solid var(--border-strong);
            margin-bottom: 14px;
        }

        .gauge-zone-medicare {
            width: 25%;
            height: 100%;
            background: #E0F2FE;
            border-top-left-radius: 7px;
            border-bottom-left-radius: 7px;
            border-right: 2px dashed #0284C7;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            font-weight: 700;
            color: #0369A1;
        }

        .gauge-zone-others {
            width: 75%;
            height: 100%;
            background: #F8FAFC;
            border-top-right-radius: 7px;
            border-bottom-right-radius: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            font-weight: 600;
            color: #475569;
        }

        .gauge-pin {
            position: absolute;
            top: -6px;
            width: 14px;
            height: 34px;
            margin-left: -7px;
            background: #0F172A;
            border: 2px solid #FFFFFF;
            border-radius: 4px;
        }

        .gauge-note {
            font-size: 0.85rem;
            color: var(--text-secondary);
            line-height: 1.5;
            background: var(--bg-subtle);
            border-radius: var(--radius-md);
            padding: 10px 12px;
            font-variant-numeric: tabular-nums;
        }

        /* 3. Comparateur Satisfaction vs Moyenne Clinique */
        .sat-item {
            margin-bottom: 13px;
        }

        .sat-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.86rem;
            margin-bottom: 5px;
        }

        .sat-title {
            font-weight: 600;
            color: var(--text-primary);
        }

        .sat-scores {
            font-variant-numeric: tabular-nums;
            font-size: 0.82rem;
        }

        .sat-track {
            position: relative;
            height: 10px;
            background: var(--bg-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: 999px;
        }

        .sat-fill {
            height: 100%;
            border-radius: 999px;
        }

        .sat-ref-tick {
            position: absolute;
            top: -4px;
            width: 3px;
            height: 16px;
            background: #0F172A;
            border-radius: 2px;
        }

        /* Cartes KPI & Diagnostic */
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
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 2px;
        }

        .kpi-val {
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .kpi-card-row {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            padding: 15px 18px;
            height: 100%;
        }

        .kpi-card-title {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--text-muted);
            margin-bottom: 4px;
        }

        .kpi-card-number {
            font-size: 1.45rem;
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
            padding: 18px 20px;
            margin-bottom: 16px;
        }

        .diag-kicker {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }

        .diag-main {
            font-size: 1.7rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 4px;
        }

        .diag-desc {
            font-size: 0.89rem;
            color: var(--text-secondary);
            margin-bottom: 12px;
        }

        .diag-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            padding-top: 10px;
            border-top: 1px solid rgba(15, 23, 42, 0.1);
            font-size: 0.86rem;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
        }

        .prob-row {
            margin-bottom: 13px;
        }

        .prob-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            font-size: 0.88rem;
            margin-bottom: 5px;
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
            grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
            gap: 10px;
            margin-top: 8px;
        }

        .fe-chip {
            background: var(--bg-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 9px 11px;
        }

        .fe-chip-name {
            font-size: 0.74rem;
            color: var(--text-muted);
            font-weight: 600;
        }

        .fe-chip-val {
            font-size: 0.98rem;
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
                font-size: 1.3rem;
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


@st.cache_data(show_spinner=False)
def load_reference_cohort() -> tuple[pd.DataFrame | None, dict]:
    if not DATASET_PATH.exists():
        return None, {
            "n_patients": 2000,
            "satisfaction_means": DEFAULT_CLINIC_SATISFACTION,
            "medicare_median_cost": 270.0,
            "others_median_cost": 1050.0,
            "churn_rate": 68.0,
        }

    df_ref = pd.read_csv(DATASET_PATH)
    sat_means = {
        col: float(df_ref[col].mean())
        for col in DEFAULT_CLINIC_SATISFACTION
        if col in df_ref.columns
    }
    med_mask = df_ref["Insurance_Type"] == "Medicare"
    stats = {
        "n_patients": int(len(df_ref)),
        "satisfaction_means": sat_means or DEFAULT_CLINIC_SATISFACTION,
        "medicare_median_cost": float(df_ref.loc[med_mask, "Avg_Out_Of_Pocket_Cost"].median()) if med_mask.any() else 270.0,
        "others_median_cost": float(df_ref.loc[~med_mask, "Avg_Out_Of_Pocket_Cost"].median()) if (~med_mask).any() else 1050.0,
        "churn_rate": float(df_ref["Churned"].mean() * 100.0) if "Churned" in df_ref.columns else 68.0,
    }
    return df_ref, stats


def find_similar_patients(patient_row: dict, df_ref: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    cost_diff = np.abs(df_ref["Avg_Out_Of_Pocket_Cost"] - float(patient_row["Avg_Out_Of_Pocket_Cost"])) / 1980.0
    age_diff = np.abs(df_ref["Age"] - float(patient_row["Age"])) / 72.0
    visit_diff = np.abs(df_ref["Visits_Last_Year"] - float(patient_row["Visits_Last_Year"])) / 15.0

    ref_sat = df_ref[list(DEFAULT_CLINIC_SATISFACTION.keys())].mean(axis=1)
    pat_sat = np.mean([float(patient_row[c]) for c in DEFAULT_CLINIC_SATISFACTION])
    sat_diff = np.abs(ref_sat - pat_sat) / 4.0

    spec_penalty = (df_ref["Specialty"] != str(patient_row["Specialty"])).astype(float) * 0.22
    bill_penalty = (df_ref["Billing_Issues"] != int(patient_row["Billing_Issues"])).astype(float) * 0.12
    churn_penalty = (df_ref["Churned"] != int(patient_row["Churned"])).astype(float) * 0.10

    distance = (
        0.46 * cost_diff
        + 0.14 * age_diff
        + 0.10 * visit_diff
        + 0.10 * sat_diff
        + spec_penalty
        + bill_penalty
        + churn_penalty
    )
    similarity_pct = np.clip((1.0 - distance) * 100.0, 0.0, 99.9)

    nearest_idx = np.argsort(np.asarray(distance))[:top_k]
    neighbors = df_ref.iloc[nearest_idx].copy()
    neighbors["Similarite (%)"] = np.round(np.asarray(similarity_pct)[nearest_idx], 1)
    neighbors["Specialite_FR"] = neighbors["Specialty"].map(lambda s: SPECIALTY_META.get(s, {"fr": s})["fr"])
    neighbors["Statut_Retention"] = np.where(neighbors["Churned"] == 1, "Parti (Churned)", "Actif")

    cols = [
        "PatientID",
        "Similarite (%)",
        "Insurance_Type",
        "Avg_Out_Of_Pocket_Cost",
        "Age",
        "Specialite_FR",
        "State",
        "Visits_Last_Year",
        "Statut_Retention",
    ]
    existing_cols = [c for c in cols if c in neighbors.columns]
    out = neighbors[existing_cols].rename(
        columns={
            "Insurance_Type": "Assurance réelle",
            "Avg_Out_Of_Pocket_Cost": "Reste à charge ($)",
            "Age": "Âge",
            "Specialite_FR": "Spécialité",
            "State": "État",
            "Visits_Last_Year": "Visites/an",
            "Statut_Retention": "Rétention",
        }
    )
    return out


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


def build_admission_ticket_text(patient_dict: dict, row_res: pd.Series, prob_dict: dict) -> bytes:
    spec_fr = SPECIALTY_META.get(patient_dict["Specialty"], {"fr": patient_dict["Specialty"]})["fr"]
    state_full = f"{patient_dict['State']} ({STATE_NAMES.get(patient_dict['State'], patient_dict['State'])})"
    lines = [
        "==============================================================",
        "   FICHE DE QUALIFICATION D'ASSURANCE & D'ADMISSION PATIENT   ",
        "==============================================================",
        f"Horodatage simulation : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "[1] IDENTITE ADMINISTRATIVE & RATTACHEMENT CLINIQUE",
        f"  - Age / Genre         : {patient_dict['Age']} ans | {GENDER_LABELS.get(patient_dict['Gender'], patient_dict['Gender'])}",
        f"  - Etat de residence   : {state_full} (Distance : {patient_dict['Distance_To_Facility_Miles']:.1f} miles)",
        f"  - Service medical     : {spec_fr} ({patient_dict['Specialty']})",
        f"  - Anciennete suivi    : {patient_dict['Tenure_Months']} mois",
        "",
        "[2] PARCOURS DE SOINS, FACTURATION & RETENTION",
        f"  - Reste a charge moy. : ${patient_dict['Avg_Out_Of_Pocket_Cost']:.2f}",
        f"  - Litige facturation  : {'Oui (1)' if patient_dict['Billing_Issues'] == 1 else 'Non (0)'}",
        f"  - Visites (12 mois)   : {patient_dict['Visits_Last_Year']} | RDV manques : {patient_dict['Missed_Appointments']}",
        f"  - Derniere visite     : il y a {patient_dict['Days_Since_Last_Visit']} jours | Orientations : {patient_dict['Referrals_Made']}",
        f"  - Portail numerique   : {'Actif (1)' if patient_dict['Portal_Usage'] == 1 else 'Inactif (0)'}",
        f"  - Statut retention    : {'Parti / Churned (1)' if patient_dict['Churned'] == 1 else 'Patient actif (0)'}",
        "",
        "[3] QUALITE PERCUE (SUR 5.0)",
        f"  - Globale : {patient_dict['Overall_Satisfaction']:.1f} | Attente : {patient_dict['Wait_Time_Satisfaction']:.1f} | Equipe : {patient_dict['Staff_Satisfaction']:.1f} | Praticien : {patient_dict['Provider_Rating']:.1f}",
        "",
        "[4] PREDICTION DU RESEAU TENSORFLOW ANN",
        f"  - Regime predit (Top-1) : {row_res['Assurance_Predite_Top1']} ({row_res['Confiance_Top1 (%)']:.2f} %)",
        f"  - Second choix (Top-2)  : {row_res['Second_Choix_Top2']} (Couverture Top-2 : {row_res['Cumul_Top2 (%)']:.2f} %)",
        "  - Detail des probabilites :",
    ]
    for cname, pct in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"      * {cname:<10} : {pct:6.2f} %")
    lines.append("==============================================================")
    return "\n".join(lines).encode("utf-8")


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


def render_ehr_patient_header(patient: dict) -> None:
    spec_info = SPECIALTY_META.get(
        patient["Specialty"],
        {"fr": patient["Specialty"], "code": "CLNQ", "accent": "#1D4ED8", "bg": "#EFF6FF"},
    )
    gender_fr = "Femme" if patient["Gender"] == "Female" else "Homme"
    state_fr = STATE_NAMES.get(patient["State"], patient["State"])

    pills = []
    if int(patient["Billing_Issues"]) == 1:
        pills.append('<span class="clinical-pill pill-danger">⚠ Litige facturation</span>')
    else:
        pills.append('<span class="clinical-pill pill-ok">✓ Facturation conforme</span>')

    if int(patient["Days_Since_Last_Visit"]) > 365:
        pills.append(f'<span class="clinical-pill pill-warn">⏱ Sans visite ({patient["Days_Since_Last_Visit"]} j)</span>')
    else:
        pills.append(f'<span class="clinical-pill pill-info">Suivi à {patient["Days_Since_Last_Visit"]} j</span>')

    if int(patient["Missed_Appointments"]) >= 3:
        pills.append(f'<span class="clinical-pill pill-warn">Absentéisme ({patient["Missed_Appointments"]} RDV)</span>')

    if int(patient["Churned"]) == 1:
        pills.append('<span class="clinical-pill pill-danger">Décrochage (Churned)</span>')
    else:
        pills.append('<span class="clinical-pill pill-ok">Patient fidélisé</span>')

    if int(patient["Portal_Usage"]) == 1:
        pills.append('<span class="clinical-pill pill-info">Portail e-Santé actif</span>')

    st.html(
        f"""
        <div class="ehr-banner">
            <div class="ehr-left">
                <div class="ehr-spec-badge" style="background:{spec_info['bg']};color:{spec_info['accent']};border:1px solid {spec_info['accent']}33;">
                    {spec_info['code']}
                </div>
                <div>
                    <div class="ehr-patient-title">
                        Dossier {spec_info['fr']} — {patient['Age']} ans ({gender_fr})
                    </div>
                    <div class="ehr-patient-meta">
                        Résidence : <strong>{patient['State']} ({state_fr})</strong> &nbsp;|&nbsp;
                        Ancienneté : <strong>{patient['Tenure_Months']} mois</strong> &nbsp;|&nbsp;
                        Distance clinique : <strong>{patient['Distance_To_Facility_Miles']:.1f} mi</strong> &nbsp;|&nbsp;
                        Visites/an : <strong>{patient['Visits_Last_Year']}</strong>
                    </div>
                </div>
            </div>
            <div class="ehr-alerts">
                {''.join(pills)}
            </div>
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
            <div class="diag-kicker" style="color:{tok['fg']};">Couverture santé prédite (Top-1)</div>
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


def render_cost_positioning_gauge(cost_val: float, med_median: float, others_median: float) -> None:
    pos_pct = max(0.5, min(99.5, (cost_val / 2000.0) * 100.0))
    if cost_val <= 500.0:
        explanation = (
            f"À <strong>{cost_val:.2f} $</strong>, le reste à charge se situe sous le <strong>plafond critique de 500 $</strong> "
            f"(médiane Medicare de la cohorte : <strong>{med_median:.0f} $</strong>). C'est le marqueur économique principal "
            f"qui distingue les assurés <strong>Medicare</strong> (&gt; 92 % de sensibilité)."
        )
    else:
        ecart = cost_val - 500.0
        explanation = (
            f"À <strong>{cost_val:.2f} $</strong> (<strong>+{ecart:.0f} $</strong> au-dessus du plafond Medicare de 500 $), "
            f"le dossier s'inscrit dans la plage haute des régimes <strong>Private, Self-Pay et Medicaid</strong> "
            f"(médiane hors Medicare : <strong>{others_median:.0f} $</strong>)."
        )

    st.html(
        f"""
        <div class="surface-card">
            <div class="section-label">Positionnement financier du Reste à Charge (0 $ → 2 000 $)</div>
            <div class="gauge-scale-labels">
                <span>0 $</span>
                <span style="color:#0369A1;font-weight:700;">Seuil Medicare : 500 $</span>
                <span>1 000 $</span>
                <span>1 500 $</span>
                <span>2 000 $+</span>
            </div>
            <div class="gauge-track">
                <div class="gauge-zone-medicare">Zone Medicare (&le; 500 $)</div>
                <div class="gauge-zone-others">Plage Medicaid / Private / Self-Pay (médiane ~{others_median:.0f} $)</div>
                <div class="gauge-pin" style="left:{pos_pct:.2f}%;" title="Patient : {cost_val:.2f} $"></div>
            </div>
            <div class="gauge-note">
                <strong>Repère patient ({cost_val:.2f} $) :</strong> {explanation}
            </div>
        </div>
        """
    )


def render_satisfaction_comparator(patient: dict, clinic_means: dict) -> None:
    items_html = [
        '<div class="surface-card">',
        '<div class="section-label">Qualité perçue face à la moyenne de l\'établissement (barre noire = moyenne clinique)</div>',
    ]
    for col_key, label_fr in SATISFACTION_LABELS.items():
        pat_val = float(patient[col_key])
        ref_val = float(clinic_means.get(col_key, 3.4))
        delta = pat_val - ref_val
        fill_pct = max(0.0, min(100.0, (pat_val / 5.0) * 100.0))
        ref_pct = max(0.0, min(99.0, (ref_val / 5.0) * 100.0))

        if delta >= 0.2:
            bar_color = "#059669"
            delta_str = f"<span style='color:#047857;font-weight:700;'>+{delta:.2f} vs clinique</span>"
        elif delta <= -0.2:
            bar_color = "#D97706"
            delta_str = f"<span style='color:#B45309;font-weight:700;'>{delta:.2f} vs clinique</span>"
        else:
            bar_color = "#0284C7"
            delta_str = f"<span style='color:#475569;font-weight:600;'>{delta:+.2f} (proche moy.)</span>"

        items_html.append(
            f"""
            <div class="sat-item">
                <div class="sat-head">
                    <span class="sat-title">{label_fr}</span>
                    <span class="sat-scores"><strong>{pat_val:.1f}</strong> / 5.0 &nbsp;({delta_str})</span>
                </div>
                <div class="sat-track">
                    <div class="sat-fill" style="width:{fill_pct:.1f}%;background:{bar_color};"></div>
                    <div class="sat-ref-tick" style="left:{ref_pct:.1f}%;" title="Moyenne clinique : {ref_val:.2f}/5"></div>
                </div>
            </div>
            """
        )
    items_html.append("</div>")
    st.html("".join(items_html))


def render_probability_bars(prob_map: dict[str, float]) -> None:
    sorted_probs = sorted(prob_map.items(), key=lambda item: item[1], reverse=True)
    rows_html = ['<div class="surface-card"><div class="section-label">Probabilités prédites par régime d\'assurance</div>']
    for cname, pct in sorted_probs:
        tok = INSURANCE_TOKENS.get(cname, {"title": cname, "short": "", "bar": "#1D4ED8"})
        clamped = max(0.0, min(100.0, pct))
        rows_html.append(
            f"""
            <div class="prob-row">
                <div class="prob-head">
                    <span class="prob-name">{tok['title']} <span style="font-weight:400;color:#475569;font-size:0.82rem;">— {tok['short']}</span></span>
                    <span class="prob-pct">{pct:.2f} %</span>
                </div>
                <div class="prob-track">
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
df_cohort, cohort_stats = load_reference_cohort()

with st.sidebar:
    st.markdown("### 🏥 Référentiel Modèle")
    if missing_artifacts:
        st.error(f"Fichiers manquants : {', '.join(missing_artifacts)}")
    else:
        model_title = metadata.get("best_model_name", "ANN TensorFlow Régularisé")
        input_dim = metadata.get("input_dim", 39)
        st.html('<span class="status-pill-ok">● Système TensorFlow actif</span>')
        st.markdown(f"**{model_title}**")
        st.caption(f"Vecteur d'entrée : `{input_dim}` variables prétraitées sans fuite de données.")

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
                        <div class="kpi-label">Top-1 Accuracy</div>
                        <div class="kpi-val">{acc_val:.2f} %</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Top-2 Accuracy</div>
                        <div class="kpi-val">70.50 %</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">ROC-AUC (OvR)</div>
                        <div class="kpi-val">{auc_val:.4f}</div>
                    </div>
                    <div class="kpi-box">
                        <div class="kpi-label">Log Loss</div>
                        <div class="kpi-val">{ll_val:.4f}</div>
                    </div>
                </div>
                """
            )

    st.divider()
    st.markdown("#### Régimes d'assurance US")
    for cname, tok in INSURANCE_TOKENS.items():
        st.html(
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:4px;font-size:0.86rem;'>"
            f"<span style='width:10px;height:10px;border-radius:50%;background:{tok['bar']};display:inline-block;'></span>"
            f"<strong>{cname}</strong> — <span style='color:#475569;'>{tok['short']}</span>"
            f"</div>"
        )

    st.divider()
    st.download_button(
        label="📥 Télécharger un gabarit CSV (5 dossiers)",
        data=build_template_csv_bytes(),
        file_name="gabarit_admission_patients.csv",
        mime="text/csv",
        width="stretch",
    )

st.html(
    f"""
    <div class="app-header">
        <div>
            <span class="app-eyebrow"><h1>Portail Revenue Cycle &amp; Admission Hospitalière</h1></span>
            <h1 class="app-title">Qualification de la Couverture Santé Patient (TensorFlow ANN)</h1>
            <p class="app-subtitle">
                Analyse médico-administrative individuelle et traitement de cohortes CSV adossés aux {cohort_stats['n_patients']:,} dossiers de référence.
            </p>
        </div>
        <div class="cohort-chip-group">
            <div class="cohort-chip">
                <div class="cohort-chip-lbl">Cohorte référence</div>
                <div class="cohort-chip-val">{cohort_stats['n_patients']:,} patients</div>
            </div>
            <div class="cohort-chip">
                <div class="cohort-chip-lbl">Médiane Medicare</div>
                <div class="cohort-chip-val">{cohort_stats['medicare_median_cost']:.0f} $</div>
            </div>
            <div class="cohort-chip">
                <div class="cohort-chip-lbl">Médiane Hors Medicare</div>
                <div class="cohort-chip-val">{cohort_stats['others_median_cost']:.0f} $</div>
            </div>
        </div>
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
        "🩺 Dossier d'admission patient",
        "📊 Analyse de cohorte & Import CSV",
        "📘 Référentiel médico-administratif",
    ]
)

with tab_single:
    st.markdown("##### Charger un dossier clinique type")
    p_col1, p_col2, p_col3 = st.columns(3)
    if p_col1.button("Cas clinique Medicare (Cardiologie, 185 $)", width="stretch"):
        apply_profile_to_state(PRESET_PROFILES["medicare_typique"])
    if p_col2.button("Cas reste à charge élevé & litige (1 680 $)", width="stretch"):
        apply_profile_to_state(PRESET_PROFILES["cout_eleve"])
    if p_col3.button("Tirer un dossier réel de la cohorte", width="stretch", disabled=df_cohort is None):
        if df_cohort is not None:
            rnd_row = df_cohort.sample(1).iloc[0]
            int_fields = {
                "Age",
                "Tenure_Months",
                "Visits_Last_Year",
                "Missed_Appointments",
                "Days_Since_Last_Visit",
                "Billing_Issues",
                "Portal_Usage",
                "Referrals_Made",
                "Churned",
            }
            sampled = {
                c: (int(rnd_row[c]) if c in int_fields else (float(rnd_row[c]) if c in NUMERIC_COLUMNS else str(rnd_row[c])))
                for c in REQUIRED_COLUMNS
            }
            apply_profile_to_state(sampled)
            if "Insurance_Type" in rnd_row:
                st.toast(f"Dossier {rnd_row.get('PatientID', '')} chargé — Assurance réelle : {rnd_row['Insurance_Type']}")

    with st.form("single_patient_form", border=True):
        st.html('<div class="section-label">1. Admission, Démographie & Service de rattachement</div>')
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Âge à l'admission (Age)", min_value=0, max_value=120, step=1, key="inp_Age")
        gender = c2.selectbox(
            "Genre administratif (Gender)",
            options=GENDER_OPTIONS,
            format_func=lambda g: GENDER_LABELS.get(g, g),
            key="inp_Gender",
        )
        state = c3.selectbox(
            "État de résidence US (State)",
            options=STATE_OPTIONS,
            format_func=lambda s: f"{s} — {STATE_NAMES.get(s, s)}",
            key="inp_State",
        )
        specialty = c4.selectbox(
            "Service médical (Specialty)",
            options=SPECIALTY_OPTIONS,
            format_func=lambda sp: f"{SPECIALTY_META.get(sp, {'fr': sp})['fr']} ({sp})",
            key="inp_Specialty",
        )

        c5, c6, c7, c8 = st.columns(4)
        tenure = c5.number_input("Ancienneté de suivi en mois (Tenure_Months)", min_value=0, max_value=240, step=1, key="inp_Tenure_Months")
        distance = c6.number_input(
            "Distance domicile – clinique en miles",
            min_value=0.0,
            max_value=200.0,
            step=0.5,
            format="%.1f",
            key="inp_Distance_To_Facility_Miles",
        )
        portal = c7.selectbox(
            "Portail patient e-Santé (Portal_Usage)",
            options=[0, 1],
            format_func=lambda v: "1 — Compte portail actif" if v == 1 else "0 — Non inscrit",
            key="inp_Portal_Usage",
        )
        churned = c8.selectbox(
            "Rétention établissement (Churned)",
            options=[0, 1],
            format_func=lambda v: "1 — Patient parti (Churned)" if v == 1 else "0 — Patient actif",
            key="inp_Churned",
        )

        st.html('<div class="section-label" style="margin-top:12px;">2. Couverture financière, Facturation & Assiduité</div>')
        f1, f2, f3, f4 = st.columns(4)
        cost = f1.number_input(
            "Reste à charge moyen facturé ($)",
            min_value=0.0,
            max_value=10000.0,
            step=10.0,
            format="%.2f",
            help="Avg_Out_Of_Pocket_Cost : variable la plus discriminante (seuil Medicare <= 500 $).",
            key="inp_Avg_Out_Of_Pocket_Cost",
        )
        billing = f2.selectbox(
            "Incident de facturation (Billing_Issues)",
            options=[0, 1],
            format_func=lambda v: "1 — Litige / rejet signalé" if v == 1 else "0 — Facturation sans incident",
            key="inp_Billing_Issues",
        )
        visits = f3.number_input("Consultations honorées / 12 mois", min_value=0, max_value=100, step=1, key="inp_Visits_Last_Year")
        missed = f4.number_input("Rendez-vous non honorés (Missed)", min_value=0, max_value=50, step=1, key="inp_Missed_Appointments")

        f5, f6, _, _ = st.columns(4)
        days_last = f5.number_input("Délai depuis dernière venue (jours)", min_value=0, max_value=3650, step=1, key="inp_Days_Since_Last_Visit")
        referrals = f6.number_input("Orientations vers spécialiste (Referrals)", min_value=0, max_value=20, step=1, key="inp_Referrals_Made")

        st.html('<div class="section-label" style="margin-top:12px;">3. Évaluation de la qualité perçue (note sur 5.0)</div>')
        s1, s2, s3, s4 = st.columns(4)
        sat_overall = s1.slider("Satisfaction globale", min_value=1.0, max_value=5.0, step=0.1, key="inp_Overall_Satisfaction")
        sat_wait = s2.slider("Délai d'attente en salle", min_value=1.0, max_value=5.0, step=0.1, key="inp_Wait_Time_Satisfaction")
        sat_staff = s3.slider("Qualité d'accueil & équipe", min_value=1.0, max_value=5.0, step=0.1, key="inp_Staff_Satisfaction")
        sat_provider = s4.slider("Évaluation médicale praticien", min_value=1.0, max_value=5.0, step=0.1, key="inp_Provider_Rating")

        submitted = st.form_submit_button("Analyser le dossier patient avec TensorFlow", type="primary", width="stretch")

    current_patient = {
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
    single_payload = pd.DataFrame([current_patient])

    if submitted or "last_single_result" not in st.session_state:
        pred_df, fe_single = prepare_and_predict(single_payload, model, bundle)
        st.session_state["last_single_result"] = (pred_df, fe_single, current_patient)

    pred_df, fe_single, analyzed_patient = st.session_state["last_single_result"]
    row0 = pred_df.iloc[0]
    prob_dict = {cname: float(row0[f"Prob_{cname} (%)"]) for cname in class_names}
    med_prob = prob_dict.get("Medicare", 0.0)

    # 1. Bandeau Bracelet Dossier Patient (EHR)
    render_ehr_patient_header(analyzed_patient)

    res_left, res_right = st.columns([1.15, 1.0], gap="large")
    with res_left:
        render_prediction_banner(
            pred_cls=str(row0["Assurance_Predite_Top1"]),
            conf_pct=float(row0["Confiance_Top1 (%)"]),
            second_cls=str(row0["Second_Choix_Top2"]),
            top2_cumul=float(row0["Cumul_Top2 (%)"]),
            med_prob=med_prob,
        )

        # 2. Jauge explicative du Reste à Charge (0 -> 2000 $)
        render_cost_positioning_gauge(
            cost_val=float(analyzed_patient["Avg_Out_Of_Pocket_Cost"]),
            med_median=cohort_stats["medicare_median_cost"],
            others_median=cohort_stats["others_median_cost"],
        )

        if "Log_Out_Of_Pocket_Cost" in fe_single.columns:
            fe0 = fe_single.iloc[0]
            st.html(
                f"""
                <div class="surface-card">
                    <div class="section-label">Indicateurs dérivés du dossier (Feature Engineering)</div>
                    <div class="fe-chip-grid">
                        <div class="fe-chip">
                            <div class="fe-chip-name">Coût / Visite</div>
                            <div class="fe-chip-val">{fe0['Cost_Per_Visit']:.2f} $</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Log(1 + Coût)</div>
                            <div class="fe-chip-val">{fe0['Log_Out_Of_Pocket_Cost']:.3f}</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Taux d'absentéisme</div>
                            <div class="fe-chip-val">{fe0['Missed_Appointment_Rate'] * 100:.1f} %</div>
                        </div>
                        <div class="fe-chip">
                            <div class="fe-chip-name">Indice Âge × Coût</div>
                            <div class="fe-chip-val">{fe0['Age_x_Cost']:.1f}</div>
                        </div>
                    </div>
                </div>
                """
            )

    with res_right:
        render_probability_bars(prob_dict)

        # 3. Comparateur visuel des 4 notes de satisfaction vs moyenne clinique
        render_satisfaction_comparator(
            patient=analyzed_patient,
            clinic_means=cohort_stats["satisfaction_means"],
        )

        # 6. Export fiche d'admission individuelle
        st.download_button(
            label="📄 Télécharger la fiche synthèse d'admission (.txt)",
            data=build_admission_ticket_text(analyzed_patient, row0, prob_dict),
            file_name="fiche_qualification_patient.txt",
            mime="text/plain",
            width="stretch",
        )

    # 4. Module Dossiers similaires dans la base
    if df_cohort is not None:
        st.markdown("#### 🔎 Dossiers patients les plus proches dans la cohorte hospitalière")
        neighbors_df = find_similar_patients(analyzed_patient, df_cohort, top_k=5)
        if "Assurance réelle" in neighbors_df.columns:
            counts_str = ", ".join(
                f"{k} ({v})" for k, v in neighbors_df["Assurance réelle"].value_counts().items()
            )
            st.caption(
                f"Comparaison multicritère sur les {cohort_stats['n_patients']:,} dossiers de référence — "
                f"Régimes réels observés parmi les 5 plus proches voisins : **{counts_str}**."
            )
        st.dataframe(neighbors_df, width="stretch", hide_index=True)

with tab_batch:
    up_col, demo_col = st.columns([1.55, 1.0], gap="large")
    with up_col:
        uploaded_csv = st.file_uploader(
            "Importer une cohorte de patients au format CSV (séparateur `,` ou `;`)",
            type=["csv"],
            help="Les 18 colonnes explicatives sont requises. Les colonnes PatientID et Insurance_Type sont reconnues automatiquement.",
        )
    with demo_col:
        st.html("<div style='height:18px;'></div>")
        use_local_sample = st.button(
            "🧪 Charger une cohorte test de 50 patients",
            width="stretch",
            disabled=df_cohort is None,
        )

    batch_input_df = None
    source_caption = ""

    if uploaded_csv is not None:
        raw_bytes = uploaded_csv.getvalue()
        try:
            batch_input_df = pd.read_csv(io.BytesIO(raw_bytes), sep=None, engine="python")
            source_caption = f"Cohorte importée : `{uploaded_csv.name}` ({len(batch_input_df)} dossiers)"
        except Exception as exc:
            st.error(f"Erreur de lecture du fichier CSV : {exc}")
    elif use_local_sample and df_cohort is not None:
        st.session_state["demo_batch_df"] = df_cohort.sample(50, random_state=42).reset_index(drop=True)

    if batch_input_df is None and "demo_batch_df" in st.session_state:
        batch_input_df = st.session_state["demo_batch_df"]
        source_caption = "Cohorte de démonstration : `patient_churn_dataset.csv` (50 patients tirés aléatoirement)"

    if batch_input_df is None:
        st.html(
            """
            <div class="empty-state">
                <h4 style="margin:0 0 6px 0;">Aucune cohorte CSV chargée</h4>
                <p style="margin:0;font-size:0.92rem;">
                    Importez votre fichier CSV ci-dessus, téléchargez le gabarit dans la barre latérale ou cliquez sur
                    <strong>Charger une cohorte test de 50 patients</strong>.
                </p>
            </div>
            """
        )
    else:
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in batch_input_df.columns]
        if missing_cols:
            st.error(
                f"Schéma CSV incomplet — {len(missing_cols)} colonne(s) manquante(s) : "
                f"`{', '.join(missing_cols)}`. Consultez le **Référentiel médico-administratif**."
            )
        elif batch_input_df.empty:
            st.warning("Le fichier CSV importé est vide.")
        else:
            with st.spinner("Qualification TensorFlow de la cohorte en cours..."):
                batch_results, _ = prepare_and_predict(batch_input_df, model, bundle)

            st.caption(source_caption)

            k1, k2, k3, k4 = st.columns(4)
            total_rows = len(batch_results)
            top_regime = batch_results["Assurance_Predite_Top1"].value_counts().idxmax()
            top_regime_cnt = int(batch_results["Assurance_Predite_Top1"].value_counts().max())
            mean_cost_batch = float(pd.to_numeric(batch_input_df["Avg_Out_Of_Pocket_Cost"], errors="coerce").mean())

            with k1:
                churn_share = float(pd.to_numeric(batch_input_df["Churned"], errors="coerce").mean() * 100.0)
                render_kpi_card("Dossiers qualifiés", f"{total_rows}", f"Taux de churn cohorte : {churn_share:.1f} %")
            with k2:
                render_kpi_card("Régime dominant prédit", top_regime, f"{top_regime_cnt} dossiers ({top_regime_cnt / total_rows * 100:.1f} %)")
            with k3:
                litiges_cnt = int((pd.to_numeric(batch_input_df["Billing_Issues"], errors="coerce") == 1).sum())
                render_kpi_card("Reste à charge moyen", f"{mean_cost_batch:.0f} $", f"Litiges facturation : {litiges_cnt} dossier(s)")
            with k4:
                if "Concordance" in batch_results.columns:
                    exact_rate = (batch_results["Concordance"] == "Exact (Top-1)").mean() * 100.0
                    top2_rate = batch_results["Concordance"].isin(["Exact (Top-1)", "Présent dans Top-2"]).mean() * 100.0
                    render_kpi_card("Concordance réelle (Top-1)", f"{exact_rate:.1f} %", f"Couverture Top-2 : {top2_rate:.1f} %")
                else:
                    med_share = (batch_results.get("Segment_Medicare", pd.Series()) == "Medicare").mean() * 100.0
                    render_kpi_card("Orientation Medicare", f"{med_share:.1f} %", "Probabilité Medicare >= 50 %")

            st.html("<div style='height:10px;'></div>")

            dist_counts = batch_results["Assurance_Predite_Top1"].value_counts().reindex(class_names, fill_value=0)
            dist_pct = {cname: float(dist_counts[cname]) / total_rows * 100.0 for cname in class_names}

            b_left, b_right = st.columns([1.0, 1.85], gap="large")
            with b_left:
                sorted_dist = sorted(dist_pct.items(), key=lambda x: x[1], reverse=True)
                bars_html = ['<div class="surface-card"><div class="section-label">Répartition des couvertures prédites</div>']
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
                    "Filtrer la liste par régime prédit",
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
                    label=f"📥 Exporter le rapport CSV ({len(batch_results)} dossiers)",
                    data=full_export.to_csv(index=False).encode("utf-8-sig"),
                    file_name="rapport_qualification_assurance.csv",
                    mime="text/csv",
                    type="primary",
                    width="stretch",
                )

                st.dataframe(filtered_results, width="stretch", hide_index=True, height=310)

            # 5. Vue analytique Spécialités médicales & États US
            st.markdown("#### 🏥 Ventilation hospitalière par Service médical et État US")
            merged_cohort = batch_input_df[REQUIRED_COLUMNS].reset_index(drop=True).copy()
            for num_col in ("Age", "Avg_Out_Of_Pocket_Cost", "Overall_Satisfaction", "Churned"):
                merged_cohort[num_col] = pd.to_numeric(merged_cohort[num_col], errors="coerce")
            merged_cohort["Pred_Top1"] = batch_results["Assurance_Predite_Top1"].values

            ana_left, ana_right = st.columns([1.25, 1.0], gap="large")
            with ana_left:
                spec_summary = (
                    merged_cohort.groupby("Specialty", as_index=False)
                    .agg(
                        Patients=("Age", "count"),
                        Cout_Moyen=("Avg_Out_Of_Pocket_Cost", "mean"),
                        Satisfaction=("Overall_Satisfaction", "mean"),
                        Churn_Pct=("Churned", lambda s: s.mean() * 100.0),
                        Regime_Dominant=("Pred_Top1", lambda s: s.value_counts().idxmax()),
                    )
                    .sort_values("Patients", ascending=False)
                )
                spec_summary["Service médical"] = spec_summary["Specialty"].map(
                    lambda sp: f"{SPECIALTY_META.get(sp, {'fr': sp})['fr']} ({sp})"
                )
                spec_summary["Reste à charge moy. ($)"] = spec_summary["Cout_Moyen"].fillna(0.0).round(0).astype(int)
                spec_summary["Satisfaction (/5)"] = spec_summary["Satisfaction"].fillna(0.0).round(2)
                spec_summary["Churn (%)"] = spec_summary["Churn_Pct"].fillna(0.0).round(1)
                display_spec = spec_summary[
                    [
                        "Service médical",
                        "Patients",
                        "Regime_Dominant",
                        "Reste à charge moy. ($)",
                        "Satisfaction (/5)",
                        "Churn (%)",
                    ]
                ].rename(columns={"Regime_Dominant": "Régime dominant"})
                st.dataframe(display_spec, width="stretch", hide_index=True)

            with ana_right:
                state_grp = (
                    merged_cohort.groupby("State", as_index=False)
                    .agg(
                        Patients=("Age", "count"),
                        Cout_Moyen=("Avg_Out_Of_Pocket_Cost", "mean"),
                        Part_Medicare=("Pred_Top1", lambda s: (s == "Medicare").mean() * 100.0),
                    )
                    .sort_values("Patients", ascending=False)
                )
                max_state_cnt = max(1, int(state_grp["Patients"].max()))
                st_html = ['<div class="surface-card"><div class="section-label">Répartition géographique (États US)</div>']
                for _, srow in state_grp.iterrows():
                    scode = str(srow["State"])
                    sname = STATE_NAMES.get(scode, scode)
                    scnt = int(srow["Patients"])
                    scost = float(srow["Cout_Moyen"])
                    smed = float(srow["Part_Medicare"])
                    bar_w = (scnt / max_state_cnt) * 100.0
                    st_html.append(
                        f"""
                        <div class="prob-row" style="margin-bottom:10px;">
                            <div class="prob-head" style="font-size:0.84rem;">
                                <span class="prob-name">{scode} — {sname}</span>
                                <span class="prob-pct">{scnt} doss. &nbsp;|&nbsp; moy. {scost:.0f} $ &nbsp;|&nbsp; {smed:.0f} % Med.</span>
                            </div>
                            <div class="prob-track" style="height:8px;">
                                <div class="prob-fill" style="width:{bar_w:.1f}%;background:#0F52BA;"></div>
                            </div>
                        </div>
                        """
                    )
                st_html.append("</div>")
                st.html("".join(st_html))

with tab_docs:
    d_col1, d_col2 = st.columns([1.45, 1.0], gap="large")
    with d_col1:
        st.markdown("#### Dictionnaire des 18 variables médico-administratives (format CSV)")
        doc_df = pd.DataFrame(
            COLUMN_DOCUMENTATION,
            columns=["Champ CSV", "Type", "Domaine observé", "Signification clinique / administrative"],
        )
        st.dataframe(doc_df, width="stretch", hide_index=True, height=490)

    with d_col2:
        st.html(
            """
            <div class="surface-card">
                <div class="section-label">Architecture TensorFlow &amp; Prétraitement</div>
                <p style="font-size:0.9rem;color:#334155;line-height:1.55;">
                    L'application exploite la chaîne complète validée dans le notebook :
                </p>
                <ul style="font-size:0.88rem;color:#334155;line-height:1.6;padding-left:18px;">
                    <li><strong>Modèle neuronal :</strong> <code>best_insurance_model_tf.keras</code> (architecture dense régularisée <code>128 → 64 → 32</code>, <code>BatchNormalization</code>, <code>Dropout</code>, pénalité <code>L2</code>, optimiseur <code>AdamW</code>).</li>
                    <li><strong>Prétraitement garanti sans fuite :</strong> <code>insurance_preprocessor.joblib</code> (imputation médiane/mode, <code>StandardScaler</code>, <code>OneHotEncoder</code> et 5 ratios métier).</li>
                </ul>
            </div>
            <div class="surface-card">
                <div class="section-label">Interprétation clinique des scores</div>
                <p style="font-size:0.88rem;color:#334155;line-height:1.6;margin:0;">
                    Les tests d'indépendance ANOVA / Chi-2 menés sur la cohorte de 2 000 patients montrent que le régime fédéral
                    <strong>Medicare</strong> possède une signature tarifaire nette (reste à charge &le; 500 $, détecté à <strong>&gt; 92 % de rappel</strong> et <strong>AUC = 0.871</strong>).
                    Au-delà de 500 $, les couvertures <em>Medicaid</em>, <em>Private</em> et <em>Self-Pay</em> présentant des profils statistiques proches, l'interface expose conjointement le <strong>Top-1</strong> et le <strong>Second choix (Top-2 = 70.5 % de couverture)</strong> ainsi que les <strong>5 dossiers réels les plus similaires</strong>.
                </p>
            </div>
            """
        )
