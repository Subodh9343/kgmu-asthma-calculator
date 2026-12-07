#!/usr/bin/env python3
"""
KGMU Neonatal Asthma Risk Calculator
(Prenatal PM2.5 & NOTCH4 Epigenetic Tool)
=========================================
PhD thesis (KGMU, Lucknow): Prenatal PM2.5 Exposure and NOTCH4 Methylation.

Run with:
    streamlit run app.py

Layout (4 tabs + sidebar + 1-click PDF report)
-----------------------------------------------
Tab 1  Clinical Risk & SHAP   - gauge, inputs, explainability, PDF download
Tab 2  Economic & Policy Burden - Phase 6, hypothetical 0-30% assumption sliders
Tab 3  AI Maternal Counselor   - Google Gemini free-tier educational chatbot
Tab 4  Batch CSV Research Mode - refuses predictions until a trained bundle exists

Two honest operating modes
--------------------------
1. TRAINED MODE - a `model_bundle.joblib` produced by
   `04_MultiModal_SHAP_Prediction/multimodal_shap_model.py --data <real csv>`
   sits in that folder. The app then shows genuine model probabilities and
   genuine SHAP attributions for the entered patient.

2. DEMONSTRATION MODE - no bundle exists yet (cohort data not collected/entered).
   The app still works so clinicians and examiners can see the interface, but it
   is wrapped in an unmistakable banner: the gauge uses transparent,
   literature-directional demo weights and is NOT a validated risk estimate and
   must never be recorded as a study result.

No patient data is fabricated, stored or transmitted: everything is computed in
the browser session only (the Gemini tab sends ONLY the on-screen numbers, and
only when the user supplies their own API key).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE = Path(__file__).resolve().parent
BUNDLE_PATH = BASE.parent / "04_MultiModal_SHAP_Prediction" / "model_bundle.joblib"

# ---------------------------------------------------------------------------
# Lucknow locality centroids for the LIVE AQI lookup (Open-Meteo, free/no key)
# ---------------------------------------------------------------------------
LOCALITY_GEO = {
    "Gomti Nagar": (26.8570, 81.0060),
    "Alambagh": (26.8760, 80.9400),
    "Chowk": (26.8680, 80.9150),
    "Indira Nagar": (26.8720, 80.9330),
    "Lalbagh (study reference site)": (26.8700, 80.9450),
    "Kukrail (study reference site)": (26.9200, 81.0100),
    "Lucknow (city centre)": (26.8467, 80.9462),
}

FEATURE_ORDER = ["pm25_t1", "pm25_t2", "pm25_t3", "meth_M_cg06849931",
                 "qPCR_ddCt_NOTCH4", "family_atopy", "maternal_age_years",
                 "ses_bg_prasad", "household_fuel", "second_hand_smoke",
                 "parity", "birthweight_g", "gestational_age_weeks"]

# Literature-directional demo weights (used ONLY when no trained bundle exists).
# Sign/direction only - magnitudes are illustrative, never a study result.
DEMO_WEIGHTS = {
    "pm25_t1": 0.030, "pm25_t2": 0.022, "pm25_t3": 0.015,
    "meth_M_cg06849931": 1.80, "qPCR_ddCt_NOTCH4": -0.25,
    "family_atopy": 0.60, "household_fuel": 0.30,
    "second_hand_smoke": 0.35, "maternal_age_years": 0.010,
    "ses_bg_prasad": 0.12, "parity": 0.05,
    "birthweight_g": -0.0004, "gestational_age_weeks": -0.04,
}
DEMO_CENTERS = {"maternal_age_years": 26, "birthweight_g": 2850,
                "gestational_age_weeks": 38.2, "meth_M_cg06849931": 0.0,
                "qPCR_ddCt_NOTCH4": 0.0, "pm25_t1": 65, "pm25_t2": 62,
                "pm25_t3": 60, "ses_bg_prasad": 2, "parity": 2}

# NOTCH4 assay reference values (verify against your own lab SOP before release)
METHYLATION_RANGE_HELP = ("cg06849931 methylation percentage as measured in cord "
                          "blood by targeted bisulfite amplicon sequencing (0-100%)")
DDCT_HELP = ("NOTCH4 qPCR expression as delta-delta Ct relative to the calibrator; "
             "higher delta-delta Ct = lower expression (use the scale from your SOP)")

# ---------------------------------------------------------------------------
# Lucknow locality -> illustrative seasonal PM2.5 averages (T1/T2/T3, ug/m3)
# PLACEHOLDERS: replace with CPCB / UP-SPCB monitor or study-site data before
# this dropdown is quoted anywhere. Site names shown because two of them are
# the thesis reference sites (Lalbagh urban vs Kukrail green control).
# ---------------------------------------------------------------------------
LOCALITY_PM25 = {
    "- Manual entry (no auto-fill) -": None,
    "Gomti Nagar": (92.0, 74.0, 68.0),
    "Alambagh": (105.0, 84.0, 76.0),
    "Chowk": (118.0, 92.0, 82.0),
    "Indira Nagar": (96.0, 78.0, 70.0),
    "Lalbagh (study reference site)": (72.4, 68.0, 65.0),
    "Kukrail (study reference site)": (35.0, 37.0, 33.0),
}
LOCALITY_HELP = (
    "ILLUSTRATIVE seasonal averages (T1 winter / T2 pre-monsoon-monsoon / "
    "T3 post-monsoon) to pre-fill the three PM2.5 fields. NOT measured data - "
    "replace with CPCB/UP-SPCB or study-site values before quoting. "
    "Auto-fill only writes when you pick a new locality; you can always edit "
    "the three PM2.5 boxes manually afterwards.")

PRECAUTIONS = [
    "When PM2.5/AQI is high, limit outdoor time; if going out is unavoidable, "
    "wear a well-fitted N95 mask (fit matters more than brand).",
    "Keep indoor air clean: no smoking or incense indoors, ventilate the "
    "kitchen, prefer LPG/clean fuel over biomass/chulha.",
    "Eat a balanced diet rich in fruits, vegetables and folate; take any "
    "supplement only as prescribed by your obstetrician.",
    "Avoid second-hand smoke completely during pregnancy and after delivery.",
    "Attend every antenatal visit; report infant cough, wheeze or breathlessness "
    "to your paediatrician promptly.",
]

# ---------------------------------------------------------------------------
# 1. PWA head tags + responsive "native app" CSS
# ---------------------------------------------------------------------------
PWA_HEAD = """
<link rel="manifest" href="app/static/manifest.json">
<meta name="theme-color" content="#0B5394">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="KGMU Asthma">
<link rel="apple-touch-icon" href="app/static/icon-192.png">
"""

APP_CSS = """
<style>
:root { --kgmu-blue:#0B5394; --kgmu-light:#EAF1F9; }
/* --- top header bar: compact, app-like --- */
header[data-testid="stHeader"] { background:rgba(255,255,255,.92); backdrop-filter:blur(6px); }
#MainMenu, footer { visibility:hidden; }
h1 { letter-spacing:-.5px; }
/* --- sidebar as app drawer --- */
section[data-testid="stSidebar"] { border-right:1px solid #dde5ef; }
section[data-testid="stSidebar"] > div { padding-top:1.1rem; }
/* --- tabs as app nav bar --- */
[data-testid="stTabs"] [role="tablist"] { gap:6px; }
[data-testid="stTabs"] [role="tab"] {
  border-radius:10px 10px 0 0; font-weight:600; background:#f2f6fb;
}
[data-testid="stTabs"] [aria-selected="true"] {
  background:var(--kgmu-blue); color:#fff;
}
[data-testid="stTabs"] [aria-selected="true"] p { color:#fff !important; }
/* --- cards for metrics --- */
div[data-testid="stMetric"] {
  background:#f7fafd; border:1px solid #e3ebf4; border-radius:12px;
  padding:10px 14px;
}
/* --- PDF / primary buttons: full-width touch targets on phones --- */
div.stDownloadButton > button { border-radius:10px; }
/* --- disclaimer / privacy footer block --- */
.kgmu-legal {
  border-left:4px solid var(--kgmu-blue); background:#f7fafd;
  border-radius:0 10px 10px 0; padding:10px 14px; font-size:.82rem;
  color:#334155; margin-top:6px;
}
.kgmu-legal b { color:var(--kgmu-blue); }
/* --- mobile --- */
@media (max-width: 768px) {
  .stApp { padding-top:3.2rem; }
  h1 { font-size:1.45rem !important; }
  h2 { font-size:1.15rem !important; }
  h3 { font-size:1.02rem !important; }
  [data-testid="stTabs"] [role="tablist"] { flex-wrap:wrap; gap:5px; }
  [data-testid="stTabs"] [role="tab"] { flex:1 1 46%; font-size:.82rem; padding:6px 2px; }
  [data-testid="stVerticalBlock"] > div { gap:.45rem; }
  div[data-testid="stMetric"] { padding:8px 10px; }
  div[data-testid="stMetricValue"] { font-size:1.4rem !important; }
  /* prevent iOS auto-zoom on focus (needs >=16px) */
  input, select, textarea { font-size:16px !important; }
  .stButton > button, .stDownloadButton > button { width:100%; min-height:2.6rem; }
  .kgmu-legal { font-size:.76rem; }
}
</style>
"""


def inject_pwa() -> None:
    """Inject PWA manifest/theme tags + the app-like responsive CSS."""
    st.markdown(PWA_HEAD, unsafe_allow_html=True)
    st.markdown(APP_CSS, unsafe_allow_html=True)


INSTALL_STEPS = """
**KGMU Asthma ko phone par app ki tarah install karein**

*Zaroori:* page **`https://`** se khula ho (plain `http://<PC-IP>` par browser
install option chhupa deta hai). Streamlit Cloud ya kisi HTTPS tunnel ka link
use karein.

**Android (Chrome):** ⋮ menu → **"Add to Home screen"** (kabhi **"Install app"**)

**iPhone / iPad (Safari):** **Share** button (□↑) → neeche scroll →
**"Add to Home Screen"** → **Add**

Install ke baad KGMU icon home screen par aayega aur bina address-bar ke khulega.
"""


def install_guide() -> None:
    """Sidebar expander with device-specific 'Add to Home Screen' steps."""
    with st.sidebar.expander("📲 Install as a mobile app"):
        st.markdown(INSTALL_STEPS)


# ---------------------------------------------------------------------------
# 2. Global live air quality - Open-Meteo Air Quality API (free, no API key)
#    https://open-meteo.com/en/docs/air-quality-api
# ---------------------------------------------------------------------------
OPEN_METEO_AQ = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_GEO = "https://geocoding-api.open-meteo.com/v1/search"


@st.cache_data(ttl=900, show_spinner=False)
def geocode_city(name: str) -> list[dict]:
    """Return [{'name','admin1','country','lat','lon'}, ...] for a city query."""
    try:
        r = requests.get(OPEN_METEO_GEO,
                         params={"name": name, "count": 6, "language": "en",
                                 "format": "json"}, timeout=15)
        r.raise_for_status()
        res = r.json().get("results") or []
        return [{"name": d.get("name", ""),
                 "admin1": d.get("admin1", ""),
                 "country": d.get("country", ""),
                 "lat": d["latitude"], "lon": d["longitude"]} for d in res]
    except Exception:
        return []


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_pm25(lat: float, lon: float) -> dict | None:
    """Current PM2.5 / PM10 / US AQI for a coordinate (modelled estimate)."""
    try:
        r = requests.get(
            OPEN_METEO_AQ,
            params={"latitude": lat, "longitude": lon,
                    "current": "pm2_5,pm10,us_aqi", "timezone": "auto"},
            timeout=15)
        r.raise_for_status()
        cur = r.json().get("current") or {}
        pm = cur.get("pm2_5")
        return {"pm2_5": pm, "pm10": cur.get("pm10"),
                "us_aqi": cur.get("us_aqi"), "time": cur.get("time", "?")}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 3. Standard SaMD medical disclaimer + privacy notice (every tab footer)
# ---------------------------------------------------------------------------
def legal_footer(section: str) -> None:
    st.markdown(
        f"""<div class="kgmu-legal">
<b>⚠ Medical disclaimer & privacy notice — {section}</b><br>
<b>Not a medical device.</b> This software is a research prototype / clinical
decision-support tool (SaMD category) intended for research and education only.
It is <b>not</b> cleared or certified by FDA (US), CE/MDR (EU), CDSCO (India) or
any regulator, and must <b>not</b> be used to diagnose, screen, treat, cure,
prevention, or monitor any disease, nor to replace professional clinical
judgement or a qualified healthcare provider's advice. Demonstration-mode
outputs are illustrative and must never be recorded as study results.
<b>Emergency?</b> Contact your local emergency service immediately.<br>
<b>Privacy:</b> All inputs stay in this browser session (RAM) only — nothing is
written to disk or a server; closing the tab erases them. No patient name,
hospital ID, phone number or address is requested or transmitted. Live AQI
requests send only a city/coordinate to Open-Meteo (no personal data). If you
enter your own Gemini API key, only the on-screen numeric values are sent to
Google's Gemini API. Saved cases live in session memory and are exported only
when you click export.
</div>""",
        unsafe_allow_html=True)


def save_case_row(case_id: str, mode: str, source: str, inputs: dict,
                  risk: float, band: str, econ: dict | None) -> dict:
    """Build one anonymized case row (no identifiers ever stored)."""
    row = {"case_id": case_id, "saved_at": dt.datetime.now().isoformat(
        timespec="seconds"), "mode": mode, "source": source,
        "risk_pct": round(float(risk), 1), "risk_band": band,
        "pm25_t1": inputs["pm25_t1"], "pm25_t2": inputs["pm25_t2"],
        "pm25_t3": inputs["pm25_t3"], "meth_pct": inputs["meth"],
        "ddct": inputs["ddct"], "family_atopy": inputs["family_atopy"]}
    if econ:
        row.update(econ)
    return row


def build_case_csv(rows: list[dict]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def build_case_pdf(rows: list[dict]) -> bytes:
    """Landscape A4 table of saved cases (matplotlib PdfPages, no new deps)."""
    from matplotlib.backends.backend_pdf import PdfPages
    buf = io.BytesIO()
    df = pd.DataFrame(rows)
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))   # A4 landscape
        fig.patches.append(Rectangle((0, 0.945), 1, 0.055,
                                     transform=fig.transFigure,
                                     facecolor="#0B5394", edgecolor="none"))
        fig.text(0.03, 0.973, "KGMU Neonatal Asthma Risk Calculator — "
                 "Saved Case History (anonymized)", color="white",
                 fontsize=13, fontweight="bold", va="center")
        fig.text(0.03, 0.905, f"Generated {dt.datetime.now():%d %b %Y %H:%M}  |  "
                 f"{len(rows)} case(s)  |  session-only, anonymized case IDs",
                 fontsize=9, color="#444444")
        if "mode" in df.columns and (df["mode"] == "DEMO").any():
            fig.text(0.03, 0.878, "⚠ Contains DEMONSTRATION-mode rows — NOT study "
                     "results — do not quote in the thesis.", fontsize=9,
                     color="#B22222", fontweight="bold")
        ax = fig.add_axes([0.03, 0.12, 0.94, 0.72])
        ax.axis("off")
        if len(df):
            show = df.head(20)
            tbl = ax.table(cellText=show.values,
                           colLabels=list(show.columns), loc="upper center",
                           cellLoc="left")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(7)
            tbl.scale(1, 1.35)
        else:
            ax.text(0.5, 0.5, "No saved cases", ha="center", fontsize=12)
        fig.text(0.03, 0.05, "Research prototype — not a medical device; outputs "
                 "are not diagnoses. Case IDs are random and contain no "
                 "identifiers.", fontsize=8, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# visual helpers
# ----------------------------------------------------------------------------
def risk_gauge(value: float, label: str, trained: bool) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    theta = np.linspace(np.pi, 0, 200)
    norm = value / 100.0
    cmap = plt.get_cmap("RdYlGn_r")
    for t in theta:
        ax.plot([np.cos(t), np.cos(t)], [np.sin(t), np.sin(t) + 0.18],
                color=cmap(0.5 + 0.5 * np.sin(t)), lw=6, solid_capstyle="butt")
    ang = np.pi - norm * np.pi
    ax.plot([0, 0.72 * np.cos(ang)], [0, 0.72 * np.sin(ang)],
            color="black", lw=3)
    ax.plot([0], [0], "o", ms=9, color="black")
    for frac, txt in [(0.0, "Low"), (0.5, "Moderate"), (1.0, "High")]:
        a = np.pi - frac * np.pi
        ax.text(1.06 * np.cos(a), 1.06 * np.sin(a), txt, ha="center",
                va="center", fontsize=9)
    ax.text(0, -0.42, f"{value:.1f}%", ha="center", fontsize=26, fontweight="bold")
    ax.text(0, -0.68, label, ha="center", fontsize=11)
    ax.text(0, -0.92,
            "TRAINED MODEL - validated estimate" if trained
            else "DEMONSTRATION ONLY - NOT VALIDATED",
            ha="center", fontsize=8,
            color="#1E8449" if trained else "#B22222", fontweight="bold")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.0, 1.3); ax.axis("off")
    fig.tight_layout()
    return fig


def contribution_bars(names, values, title) -> plt.Figure:
    order = np.argsort(np.abs(values))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1.6))
    cols = ["#B22222" if v > 0 else "#1E8449" for v in np.array(values)[order]]
    ax.barh(range(len(order)), np.array(values)[order], color=cols)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(np.array(names)[order], fontsize=9)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("contribution to risk score (positive = increases risk)")
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# 1-click KGMU-branded PDF report (matplotlib PdfPages -> bytes, no new deps)
# ----------------------------------------------------------------------------
def build_patient_pdf(inputs: dict, risk: float, names, values, trained: bool,
                       locality: str, precautions=None) -> bytes:
    """Two-page A4 report: inputs + risk, then SHAP summary + precautions."""
    from matplotlib.backends.backend_pdf import PdfPages

    precautions = precautions or PRECAUTIONS
    stamp = dt.datetime.now().strftime("%d %b %Y, %H:%M")
    mode_txt = ("TRAINED MODEL - validated estimate" if trained
                else "DEMONSTRATION MODE - NOT VALIDATED, NOT A STUDY RESULT")
    mode_col = "#1E8449" if trained else "#B22222"
    band = "Low" if risk < 33 else ("Moderate" if risk < 66 else "High")
    buf = io.BytesIO()

    def _header(fig, page_no):
        fig.patches.append(Rectangle((0, 0.940), 1, 0.06, transform=fig.transFigure,
                                     facecolor="#0B5394", edgecolor="none"))
        fig.text(0.035, 0.975, "KGMU Neonatal Asthma Risk Calculator",
                 color="white", fontsize=14, fontweight="bold", va="center")
        fig.text(0.965, 0.975, f"Page {page_no} of 2", color="white",
                 fontsize=8, va="center", ha="right")
        fig.text(0.035, 0.952,
                 "Prenatal PM2.5 & NOTCH4 Epigenetic Tool  |  Department of "
                 "Paediatrics, King George's Medical University, Lucknow",
                 color="white", fontsize=7.5, va="center")
        fig.text(0.035, 0.922, f"Generated: {stamp}", fontsize=8, color="#444444")
        fig.text(0.035, 0.902, mode_txt, fontsize=9, fontweight="bold",
                 color=mode_col)

    with PdfPages(buf) as pdf:
        # ---------------- page 1: inputs + predicted risk ----------------
        fig = plt.figure(figsize=(8.27, 11.69))   # A4 portrait
        fig.patch.set_facecolor("white")
        _header(fig, 1)

        fig.text(0.035, 0.875, "1. Inputs entered", fontsize=12,
                 fontweight="bold", color="#0B5394")
        items = list(inputs.items())
        mid = (len(items) + 1) // 2
        for col, chunk in enumerate((items[:mid], items[mid:])):
            x0 = 0.05 + col * 0.48
            for i, (k, v) in enumerate(chunk):
                y = 0.845 - i * 0.030
                fig.text(x0, y, f"{k}:", fontsize=9, fontweight="bold")
                fig.text(x0 + 0.235, y, str(v), fontsize=9)

        fig.text(0.035, 0.385, "2. Predicted risk", fontsize=12,
                 fontweight="bold", color="#0B5394")
        fig.text(0.5, 0.315, f"{risk:.1f}%", fontsize=44, fontweight="bold",
                 ha="center", color=("#1E8449" if risk < 33 else
                                     "#B8860B" if risk < 66 else "#B22222"))
        fig.text(0.5, 0.275, f"Category: {band}   |   recurrent wheeze / asthma risk",
                 fontsize=11, ha="center")
        fig.text(0.5, 0.245,
                 "Educational estimate from a research prototype - NOT a diagnosis. "
                 "Discuss with your treating clinician.",
                 fontsize=8.5, ha="center", color="#444444")

        if not trained:
            fig.patches.append(Rectangle((0.10, 0.150), 0.80, 0.062,
                                         transform=fig.transFigure,
                                         facecolor="#FDECEA",
                                         edgecolor="#B22222", lw=1.5))
            fig.text(0.5, 0.190, "DEMONSTRATION MODE", ha="center",
                     fontsize=11, fontweight="bold", color="#B22222")
            fig.text(0.5, 0.166,
                     "No trained model bundle - this % is an illustrative "
                     "placeholder and must NOT be recorded as a study result.",
                     ha="center", fontsize=8.5, color="#B22222")

        fig.text(0.035, 0.075, "Locality selected: " + str(locality),
                 fontsize=9, style="italic")
        fig.text(0.035, 0.045,
                 "KGMU / IIT-K study tool - research prototype, not a medical device.",
                 fontsize=8, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------------- page 2: SHAP summary + precautions ----------------
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        _header(fig, 2)

        fig.text(0.035, 0.875, "3. Feature contribution (explainable AI)",
                 fontsize=12, fontweight="bold", color="#0B5394")
        ax = fig.add_axes([0.24, 0.545, 0.68, 0.30])
        order = np.argsort(np.abs(values))
        vals = np.array(values, dtype=float)[order]
        labs = np.array([str(n) for n in names])[order]
        ax.barh(range(len(order)), vals,
                color=["#B22222" if v > 0 else "#1E8449" for v in vals])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(labs, fontsize=8)
        ax.axvline(0, color="black", lw=1)
        ax.set_xlabel("contribution (red = increases risk, green = decreases)",
                      fontsize=8)
        if not trained:
            ax.set_title("DEMO weights - illustrative only, NOT SHAP from a model",
                         fontsize=8.5, color="#B22222", loc="left")
        top_idx = list(range(len(labs) - 1, max(len(labs) - 4, -1), -1))
        if top_idx:
            fig.text(0.035, 0.505, "Top drivers: " + ", ".join(
                f"{labs[i]} ({vals[i]:+.2f})" for i in top_idx), fontsize=8.5)

        fig.text(0.035, 0.455, "4. Precautions (general guidance)",
                 fontsize=12, fontweight="bold", color="#0B5394")
        y = 0.425
        for i, p in enumerate(precautions, 1):
            fig.text(0.05, y, f"{i}.", fontsize=9.5, fontweight="bold")
            # simple wrap at ~95 chars
            words, line, lines = p.split(), "", []
            for w in words:
                if len(line) + len(w) + 1 > 95:
                    lines.append(line); line = w
                else:
                    line = (line + " " + w).strip()
            if line:
                lines.append(line)
            for j, ln in enumerate(lines):
                fig.text(0.075, y - j * 0.022, ln, fontsize=9.5)
            y -= 0.022 * len(lines) + 0.020

        fig.patches.append(Rectangle((0.035, 0.030), 0.93, 0.072,
                                     transform=fig.transFigure,
                                     facecolor="#F4F6F7", edgecolor="#999999"))
        fig.text(0.05, 0.082,
                 "DISCLAIMER: Research prototype of a PhD study. Not a diagnostic "
                 "device and not for clinical decision-making. Outputs must not be "
                 "entered as study", fontsize=8)
        fig.text(0.05, 0.062,
                 "results unless generated in trained mode from the validated "
                 "model bundle. AI-assistant text (if used) is educational only. "
                 "Always consult your treating clinician.", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

    return buf.getvalue()


# ----------------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_bundle():
    if not BUNDLE_PATH.exists():
        return None
    try:
        import joblib
        return joblib.load(BUNDLE_PATH)
    except Exception as exc:  # pragma: no cover
        st.error(f"model bundle could not be loaded: {exc}")
        return None


def trained_prediction(bundle, x: dict):
    import shap
    feats = bundle["features"]
    X = pd.DataFrame([[x.get(f, np.nan) for f in feats]], columns=feats)
    Xi = bundle["imputer"].transform(X)
    model = bundle["model"]
    proba = float(model.predict_proba(Xi)[0, 1])
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xi)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv).reshape(-1)
    return proba, feats, sv, Xi[0]


def demo_score(x: dict) -> tuple[float, list, list]:
    contribs, names = [], []
    for f, w in DEMO_WEIGHTS.items():
        v = x.get(f, DEMO_CENTERS.get(f, 0))
        c = w * (float(v) - DEMO_CENTERS.get(f, 0))
        contribs.append(c); names.append(f)
    z = sum(contribs)
    return 100 / (1 + np.exp(-z / 2.5)), names, contribs


# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="KGMU Neonatal Asthma Risk Calculator",
                       page_icon="🫁", layout="wide",
                       initial_sidebar_state="expanded")
    inject_pwa()
    st.title("KGMU Neonatal Asthma Risk Calculator")
    st.caption("Prenatal PM2.5 & NOTCH4 Epigenetic Tool - Department of Paediatrics, "
               "King George's Medical University, Lucknow")

    bundle = load_bundle()
    trained = bundle is not None

    if trained:
        st.success(f"Trained model loaded: outcome = **{bundle['outcome']}**, "
                   f"trained on `{Path(str(bundle['trained_on'])).name}` "
                   f"(AUC {bundle['metrics']['roc_auc_mean']} "
                   f"95% CI {bundle['metrics']['roc_auc_95ci']})")
    else:
        st.warning(
            "**Demonstration mode.** No trained model bundle found at "
            f"`{BUNDLE_PATH}`. Train one with "
            "`04_MultiModal_SHAP_Prediction/multimodal_shap_model.py --data <real cohort csv>`. "
            "Until then the gauge below uses illustrative, literature-directional "
            "demo weights and is **not a validated risk estimate** - do not record "
            "its output as a study result or use it for clinical decisions.")

    # ------------------------------------------------------------------
    # SIDEBAR: install-as-app guide + locality auto-fill + clinical inputs
    # ------------------------------------------------------------------
    install_guide()
    st.sidebar.header("📍 Lucknow locality (PM2.5 auto-fill)")
    locality = st.sidebar.selectbox("Locality", list(LOCALITY_PM25), index=0,
                                    help=LOCALITY_HELP)
    preset = LOCALITY_PM25[locality]
    if preset and st.session_state.get("_locality_applied") != locality:
        t1, t2, t3 = preset
        st.session_state["_locality_applied"] = locality
        st.session_state["pm25_t1"] = t1
        st.session_state["pm25_t2"] = t2
        st.session_state["pm25_t3"] = t3
    if preset and st.sidebar.button("↻ Re-apply locality auto-fill"):
        t1, t2, t3 = preset
        st.session_state["pm25_t1"] = t1
        st.session_state["pm25_t2"] = t2
        st.session_state["pm25_t3"] = t3
        st.rerun()
    if preset:
        st.sidebar.caption(f"Illustrative seasonal avg (T1/T2/T3): "
                           f"{preset[0]:.0f} / {preset[1]:.0f} / {preset[2]:.0f} µg/m³ "
                           f"— placeholder, override manually if needed.")
    else:
        st.sidebar.caption("Manual entry — the three PM2.5 boxes below are yours to edit.")

    # ------------------------------------------------------------------
    # GLOBAL LIVE AQI: search ANY city (Open-Meteo, free, no API key)
    # ------------------------------------------------------------------
    with st.sidebar.expander("🌍 Live AQI — search any city (Open-Meteo)"):
        city_q = st.text_input("City name", placeholder="e.g. Kanpur, Delhi, London",
                               key="city_query")
        col_g1, col_g2 = st.columns(2)
        use_geo = col_g1.button("📍 My locality", width="stretch",
                                help="Use the selected Lucknow locality's coordinates")
        search_go = col_g2.button("🔍 Search", width="stretch")

        if use_geo and locality in LOCALITY_GEO:
            lat, lon = LOCALITY_GEO[locality]
            st.session_state["aq_pick"] = {"name": locality, "admin1": "Lucknow",
                                           "country": "India", "lat": lat, "lon": lon}
        elif search_go and city_q.strip():
            with st.spinner("Searching…"):
                hits = geocode_city(city_q.strip())
            if hits:
                st.session_state["aq_hits"] = hits
                st.session_state["aq_hit_i"] = 0
            else:
                st.session_state["aq_hits"] = []
                st.warning("No city found / no internet.")

        # pick from search results (step through them)
        if st.session_state.get("aq_hits"):
            i = st.session_state.get("aq_hit_i", 0)
            h = st.session_state["aq_hits"][i]
            c3, c4 = st.columns([2, 1])
            c3.caption(f"{h['name']}, {h['admin1']}, {h['country']}")
            if c4.button(f"{i+1}/{len(st.session_state['aq_hits'])} ▸",
                         width="stretch"):
                st.session_state["aq_hit_i"] = (i + 1) % len(st.session_state["aq_hits"])
            if st.button("Use this city →", key="use_city", width="stretch"):
                st.session_state["aq_pick"] = h
                st.session_state["aq_hits"] = []

        pick = st.session_state.get("aq_pick")
        if pick:
            aq = fetch_live_pm25(pick["lat"], pick["lon"])
            if aq and aq.get("pm2_5") is not None:
                st.success(f"{pick['name']}: PM2.5 **{aq['pm2_5']:.0f} µg/m³**"
                           + (f" · AQI {aq['us_aqi']:.0f}" if aq.get("us_aqi") else "")
                           + f"\n{aq['time']}")
                if st.button("⬇️ Fill T1/T2/T3 with this live value",
                             width="stretch", type="primary"):
                    v = min(max(float(aq["pm2_5"]), 5.0), 300.0)
                    st.session_state["pm25_t1"] = round(v, 1)
                    st.session_state["pm25_t2"] = round(v, 1)
                    st.session_state["pm25_t3"] = round(v, 1)
                    st.session_state["_aq_source"] = pick["name"]
                    st.rerun()
                st.caption("⚠ Modelled *current* PM2.5 (CAMS reanalysis) — a "
                           "today-value, not your trimester measurement. Treat as "
                           "illustrative; the 3 boxes below stay editable "
                           "(manual override always wins).")
            elif aq:
                st.warning("City found, but no PM2.5 value returned right now.")
            else:
                st.warning("Live AQI service unreachable (no internet?). Enter "
                           "PM2.5 manually below.")

    st.sidebar.header("Infant / mother inputs")
    # Defaults live in session state (not in the widget `value`) so the locality
    # auto-fill can overwrite them without triggering Streamlit's
    # "default value + Session State" warning.
    for _k, _d in (("pm25_t1", 72.4), ("pm25_t2", 68.0), ("pm25_t3", 65.0)):
        st.session_state.setdefault(_k, _d)
    pm25_t1 = st.sidebar.number_input("PM2.5 - trimester 1 (µg/m³)", 5.0, 300.0,
                                      step=0.1, key="pm25_t1")
    pm25_t2 = st.sidebar.number_input("PM2.5 - trimester 2 (µg/m³)", 5.0, 300.0,
                                      step=0.1, key="pm25_t2")
    pm25_t3 = st.sidebar.number_input("PM2.5 - trimester 3 (µg/m³)", 5.0, 300.0,
                                      step=0.1, key="pm25_t3")
    meth = st.sidebar.number_input("cg06849931 methylation (%)", 0.0, 100.0, 30.0, 0.1,
                                    help=METHYLATION_RANGE_HELP)
    ddct = st.sidebar.number_input("NOTCH4 qPCR ΔΔCt", -10.0, 10.0, 0.0, 0.01,
                                   help=DDCT_HELP)
    family_atopy = st.sidebar.selectbox("Family atopy history", ["No", "Yes"])
    smoke = st.sidebar.selectbox("Second-hand smoke exposure", ["No", "Yes"])
    fuel = st.sidebar.selectbox("Household fuel (clean/smoky)", ["Clean", "Smoky"])
    age = st.sidebar.number_input("Maternal age (years)", 14, 50, 26)
    ses = st.sidebar.selectbox("BG Prasad SES class (1=highest, 4=lowest)", [1, 2, 3, 4])
    parity = st.sidebar.number_input("Parity", 0, 12, 2)
    bw = st.sidebar.number_input("Birthweight (g)", 500, 5500, 2850, 10)
    ga = st.sidebar.number_input("Gestational age (weeks)", 24.0, 42.0, 38.2, 0.1)

    x = {"pm25_t1": pm25_t1, "pm25_t2": pm25_t2, "pm25_t3": pm25_t3,
         "meth_M_cg06849931": meth, "qPCR_ddCt_NOTCH4": ddct,
         "family_atopy": int(family_atopy == "Yes"),
         "maternal_age_years": age, "ses_bg_prasad": ses,
         "household_fuel": int(fuel == "Smoky"),
         "second_hand_smoke": int(smoke == "Yes"), "parity": parity,
         "birthweight_g": bw, "gestational_age_weeks": ga}

    # ---- single prediction, computed once and shared by all four tabs ----
    if trained:
        proba, feats, sv, row = trained_prediction(bundle, x)
        risk = proba * 100
    else:
        risk, feats, sv = demo_score(x)

    # ==================================================================
    # 4 TABS
    # ==================================================================
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🫁  Tab 1 — Clinical Risk & SHAP",
         "💰  Tab 2 — Economic & Policy Burden",
         "🤖  Tab 3 — AI Maternal Counselor",
         "🔬  Tab 4 — Batch CSV Research Mode"])

    # ------------------------------------------------------------------
    # TAB 1: CLINICAL RISK & SHAP + 1-CLICK PDF
    # ------------------------------------------------------------------
    with tab1:
        col1, col2 = st.columns([1, 1.15])

        with col1:
            st.subheader("Predicted risk")
            if trained:
                st.pyplot(risk_gauge(risk, "recurrent wheeze / asthma risk", True))
            else:
                st.pyplot(risk_gauge(risk, "recurrent wheeze / asthma risk (demo)", False))
            if family_atopy == "Yes":
                st.info("Family atopy present - a **stratum-specific threshold** "
                        "(higher sensitivity) applies rather than a single "
                        "population Youden cut-off.")
            st.markdown(
                f"""| Input | Value |
|---|---|
| Locality | {locality} |
| PM2.5 (T1/T2/T3) | {pm25_t1:.1f} / {pm25_t2:.1f} / {pm25_t3:.1f} µg/m³ |
| cg06849931 methylation | {meth:.1f}% |
| NOTCH4 qPCR ΔΔCt | {ddct:.2f} |
| Family atopy | {family_atopy} |
| BG Prasad SES | Class {ses} |""")

        with col2:
            st.subheader("Feature contribution (explainable AI)")
            names = list(feats) if trained else list(DEMO_WEIGHTS)
            values = list(sv) if trained else list(np.array(sv, dtype=float))
            title = ("SHAP contributions (trained model)" if trained
                     else "Demo contributions (NOT validated, illustrative weights only)")
            st.pyplot(contribution_bars([str(n) for n in names],
                                         [float(v) for v in values], title))
            if trained:
                with st.expander("SHAP reading guide"):
                    st.markdown(
                        "- Red bars push the prediction toward higher risk, green bars "
                        "toward lower risk.\n"
                        "- Values are in model output units (log-odds); they sum with the "
                        "base value to the prediction.\n"
                        "- `meth_M_cg06849931` is the M-value of the study CpG; "
                        "`qPCR_ddCt_NOTCH4` is expression (higher ΔΔCt = lower expression).")

        # ---------------- 1-CLICK KGMU-BRANDED PDF REPORT ----------------
        st.divider()
        st.subheader("📄 One-click PDF report (KGMU-branded, printable)")
        report_inputs = {
            "Locality": locality,
            "PM2.5 trimester 1": f"{pm25_t1:.1f} ug/m3",
            "PM2.5 trimester 2": f"{pm25_t2:.1f} ug/m3",
            "PM2.5 trimester 3": f"{pm25_t3:.1f} ug/m3",
            "cg06849931 methylation": f"{meth:.1f} %",
            "NOTCH4 qPCR d-dCt": f"{ddct:.2f}",
            "Family atopy history": family_atopy,
            "Second-hand smoke": smoke,
            "Household fuel": fuel,
            "Maternal age": f"{age} years",
            "BG Prasad SES": f"Class {ses}",
            "Parity": str(parity),
            "Birthweight": f"{bw} g",
            "Gestational age": f"{ga:.1f} weeks",
        }
        pdf_bytes = build_patient_pdf(report_inputs, risk, names, values,
                                       trained, locality)
        st.download_button(
            "⬇️ Download PDF report (inputs + risk % + SHAP + precautions)",
            data=pdf_bytes,
            file_name=f"KGMU_asthma_report_{dt.datetime.now():%Y%m%d_%H%M}.pdf",
            mime="application/pdf",
            type="primary",
            help="Two-page A4 PDF. In demonstration mode it carries an explicit "
                 "'NOT VALIDATED' watermark on page 1.")
        legal_footer("Tab 1 — Clinical Risk & SHAP")

    # ------------------------------------------------------------------
    # TAB 2: PHASE 6 - ECONOMIC BURDEN & SAVINGS (hypothetical sliders)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("💰 Phase 6: Economic Burden & Healthcare Savings Estimator (India)")

        st.warning(
            "**Hypothetical / Literature-Informed Assumption Sliders.** "
            "Default values are illustrative placeholders to be updated with "
            "cohort-derived causal mediation estimates from KGMU/IIT-K study.")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            mask_used = st.checkbox("Antenatal N95 Mask / Air Purifier Shield", value=False)
            mask_effect = st.slider(
                "Hypothetical risk reduction — mask shield (%)",
                0.0, 30.0, 14.0, 0.5, disabled=not mask_used,
                help="0-30% assumption range. Default 14% is an illustrative "
                     "placeholder, NOT a validated effect size - update with the "
                     "cohort-derived causal mediation estimate.")
        with col_e2:
            diet_used = st.checkbox("Antioxidant / Folate / Turmeric Diet Shield", value=False)
            diet_effect = st.slider(
                "Hypothetical risk reduction — diet shield (%)",
                0.0, 30.0, 10.0, 0.5, disabled=not diet_used,
                help="0-30% assumption range. Default 10% is an illustrative "
                     "placeholder, NOT a validated effect size - update with the "
                     "cohort-derived causal mediation estimate.")

        st.caption("Default values are illustrative placeholders to be updated with "
                   "cohort-derived causal mediation estimates from KGMU/IIT-K study.")

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            annual_cost_inr = st.number_input(
                "Hypothetical annual paediatric asthma cost (₹)", 0, 1_000_000,
                18_737, 100,
                help="Placeholder — attach the Indian cost-of-illness study you cite.")
        with col_c2:
            horizon_years = st.number_input("Projection horizon (years)", 1, 25, 15)

        current_risk = float(risk)   # percentage 0-100 from Tab 1 (both modes)

        reduction = (mask_effect if mask_used else 0.0) + (diet_effect if diet_used else 0.0)
        protected_risk = max(5.0, current_risk - reduction)

        cost_without_shield = (current_risk / 100.0) * annual_cost_inr * horizon_years
        cost_with_shield = (protected_risk / 100.0) * annual_cost_inr * horizon_years
        net_savings = max(0.0, cost_without_shield - cost_with_shield)

        if not trained:
            st.warning("Underlying risk is still in **demonstration mode**, so every rupee "
                       "figure below is an unvalidated illustration — do not record it as a "
                       "study result.")

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{horizon_years}-Yr Burden (No Protection)", f"₹{cost_without_shield:,.0f}")
        m2.metric(f"{horizon_years}-Yr Burden (With Shield)", f"₹{cost_with_shield:,.0f}")
        m3.metric("Net Healthcare Savings", f"₹{net_savings:,.0f}",
                  delta=f"-{reduction:.0f}% Risk Reduction")

        st.caption(
            "Method note: burden = (predicted risk %) × (annual cost) × (horizon years) — a "
            "flat, per-child projection that assumes constant annual cost and constant risk. "
            "State this assumption explicitly wherever the figure is used.")
        legal_footer("Tab 2 — Economic & Policy Burden")

    # ------------------------------------------------------------------
    # TAB 3: PHASE 7 - AI CLINICAL & MATERNAL COUNSELOR (Google Gemini)
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("🤖 AI Clinical & Maternal Counselor")

        # API key: Streamlit Cloud secret first, local sidebar fallback. NEVER hardcoded.
        secret_key = ""
        try:
            secret_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:  # no secrets.toml locally
            secret_key = ""
        api_key = secret_key or st.sidebar.text_input(
            "Gemini API key (free — aistudio.google.com)", type="password",
            help="Local use only. On Streamlit Cloud do NOT paste the key here — use "
                 "Advanced settings → Secrets → GEMINI_API_KEY = \"...\"")

        if not api_key:
            st.info("AI assistant is switched off. Add your **free** Gemini API key — "
                    "locally in the sidebar, or on Streamlit Cloud under "
                    "**Advanced settings → Secrets → `GEMINI_API_KEY = \"...\"`**. "
                    "The calculator itself works without it.")
        else:
            # ---- context: only the numbers already on screen (no names/IDs) ----
            context_block = f"""MODE: {"TRAINED MODEL" if trained else "DEMONSTRATION (risk % is NOT validated)"}
Inputs:
- Locality = {locality}
- PM2.5 trimester 1/2/3 = {pm25_t1} / {pm25_t2} / {pm25_t3} ug/m3
- cg06849931 methylation = {meth} %
- NOTCH4 qPCR d-dCt = {ddct}
- Family atopy history = {family_atopy}; second-hand smoke = {smoke}; fuel = {fuel}
- Maternal age = {age} y; BG Prasad SES = {ses}; parity = {parity}
- Birthweight = {bw} g; gestational age = {ga} wk
Calculator outputs on screen:
- Predicted risk = {risk:.1f}%
- Phase 6 assumptions: risk reduction {reduction:.0f}% -> protected risk {protected_risk:.0f}%',
  {horizon_years}-yr burden without shield Rs.{cost_without_shield:,.0f} vs with shield Rs.{cost_with_shield:,.0f}'
  (net illustrative saving Rs.{net_savings:,.0f}; annual cost assumption Rs.{annual_cost_inr:,.0f}/yr)"""

            SYSTEM_INSTRUCTION = """You are the AI Clinical & Maternal Counselor inside the
'KGMU Neonatal Asthma Risk Calculator (Prenatal PM2.5 & NOTCH4 Epigenetic Tool)'.
You EXPLAIN the numbers already shown on screen and give general educational counselling
about prenatal air pollution, NOTCH4 epigenetics, wheeze and infant respiratory health.
Rules:
1. Never diagnose, never prescribe, never change doses. Any medicine/diet/mask decision
   must end with 'discuss with your treating clinician'.
2. If MODE says DEMONSTRATION, state plainly that the risk % is an unvalidated
   illustration and must not be recorded as a study result.
3. If MODE says TRAINED MODEL, quote the risk exactly as given; do not invent numbers.
4. Economics figures are hypothetical assumptions - label them as illustrative projections.
5. Reply in the SAME language as the user (हिंदी / English / Hinglish), short bullet points.
6. Stay on prenatal PM2.5, NOTCH4 methylation, pregnancy/infant respiratory health.
   Politely decline unrelated requests (coding, politics, other medical specialties).
7. No participant identity is shared with you; do not ask for names or phone numbers."""

            if "ai_chat" not in st.session_state:
                st.session_state.ai_chat = []   # [{"role": "user"/"assistant", "text": ...}]

            for m in st.session_state.ai_chat:
                with st.chat_message(m["role"]):
                    st.markdown(m["text"])

            st.caption("🔒 Privacy: only the numbers shown above are sent to Google Gemini — "
                       "no name, phone number, address or hospital ID.")
            question = st.chat_input(
                "Poochiye: 'यह रिस्क स्कोर क्या है?', 'PM2.5 से बचने के उपाय?', "
                "'₹ बचत कैसे हुई?' ...")

            if question:
                history = "\n\n".join(
                    f"{m['role'].upper()}: {m['text']}"
                    for m in st.session_state.ai_chat[-6:])
                prompt = f"{context_block}\n\nCONVERSATION SO FAR:\n{history}\n\nUSER: {question}"
                st.session_state.ai_chat.append({"role": "user", "text": question})
                try:
                    from google import genai
                    from google.genai import types
                    client = genai.Client(api_key=api_key)
                    text = None
                    for model_name in (
                        "gemini-3.5-flash",        # current stable (verified Dec 2026)
                        "gemini-3.5-flash-lite",   # cheaper / faster fallback
                        "gemini-3.8-flash",        # newest, may be rate-limited
                        "gemini-flash-latest",     # rolling alias
                        "gemini-2.5-flash",        # legacy fallback
                    ):
                        try:
                            resp = client.models.generate_content(
                                model=model_name, contents=prompt,
                                config=types.GenerateContentConfig(
                                    system_instruction=SYSTEM_INSTRUCTION,
                                    temperature=0.3, max_output_tokens=800))
                            text = resp.text
                            break
                        except Exception:
                            continue
                    if not text:
                        raise RuntimeError("no compatible Gemini model answered")
                except ImportError:
                    text = ("`google-genai` package is missing — run "
                            "`pip install google-genai` (it is in requirements.txt).")
                except Exception as exc:
                    text = (f"⚠️ Gemini call failed: `{exc}` — check the API key "
                            "(sidebar / Streamlit Secrets) and your internet connection.")
                st.session_state.ai_chat.append({"role": "assistant", "text": text})
                with st.chat_message("assistant"):
                    st.markdown(text)

            if st.session_state.ai_chat and st.sidebar.button("🧹 Clear AI chat"):
                st.session_state.ai_chat = []
                st.rerun()

            st.caption("AI output is educational counselling support only — not a diagnosis "
                       "or prescription. Verify everything with the treating clinician.")
        legal_footer("Tab 3 — AI Maternal Counselor")

    # ------------------------------------------------------------------
    # TAB 4: BATCH CSV RESEARCH MODE (refuses to fabricate results)
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("🔬 Batch CSV Research Mode")
        st.caption("For thesis data management: load a cohort CSV and, **only in trained "
                   "mode**, score every row at once. Expected columns:")
        st.code(", ".join(FEATURE_ORDER), language="text")

        uploaded = st.file_uploader("Upload cohort CSV (one row per participant)",
                                    type=["csv"], key="batch_csv")

        if not trained:
            st.error(
                "**Batch scoring is disabled in demonstration mode.** "
                "Research-integrity rule: this tool will NOT generate risk scores from "
                "demo weights for a whole cohort — those numbers would be fabricated "
                "and must never enter the thesis. Train the real model first:\n\n"
                "`04_MultiModal_SHAP_Prediction/multimodal_shap_model.py --data <real cohort csv>` "
                "→ produces `model_bundle.joblib` → this tab unlocks automatically.")
        elif uploaded is None:
            st.info("Trained model ready — upload a CSV to score it. Nothing is uploaded "
                    "anywhere: the file is read in memory on this machine only.")
        else:
            try:
                df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not parse the CSV: {exc}")
                df = None
            if df is not None:
                missing = [c for c in bundle["features"] if c not in df.columns]
                if missing:
                    st.error(f"Missing required columns: {', '.join(missing)}")
                else:
                    X = df[bundle["features"]]
                    Xi = bundle["imputer"].transform(X)
                    proba = bundle["model"].predict_proba(Xi)[:, 1]
                    out = df.copy()
                    out["predicted_risk_pct"] = (proba * 100).round(2)
                    st.success(f"Scored **{len(out)}** rows (trained model: "
                               f"{bundle['outcome']}).")
                    st.dataframe(out.head(100), width="stretch")
                    st.download_button(
                        "⬇️ Download scored CSV",
                        data=out.to_csv(index=False).encode("utf-8"),
                        file_name="kgmu_batch_scored.csv", mime="text/csv",
                        type="primary")
        legal_footer("Tab 4 — Batch CSV Research Mode")

    # ------------------------------------------------------------------
    # SAVED CASE HISTORY (session-only, anonymized, CSV/PDF export)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("💾 Saved case history (session only — anonymized)")
    if "saved_cases" not in st.session_state:
        st.session_state.saved_cases = []

    econ_row = {"risk_reduction_pct": round(float(reduction), 1),
                "protected_risk_pct": round(float(protected_risk), 1),
                "savings_inr": int(net_savings)}
    src = (st.session_state.get("_aq_source")
           or (locality if preset else "Manual entry"))
    inputs_row = {"pm25_t1": round(pm25_t1, 1), "pm25_t2": round(pm25_t2, 1),
                   "pm25_t3": round(pm25_t3, 1), "meth": round(meth, 1),
                   "ddct": round(ddct, 2), "family_atopy": family_atopy}

    cc1, cc2, cc3, cc4 = st.columns([2, 1, 1, 1])
    if cc1.button("➕ Save patient case", type="primary",
                  width="stretch"):
        row = save_case_row(
            case_id="KGM-" + uuid.uuid4().hex[:8].upper(),
            mode="TRAINED" if trained else "DEMO",
            source=src, inputs=inputs_row, risk=risk,
            band=("Low" if risk < 33 else "Moderate" if risk < 66 else "High"),
            econ=econ_row)
        st.session_state.saved_cases.append(row)
        st.rerun()

    n_cases = len(st.session_state.saved_cases)
    cc2.metric("Cases saved", n_cases)

    rows = st.session_state.saved_cases
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        e1, e2, e3 = st.columns([1, 1, 2])
        e1.download_button("⬇️ Export CSV", build_case_csv(rows),
                           "kgmu_saved_cases.csv", "text/csv",
                           width="stretch")
        e2.download_button("⬇️ Export PDF", build_case_pdf(rows),
                           "kgmu_saved_cases.pdf", "application/pdf",
                           width="stretch")
        if e3.button("🗑 Clear all saved cases", width="stretch"):
            st.session_state.saved_cases = []
            st.rerun()
        if any(r["mode"] == "DEMO" for r in rows):
            st.warning("Some saved rows are **DEMO-mode** — they are interface "
                       "previews, not study results. Do not export them into the thesis.")
    else:
        st.caption("No cases saved yet. Evaluate a patient in Tab 1, then click "
                   "**➕ Save patient case** — the row stays only until you close "
                   "this tab.")
    legal_footer("Case history & exports")

    # ------------------------------------------------------------------
    # FOOTER
    # ------------------------------------------------------------------
    st.divider()
    st.caption(
        "Research decision-support prototype for a PhD study. Not a diagnostic device; "
        "not for clinical decision-making. Outputs must not be entered as study "
        "results unless generated in trained mode from the validated model bundle.")

    with st.expander("Model & reproducibility details"):
        if trained:
            st.json({k: bundle[k] for k in ("outcome", "metrics", "trained", "features")
                     if k in bundle})
        else:
            st.code(json.dumps(
                {"mode": "DEMONSTRATION", "weights": DEMO_WEIGHTS,
                 "note": "illustrative directional weights; replace by training "
                         "Module 4 on the real cohort"}, indent=2))


if __name__ == "__main__":
    main()
