# 🫁 KGMU Neonatal Asthma Risk Calculator

**Prenatal PM2.5 & NOTCH4 Epigenetic Tool** — Department of Paediatrics,
King George's Medical University, Lucknow.

A clinical decision-support *prototype* built as part of the PhD thesis
**"Prenatal Particulate Matter-2.5 (PM2.5) Exposure and NOTCH4 Gene Methylation
in Cord Blood: A Potential Link to Childhood Asthma Development"**.

## What it does

Accepts prenatal exposure and neonatal epigenetic inputs and returns:

* a calibrated **risk gauge** (recurrent wheeze / asthma),
* a **feature-contribution breakdown** (SHAP) for the individual patient,
* **stratum-specific thresholds** when a family atopy history is present,
* an **illustrative economic-burden projection** (Phase 6).

Inputs: trimester-wise PM2.5, cg06849931 methylation (%), NOTCH4 qPCR ΔΔCt,
family atopy, second-hand smoke, household fuel, maternal age, BG Prasad SES,
parity, birthweight, gestational age.

## Honest operating modes

| Mode | Condition | Meaning |
|---|---|---|
| **Trained** | `model_bundle.joblib` present (produced by the thesis analysis pipeline) | genuine model probability + genuine SHAP values |
| **Demonstration** | no model bundle (this public deployment) | interface preview only — gauge uses transparent, illustrative weights |

## ⚠️ Disclaimer

This is a **research prototype, not a medical device or diagnostic tool**.
Demonstration-mode outputs are **not validated risk estimates** and must never be
recorded as study results or used for clinical decisions. Risk-reduction and cost
figures in the economic module are editable assumptions pending cited evidence.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
