# Module 05 — KGMU Neonatal Asthma Risk Calculator (Streamlit)

**Status: app written, launched, and verified in the browser (07 Dec 2026).**

```bash
streamlit run app.py          # then open http://localhost:8501
```

**Title:** *KGMU Neonatal Asthma Risk Calculator — Prenatal PM2.5 & NOTCH4 Epigenetic Tool*
(Department of Paediatrics, KGMU, Lucknow).

**Inputs (sidebar):** trimester-1/2/3 PM2.5, cg06849931 methylation %, NOTCH4 qPCR ΔΔCt,
family atopy history, second-hand smoke, household fuel, maternal age, BG Prasad SES, parity,
birthweight, gestational age.

**Outputs:** calibrated **risk gauge**, the entered-patient table, and a **feature-contribution
breakdown** (SHAP waterfall values when trained), plus the stratum-specific threshold note for
infants with a positive family history.

### Two honest modes

| Mode | When | What the gauge shows |
|---|---|---|
| **Trained** | `model_bundle.joblib` exists (produced by Module 04 `--data <real csv>`) | real model probability + real SHAP attributions; metrics displayed from the bundle |
| **Demonstration** | no bundle yet (current state) | transparent, literature-directional demo weights under a red **"DEMONSTRATION ONLY — NOT VALIDATED"** watermark and a full-width warning banner |

**Rules this app follows:** no participant data leaves the session; no fabricated result is ever
presented as a study finding; demo output must never be recorded as thesis data; footer states it
is a research prototype, not a diagnostic device.
