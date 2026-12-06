# 🚀 GitHub + Streamlit Cloud — exact deployment steps (3 steps)

App: **KGMU Neonatal Asthma Risk Calculator** · verified running locally (07 Dec 2026)

---

## STEP 1 — Files to upload (EXACT LIST)

Open this folder in File Explorer:

```
D:\1_PhD_synopsis\DRY_LAB_AI_PIPELINE\05_Streamlit_Asthma_Calculator\
```

| # | File to upload | Purpose |
|---|---|---|
| 1 | `app.py` | the Streamlit app |
| 2 | `requirements.txt` | packages (Streamlit-Cloud ready) |
| 3 | `GITHUB_README.md` | repo README (rename to `README.md` on GitHub, or paste it) |
| 4 | `.streamlit/config.toml` | KGMU theme + **`enableStaticServing = true`** (needed for the PWA!) |
| 5 | `static/` folder | `manifest.json`, `icon-192.png`, `icon-512.png`, `sw.js` (PWA / mobile "Add to Home Screen") |
| 6 | `packages.txt` | `libgomp1` (system lib LightGBM needs on Streamlit Cloud's Linux image) |
| 7 | `.gitignore` | hygiene — blocks `.streamlit/secrets.toml`, `.env`, `*.pem`, `*.joblib`, `__pycache__`, PHI |

### 🚫 DO NOT upload these (important):

* any `cohort.csv`, patient/stage CSVs → **confidential data**
* `.streamlit/secrets.toml` / `.env` / `*.pem` / API keys → **secrets live in Streamlit Cloud Settings → Secrets, NEVER in the repo** (`.gitignore` blocks them)
* `model_bundle.joblib` → only exists after real-data training; never commit real data
* `04_.../_selftest/`, `02_.../_selftest/` → synthetic self-test outputs
* `01_JASPAR_NOTCH4_Motif/cache/` (~30 MB public annotation downloads — not needed)
* anything from `FINAL_RESEARCH_PORTFOLIO/`, thesis `.docx/.pdf`

> The app reads **no local data file** except the optional model bundle (absent → it
> cleanly runs in demonstration mode); only `config.toml` + `static/` are needed for
> the PWA/mobile look.

---

## STEP 2 — Create the GitHub repository (PRIVATE)

1. GitHub.com → sign in → **+ → New repository**
2. Repository name: `kgmu-asthma-calculator` → **Private** ✓ → **Create repository**
3. On the empty repo: **Add file → Upload files** → drag the files above
   (incl. `app.py`, `requirements.txt`, `packages.txt`, `.gitignore`, the
   `.streamlit/config.toml` and the `static/` folder) → **Commit changes**

> 🔒 **Never commit `.streamlit/secrets.toml`, `.env`, `*.pem`, API keys, or
> patient data** — `.gitignore` blocks them; keys go in Streamlit Cloud Settings.
> Private repo only hides the *code* from the public; secrets still never go in
> the repo.

---

## STEP 3 — Deploy on Streamlit Cloud (PRIVATE)

1. Open **https://share.streamlit.io** → **Sign in with GitHub** → grant Streamlit
   access to your **private** `kgmu-asthma-calculator` repo (GitHub App / OAuth)
2. **Create app** → pick repo `kgmu-asthma-calculator`, branch `main`
3. Set these exactly:
   * **Main file path:** `app.py`
   * Python version: **3.11**
   * **Advanced settings → Secrets** (paste exactly, using *your* key — never commit it):
     ```toml
     GEMINI_API_KEY = "<your_copied_key_here>"
     ```
     This enables the **🤖 AI Clinical & Maternal Counselor** (Phase 7, free Gemini
     tier) without exposing the key. (`app.py` reads it via
     `st.secrets["GEMINI_API_KEY"]`, `.get(..., "")` fallback — nothing is
     hardcoded in code.)
   * *Optional:* **App visibility** (Settings → *Private* / "Share with…") so only
     invited emails can view; a **private repo + private app** keeps it off the
     public web.
4. Click **Deploy** — first build takes ~2–4 min (shap + lightgbm + google-genai;
   `packages.txt` pulls `libgomp1`)
5. You get a link `https://<app-name>.streamlit.io` — share only with invited users

**Later redeploys:** push any change to GitHub and Streamlit Cloud auto-redeploys.
**Secrets are NOT in the repo** — re-enter/rotate them in Streamlit Cloud → Settings.

---

## ⚠️ Still decide BEFORE real use (ethics/thesis)

1. **No patient data** in the repo or app inputs-for-storage — a private repo is
   not a medical-record store; all app inputs stay in browser session.
2. **Phase 6 numbers** are *editable hypothetical assumptions* — replace with
   cited effect sizes before quoting; **"Default values are illustrative
   placeholders to be updated with cohort-derived causal mediation estimates
   from KGMU/IIT-K study"** (already on screen).
3. Runs in **demonstration mode** (yellow banner) until the validated
   `model_bundle.joblib` is deployed privately. Do not present demo-mode numbers
   as findings. **Rotate the Gemini key** in Streamlit Secrets if it is ever
   shared; **never commit it**.
2. **Phase 6 numbers** (14% mask, 10% diet, ₹18,737/yr) are currently *editable
   assumptions*. Once public, replace them with cited effect sizes or label them
   clearly as hypothetical sliders — otherwise a reviewer can screenshot them as a
   claim your thesis never made.
3. The public link runs in **demonstration mode** (yellow banner) until the trained
   `model_bundle.joblib` is deployed privately. Keep it that way until the real model
   is validated — do not present demo-mode numbers as findings.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build fails on `shap`/`lightgbm` | Settings → Python version 3.11; ensure `requirements.txt` is at repo root |
| Yellow banner forever | Expected — no `model_bundle.joblib` in the repo (by design) |
| "Module not found" | Check the main file path is exactly `app.py` |
| Port error | Streamlit Cloud sets the port itself — do not hardcode `server.port` in config |
