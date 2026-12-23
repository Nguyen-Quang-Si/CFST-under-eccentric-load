# CFST M3 Ultimate Load Predictor (Web App)

Interactive Streamlit web application for the **closed-form $M_3$ equation** (774-specimen CFST database under symmetric equal end eccentricities $e_1 = e_2 = e > 0$), including:
- **Single-column calculator** (Circular, Square, Rectangular) with live cross-section & elevation schematic and $N_u$ vs. $e/S$ decay curve.
- **Empirical lower bound** ($\psi_{\mathrm{emp}} = 0.83$) and **descriptive 7D Mahalanobis distance** ($D_M$, Levels A–D).
- **Batch Excel / CSV calculator** with template download and Excel export.
- **Bilingual UI:** English / Tiếng Việt switcher in the sidebar.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to GitHub & Streamlit Community Cloud
1. Create a new repository on GitHub (e.g., `cfst-m3-predictor`) and upload all files in this folder (`app.py`, `requirements.txt`, `README.md`, `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** → select your repository and branch → set **Main file path** to `app.py` → click **Deploy**.
