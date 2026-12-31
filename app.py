"""CFST M3 Ultimate Load Predictor — Streamlit Web App.

Closed-form M2(H) equation (763-specimen database), empirical lower bound
(psi_emp = 0.86), and descriptive 7D Mahalanobis distance (DM) for
eccentrically loaded circular, square, and rectangular CFST columns.
"""

import io
import math
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CFST M2(H) Predictor",
    page_icon="🏛️",
    layout="wide",
)

M3_THETA = (0.9414, 0.0, 0.1470, 2.1509, 6.1346, 1.3704, 0.6871)
PSI_EMP = 0.86
DM_MU = [0.28449851403774756, 10.751505268546373, 37.61960474998534, 1.1612841495484885, 1.0310360173180544, 58.24981307208395, 367.98428824377487]
DM_SINV = [[32.46003360497564, 0.016137592542128838, 0.0540856876181076, 1.0716113596372778, 3.609371706954606, 0.031709356210404466, -0.008670534360013036], [0.016137592542129212, 0.017926186251548605, 0.0010593182776423246, -0.023506075282145905, 0.10638543387902773, -6.940005753020928e-05, 0.0002310285890400817], [0.05408568761810721, 0.0010593182776423235, 0.0025341802756449787, 0.052236418350283954, -0.01890397412801676, 0.0007150622752179649, -4.342958920584435e-05], [1.0716113596372594, -0.023506075282145957, 0.052236418350283934, 4.370400966788761, -1.1894929505019076, 0.06138906000691652, -0.009978979326023613], [3.6093717069546134, 0.10638543387902763, -0.018903974128016733, -1.189492950501903, 30.67852507573652, -0.0033356091752457765, -0.0006743570776176362], [0.03170935621040418, -6.940005753020912e-05, 0.0007150622752179648, 0.061389060006916525, -0.0033356091752459105, 0.0018541310817352232, -0.0002468905790755941], [-0.008670534360012819, 0.00023102858904008237, -4.342958920584411e-05, -0.009978979326023615, -0.000674357077617586, -0.00024689057907559405, 9.925649287242331e-05]]

TABLE3_BOUNDS = [
    ("e/H", 0.020, 1.430),
    ("L/H", 2.660, 41.360),
    ("H/t", 13.690, 220.940),
    ("ξ", 0.034, 5.490),
    ("H/B", 0.500, 2.027),
    ("fc", 18.4, 184.0),
    ("fy", 185.7, 1030.6),
]

EXAMPLES = {
    "C10 — Circular (Portolés et al., 2011)": ("Circular", 100.0, 100.0, 3.0, 3135.0, 50.0, 36.7, 322.0),
    "scp2-3-3 — Square (Han et al., 2001)": ("Square", 200.0, 200.0, 5.86, 2223.0, 50.0, 25.85, 321.0),
    "R100.150.5 — Rectangular (Hernández-Figueirido, 2012)": ("Rectangular", 150.0, 100.0, 5.0, 3135.0, 20.0, 91.04, 459.82),
}


def compute_cfst_m3(shape: str, B: float, H: float, t: float, L: float, e: float, fc: float, fy: float) -> dict:
    sh = shape.strip().capitalize()
    if sh.startswith("C"):
        sh = "Circular"
    elif sh.startswith("S"):
        sh = "Square"
    elif sh.startswith("R"):
        sh = "Rectangular"
    else:
        raise ValueError(f"Invalid shape: {shape}")

    if B <= 0 or t <= 0 or L <= 0 or e <= 0 or fc <= 0 or fy <= 0:
        raise ValueError("All dimensions, eccentricity, and material strengths must be > 0.")

    if sh == "Circular":
        H_eff = B
        if 2 * t >= B:
            raise ValueError("2*t must be less than diameter D.")
        S = B
        As = math.pi / 4.0 * (B ** 2 - (B - 2.0 * t) ** 2)
        Ac = math.pi / 4.0 * (B - 2.0 * t) ** 2
        HB = 1.0
    else:
        H_eff = B if sh == "Square" else H
        if H_eff <= 0 or 2 * t >= min(B, H_eff):
            raise ValueError("Depth H must be > 0 and 2*t < min(B, H).")
        S = H_eff
        As = B * H_eff - (B - 2.0 * t) * (H_eff - 2.0 * t)
        Ac = (B - 2.0 * t) * (H_eff - 2.0 * t)
        HB = H_eff / B

    N0 = (As * fy + Ac * fc) / 1000.0
    xi = (As * fy) / (Ac * fc)
    eS = e / S
    LS = L / S
    St = S / t

    a0, a1, b1, b2, c1, c2, c3 = M3_THETA
    A = a0 + a1 * (HB - 1.0)
    D1 = 1.0 + b1 * ((LS / 10.0) ** b2)
    D2 = 1.0 + c1 * (eS ** c2) / (1.0 + c3 * xi)
    Nu_pred = N0 * A / (D1 * D2)
    Nu_lower = PSI_EMP * Nu_pred

    x7 = np.array([eS, LS, St, xi, HB, fc, fy], dtype=float)
    diff = x7 - np.array(DM_MU, dtype=float)
    dm = float(np.sqrt(max(diff @ np.array(DM_SINV, dtype=float) @ diff, 0.0)))

    oob = [name for (name, lo, hi), val in zip(TABLE3_BOUNDS, x7) if val < lo or val > hi]
    if oob:
        level_en = f"Level D (Out of bounds: {', '.join(oob)})"
        level_vi = f"Level D (Ngoài miền: {', '.join(oob)})"
        level_code = "D"
    elif dm <= 3.64:
        level_en, level_vi, level_code = "Level A (Central Region)", "Level A (Trung tâm dữ liệu)", "A"
    elif dm <= 5.19:
        level_en, level_vi, level_code = "Level B (Moderate Boundary)", "Level B (Biên vừa)", "B"
    elif dm <= 6.99:
        level_en, level_vi, level_code = "Level C (Outer Boundary)", "Level C (Biên ngoài)", "C"
    else:
        level_en, level_vi, level_code = "Level D (Extrapolation)", "Level D (Ngoại suy)", "D"

    scope_en = "Exploratory (OOF MAPE 12.09% — verify independently)" if sh == "Rectangular" else "Best-supported internal scope (Circular / Square)"
    scope_vi = "Thăm dò (OOF MAPE 12.09% — cần kiểm chứng thêm)" if sh == "Rectangular" else "Hỗ trợ nội bộ tốt nhất (Circular / Square)"

    return {
        "shape": sh, "B": B, "H": H_eff, "t": t, "L": L, "e": e, "fc": fc, "fy": fy,
        "S": S, "As": As, "Ac": Ac, "N0": N0, "xi": xi, "eS": eS, "LS": LS, "St": St, "HB": HB,
        "Nu_pred": Nu_pred, "Nu_lower": Nu_lower, "DM": dm,
        "Level_en": level_en, "Level_vi": level_vi, "LevelCode": level_code,
        "Scope_en": scope_en, "Scope_vi": scope_vi,
    }


def plot_schematic(res: dict, is_vi: bool):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=150, gridspec_kw={"width_ratios": [1.35, 1.0]})
    B, H_val, t, e = res["B"], res["H"], res["t"], res["e"]
    lim = max(B, H_val, 2.2 * e) * 0.78

    # Cross-section
    ax1.set_aspect("equal")
    if res["shape"] == "Circular":
        r_out = B / 2.0
        r_in = r_out - t
        ax1.add_patch(patches.Circle((0, 0), r_out, facecolor="#475569", edgecolor="#0F172A", lw=1.5))
        ax1.add_patch(patches.Circle((0, 0), r_in, facecolor="#E2E8F0", edgecolor="#334155", lw=1.0))
        ax1.annotate("", xy=(r_out, -r_out - lim * 0.14), xytext=(-r_out, -r_out - lim * 0.14), arrowprops=dict(arrowstyle="<->", color="#334155"))
        ax1.text(0, -r_out - lim * 0.25, f"D={B:.0f}, t={t:.1f} mm", ha="center", fontsize=8.5)
    else:
        ax1.add_patch(patches.Rectangle((-B / 2, -H_val / 2), B, H_val, facecolor="#475569", edgecolor="#0F172A", lw=1.5))
        ax1.add_patch(patches.Rectangle((-B / 2 + t, -H_val / 2 + t), B - 2 * t, H_val - 2 * t, facecolor="#E2E8F0", edgecolor="#334155", lw=1.0))
        ax1.annotate("", xy=(B / 2, -H_val / 2 - lim * 0.14), xytext=(-B / 2, -H_val / 2 - lim * 0.14), arrowprops=dict(arrowstyle="<->", color="#334155"))
        ax1.text(0, -H_val / 2 - lim * 0.25, f"B={B:.0f}, t={t:.1f} mm", ha="center", fontsize=8.5)
        ax1.annotate("", xy=(-B / 2 - lim * 0.14, H_val / 2), xytext=(-B / 2 - lim * 0.14, -H_val / 2), arrowprops=dict(arrowstyle="<->", color="#334155"))
        ax1.text(-B / 2 - lim * 0.24, 0, f"H={H_val:.0f}", va="center", rotation=90, fontsize=8.5)

    ax1.axhline(0, color="#94A3B8", ls="--", lw=0.9)
    ax1.axvline(0, color="#94A3B8", ls="--", lw=0.9)
    ax1.text(lim * 0.05, -lim * 0.08, "C", fontsize=8.5, fontweight="bold", color="#475569")
    if e > H_val / 2.0:
        ax1.plot([0, 0], [H_val / 2.0, e], color="#DC2626", ls="--", lw=1.4)
    ax1.plot(0, e, "o", color="#DC2626", markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax1.annotate("", xy=(lim * 0.16, e), xytext=(lim * 0.16, 0), arrowprops=dict(arrowstyle="<->", color="#DC2626", lw=1.2))
    ax1.text(lim * 0.22, e / 2.0, f"e={e:.1f}", va="center", fontsize=8.5, fontweight="bold", color="#B91C1C")
    ax1.set_xlim(-lim * 1.15, lim * 1.15)
    ax1.set_ylim(-lim * 1.25, max(lim * 1.15, e * 1.25))
    ax1.axis("off")
    ax1.set_title("Mặt cắt ngang" if is_vi else "Cross-Section", fontsize=10, fontweight="bold", color="#163A5F")

    # Elevation
    cw = 0.24
    ax2.add_patch(patches.Rectangle((-cw / 2, 0), cw, 1.0, facecolor="#CBD5E1", edgecolor="#334155", lw=1.4))
    ax2.plot([0, 0], [-0.04, 1.04], color="#64748B", ls="--", lw=0.9)
    e_norm = min(max(e / max(H_val, 1.0) * cw, 0.08), 0.38)
    ax2.plot([-cw / 2 - 0.06, e_norm + 0.08], [1.0, 1.0], color="#1E293B", lw=2.4)
    ax2.plot([-cw / 2 - 0.06, e_norm + 0.08], [0.0, 0.0], color="#1E293B", lw=2.4)
    ax2.annotate("", xy=(e_norm, 1.01), xytext=(e_norm, 1.22), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0))
    ax2.annotate("", xy=(e_norm, -0.01), xytext=(e_norm, -0.22), arrowprops=dict(arrowstyle="->", color="#DC2626", lw=2.0))
    ax2.text(e_norm + 0.04, 1.14, "Nu", color="#B91C1C", fontsize=9, fontweight="bold")
    ax2.annotate("", xy=(-cw / 2 - 0.16, 1.0), xytext=(-cw / 2 - 0.16, 0.0), arrowprops=dict(arrowstyle="<->", color="#334155"))
    ax2.text(-cw / 2 - 0.26, 0.5, f"L={res['L']:.0f}", va="center", rotation=90, fontsize=8.5)
    ax2.set_xlim(-0.55, 0.65)
    ax2.set_ylim(-0.28, 1.30)
    ax2.axis("off")
    ax2.set_title("Sơ đồ cột (e1 = e2 = e)" if is_vi else "Elevation (e1 = e2 = e)", fontsize=10, fontweight="bold", color="#163A5F")
    plt.tight_layout()
    return fig


def plot_decay_curve(res: dict, is_vi: bool):
    es_grid = np.linspace(0.02, max(1.5, res["eS"] * 1.1), 80)
    nu_p = [compute_cfst_m3(res["shape"], res["B"], res["H"], res["t"], res["L"], float(es * res["S"]), res["fc"], res["fy"])["Nu_pred"] for es in es_grid]
    nu_l = [PSI_EMP * v for v in nu_p]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    ax.plot(es_grid, nu_p, color="#1D5B9B", lw=2.3, label="M2(H) Nu,pred")
    ax.plot(es_grid, nu_l, color="#0E7C6B", lw=1.8, ls="--", label="Lower bound 0.86 × Nu" if not is_vi else "Cận dưới 0.86 × Nu")
    ax.scatter([res["eS"]], [res["Nu_pred"]], color="#DC2626", s=60, zorder=5, edgecolor="white", linewidth=1.2)
    ax.annotate(f"({res['eS']:.2f}, {res['Nu_pred']:,.1f} kN)", xy=(res["eS"], res["Nu_pred"]), xytext=(8, 8), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#B91C1C")
    ax.set_xlabel("Tỷ số lệch tâm tương đối e/H" if is_vi else "Relative Eccentricity e/H", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Nu (kN)", fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5, frameon=True)
    plt.tight_layout()
    return fig


# ==============================================================================
# UI LAYOUT
# ==============================================================================
lang = st.sidebar.radio("Language / Ngôn ngữ", ["English", "Tiếng Việt"], index=0)
is_vi = lang == "Tiếng Việt"

st.title("CFST M2(H) Predictor" if not is_vi else "Phần mềm Dự báo Sức chịu tải Cột CFST (M2(H))")
st.caption(
    "Physics-guided, expert-consolidated closed-form equation M2(H) (763 specimens) | Empirical lower bound ψ = 0.86 | Descriptive 7D Mahalanobis distance (DM)"
    if not is_vi else
    "Phương trình giải tích đóng M2(H) (763 mẫu) | Cận dưới thực nghiệm ψ = 0.86 | Khoảng cách Mahalanobis mô tả 7D (DM)"
)

tab1, tab2, tab3 = st.tabs(
    ["1. Single Column" if not is_vi else "1. Tính toán 1 cột",
     "2. Batch Excel / CSV" if not is_vi else "2. Tính hàng loạt Excel / CSV",
     "3. Equation & Scope" if not is_vi else "3. Phương trình & Phạm vi"]
)

with tab1:
    col_in, col_out = st.columns([1.0, 2.1], gap="large")
    with col_in:
        ex_name = st.selectbox("Load Experimental Example" if not is_vi else "Nạp ví dụ thực nghiệm", list(EXAMPLES.keys()))
        ex_vals = EXAMPLES[ex_name]
        shape = st.selectbox("Cross-Section Shape" if not is_vi else "Dạng tiết diện", ["Circular", "Square", "Rectangular"], index=["Circular", "Square", "Rectangular"].index(ex_vals[0]))
        B = st.number_input("Width / Diameter B or D (mm)" if not is_vi else "Bề rộng / Đường kính B hoặc D (mm)", min_value=10.0, value=float(ex_vals[1]), step=5.0)
        if shape in ("Circular", "Square"):
            H = B
            st.number_input("Section Depth H (mm)" if not is_vi else "Chiều cao tiết diện H (mm)", value=float(B), disabled=True)
        else:
            H = st.number_input("Section Depth H (mm)" if not is_vi else "Chiều cao tiết diện H (mm)", min_value=10.0, value=float(ex_vals[2]), step=5.0)
        t = st.number_input("Wall Thickness t (mm)" if not is_vi else "Bề dày thành ống t (mm)", min_value=0.5, value=float(ex_vals[3]), step=0.5)
        L = st.number_input("Column Length L (mm)" if not is_vi else "Chiều dài cột L (mm)", min_value=50.0, value=float(ex_vals[4]), step=50.0)
        e = st.number_input("End Eccentricity e (mm)" if not is_vi else "Độ lệch tâm e (mm)", min_value=0.5, value=float(ex_vals[5]), step=5.0)
        fc = st.number_input("Cylinder Concrete Strength fc (MPa)" if not is_vi else "Cường độ bê tông trụ fc (MPa)", min_value=5.0, value=float(ex_vals[6]), step=1.0)
        fy = st.number_input("Steel Yield Strength fy (MPa)" if not is_vi else "Giới hạn chảy thép fy (MPa)", min_value=100.0, value=float(ex_vals[7]), step=10.0)

    with col_out:
        try:
            res = compute_cfst_m3(shape, B, H, t, L, e, fc, fy)
            k1, k2, k3 = st.columns(3)
            k1.metric("Predicted Nu,pred (M2(H))" if not is_vi else "Sức chịu tải dự báo Nu,pred", f"{res['Nu_pred']:,.2f} kN")
            k2.metric("Lower Bound (0.86 × Nu)" if not is_vi else "Cận dưới (0.86 × Nu)", f"{res['Nu_lower']:,.2f} kN")
            k3.metric("Mahalanobis 7D (DM)", f"{res['DM']:.2f}", res["Level_vi"] if is_vi else res["Level_en"])

            st.info(
                f"**N₀ = {res['N0']:,.2f} kN** | **ξ = {res['xi']:.3f}** | **H = {res['S']:.1f} mm** | **e/H = {res['eS']:.3f}** | **L/H = {res['LS']:.2f}** | **H/t = {res['St']:.1f}** | **H/B = {res['HB']:.3f}**\n\n"
                + (res["Scope_vi"] if is_vi else res["Scope_en"])
            )

            c_fig1, c_fig2 = st.columns(2)
            with c_fig1:
                fig_s = plot_schematic(res, is_vi)
                st.pyplot(fig_s, use_container_width=True)
                plt.close(fig_s)
            with c_fig2:
                fig_c = plot_decay_curve(res, is_vi)
                st.pyplot(fig_c, use_container_width=True)
                plt.close(fig_c)
        except Exception as exc:
            st.error(str(exc))

with tab2:
    tmpl_df = pd.DataFrame([
        {"Specimen_ID": nm.split()[0], "Shape": v[0], "B": v[1], "H": v[2], "t": v[3], "L": v[4], "e": v[5], "fc": v[6], "fy": v[7]}
        for nm, v in EXAMPLES.items()
    ])
    buf_t = io.BytesIO()
    tmpl_df.to_excel(buf_t, index=False)
    st.download_button(
        "Download Input Template (.xlsx)" if not is_vi else "Tải file mẫu đầu vào (.xlsx)",
        data=buf_t.getvalue(),
        file_name="CFST_Input_Template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    uploaded = st.file_uploader("Upload Excel (.xlsx) or CSV (.csv)" if not is_vi else "Tải lên file Excel (.xlsx) hoặc CSV (.csv)", type=["xlsx", "csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        out_rows = []
        for idx, row in df_in.iterrows():
            try:
                sid = row.get("Specimen_ID", row.get("ID", f"M{idx+1}"))
                sh = str(row.get("Shape", row.get("Section_shape")))
                B_r = float(row.get("B", row.get("B (mm)")))
                H_r = float(row.get("H", row.get("H (mm)", B_r)))
                t_r = float(row.get("t", row.get("t (mm)")))
                L_r = float(row.get("L", row.get("L (mm)")))
                e_r = float(row.get("e", row.get("e (mm)")))
                fc_r = float(row.get("fc", row.get("fc_standardized")))
                fy_r = float(row.get("fy"))
                r = compute_cfst_m3(sh, B_r, H_r, t_r, L_r, e_r, fc_r, fy_r)
                out_rows.append({
                    "Specimen_ID": sid, "Shape": r["shape"], "B (mm)": r["B"], "H (mm)": r["H"], "t (mm)": r["t"],
                    "L (mm)": r["L"], "e (mm)": r["e"], "fc (MPa)": r["fc"], "fy (MPa)": r["fy"],
                    "N0 (kN)": round(r["N0"], 2), "ξ": round(r["xi"], 3),
                    "Nu_pred M2(H) (kN)": round(r["Nu_pred"], 2), "0.86*Nu (kN)": round(r["Nu_lower"], 2),
                    "DM_7D": round(r["DM"], 2), "Level": r["Level_vi"] if is_vi else r["Level_en"],
                })
            except Exception:
                pass
        if out_rows:
            df_out = pd.DataFrame(out_rows)
            st.success(f"Processed {len(df_out)} specimens." if not is_vi else f"Đã tính xong {len(df_out)} mẫu.")
            st.dataframe(df_out, use_container_width=True)
            buf_o = io.BytesIO()
            df_out.to_excel(buf_o, index=False)
            st.download_button(
                "Download Results (.xlsx)" if not is_vi else "Tải kết quả (.xlsx)",
                data=buf_o.getvalue(),
                file_name="CFST_M2H_Results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

with tab3:
    st.latex(r"N_{u,\mathrm{pred}} = \frac{N_00.9414}{\left[1 + 0.1470\left(\frac{L}{10H}\right)^{2.1509}\right]\left[1 + \frac{6.1346(e/H)^{1.3704}}{1 + 0.6871\xi}\right]}")
    st.markdown(
        "- **Database:** 763 experimental CFST specimens (424 Circular, 261 Square, 78 Rectangular) under equal end eccentricities ($e_1 = e_2 = e > 0$)."
        "\n- **Applicability:** Best-supported internal scope for Circular and Square CFST; Rectangular CFST ($N = 86$, OOF MAPE = 27.15%) is exploratory."
        "\n- **Empirical factor:** $\\psi_{\\mathrm{emp}} = 0.86$ (90.43% OOF coverage; descriptive OOF percentile reference, not a reliability-calibrated LRFD factor)."
    )
