"""
Beam-Column Design (SANS 10162-1) — Streamlit app.

H and I-section beam-columns under combined axial compression and biaxial flexure.
Implements Cl. 13.8.2 interaction checks (cross-sectional, overall member,
lateral-torsional buckling) plus the Eq. 6.26 biaxial moment check.

Reuses the viko_shared package for project info, save/load, and the central
dashboard. Calculation engine lives in calculations.py (pure functions,
unit-tested against textbook worked Example E6.1).
"""

import os

import pandas as pd
import streamlit as st

from viko_shared import (
    init_db,
    register_app,
    save_calculation,
    load_calculation,
    list_projects,
    list_members,
    list_calculations,
    render_project_info,
    project_info_is_complete,
)

from calculations import (
    Section, Material, Forces, Lengths, MomentShape,
    run_full_check,
)

# ---------------------------------------------------------------------------
# App metadata
# ---------------------------------------------------------------------------
APP_NAME    = "beam_column_design"
APP_DISPLAY = "Beam-Column Design (H/I, SANS 10162-1)"
APP_VERSION = "1.0.0"
CODE_STD    = "SANS 10162-1"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Beam-Column Design — SANS 10162-1",
    page_icon="🏛️",
    layout="wide",
)
st.title("H & I-Section Beam-Column Design")
st.caption(
    "Per SANS 10162-1 | Cl. 11, 13.3, 13.5, 13.6, 13.8.2, 13.8.4 | "
    "Class 1, 2, 3 doubly-symmetric I/H sections"
)

# ---------------------------------------------------------------------------
# Initialise shared DB and register this app
# ---------------------------------------------------------------------------
init_db()
register_app(
    app_name=APP_NAME,
    display_name=APP_DISPLAY,
    current_version=APP_VERSION,
    code_standard=CODE_STD,
    summary_schema={
        "fields": [
            "section", "section_type", "steel_grade", "section_class",
            "Cu_kN", "Mux_kNm", "Muy_kNm",
            "Cr_kN", "Mrx_kNm", "Mry_kNm",
            "governing_check", "governing_util", "status",
        ]
    },
)

# ---------------------------------------------------------------------------
# Project Info (shared sidebar component) — placed first so it sits at top
# ---------------------------------------------------------------------------
proj = render_project_info(location="sidebar", require_all=False)

# ---------------------------------------------------------------------------
# Load section databases
# ---------------------------------------------------------------------------
@st.cache_data
def load_sections():
    local_path = r"W:\Central Information\DESIGN\VIKO Design Tool\Beam-Column Design"

    if os.path.exists(local_path):
        h = pd.read_csv(os.path.join(local_path, "h_sections.csv"),
                        sep=";", decimal=",", encoding="utf-8-sig", dtype=str)
        i = pd.read_csv(os.path.join(local_path, "i_sections.csv"),
                        sep=";", decimal=",", encoding="utf-8-sig", dtype=str)
    else:
        h = pd.read_csv("h_sections.csv", sep=";", decimal=",",
                        encoding="utf-8-sig", dtype=str)
        i = pd.read_csv("i_sections.csv", sep=";", decimal=",",
                        encoding="utf-8-sig", dtype=str)

    h.columns = h.columns.str.strip()
    i.columns = i.columns.str.strip()

    for df in [h, i]:
        for col in df.columns:
            if col != "designation":
                df[col] = pd.to_numeric(df[col].str.replace(",", "."), errors="coerce")
    return h, i


h_df, i_df = load_sections()


# ---------------------------------------------------------------------------
# Load existing calculation (expander on main page)
# ---------------------------------------------------------------------------
with st.expander("📂 Load existing calculation", expanded=False):
    projects = list_projects()
    if not projects:
        st.info("No saved calculations yet. Save your first one below.")
    else:
        proj_options = {f"{p['project_number']} — {p['project_name']}": p["project_id"]
                        for p in projects}
        sel_proj_label = st.selectbox("Project", list(proj_options.keys()),
                                      key="load_proj")
        sel_proj_id = proj_options[sel_proj_label]

        members = [m for m in list_members(sel_proj_id)
                   if m["member_type"] == APP_NAME]
        if not members:
            st.info("This project has no beam-column calculations.")
        else:
            mem_options = {m["member_mark"]: m["member_id"] for m in members}
            sel_mem_label = st.selectbox("Member Mark", list(mem_options.keys()),
                                         key="load_mem")
            sel_mem_id = mem_options[sel_mem_label]

            calcs = list_calculations(sel_mem_id)
            if calcs:
                calc_labels = {
                    f"{c['created_at']} — {c['calc_label'] or '(no label)'} "
                    f"[{'CURRENT' if c['is_current'] else 'old'}]": c["calc_id"]
                    for c in calcs
                }
                sel_calc_label = st.selectbox("Revision", list(calc_labels.keys()),
                                              key="load_calc")
                sel_calc_id = calc_labels[sel_calc_label]

                if st.button("Load this calculation"):
                    loaded = load_calculation(sel_calc_id)
                    st.success(
                        f"Loaded calc {sel_calc_id}. "
                        f"Status: **{loaded['status'].upper()}** | "
                        f"Util: **{loaded['governing_utilisation']:.2f}** | "
                        f"App version: {loaded['app_version']}"
                    )
                    st.json({"inputs": loaded["inputs"], "summary": loaded["summary"]})
                    st.caption(
                        "Note: this displays the saved values. To rerun the calc, "
                        "re-enter the inputs in the sidebar using the values shown."
                    )

st.divider()

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR — INPUTS
# ═══════════════════════════════════════════════════════════════════════════

# ---- Section ----
st.sidebar.header("Section")
section_type = st.sidebar.radio("Section type", ["I-Section", "H-Section"],
                                index=1)

if section_type == "H-Section":
    df_use = h_df
else:
    df_use = i_df
designations = df_use["designation"].tolist()
selected = st.sidebar.selectbox("Designation", designations)
row = df_use[df_use["designation"] == selected].iloc[0]

# Extract section properties (raw CSV is in kN, cm, etc — convert to mm-base)
m_kg   = float(row["m"])
h      = float(row["h"])
b      = float(row["b"])
tw     = float(row["tw"])
tf     = float(row["tf"])
r_fil  = float(row["r"])
A      = float(row["A"])   * 1e3       # 10^3 mm^2 -> mm^2
hw     = float(row["d"])               # clear web depth (between fillets)
Ix     = float(row["Ix"])  * 1e6       # 10^6 mm^4 -> mm^4
Zex    = float(row["Zex"]) * 1e3
Sx     = float(row["Sx"])  * 1e3
rx     = float(row["rx"])
Iy     = float(row["Iy"])  * 1e6
Zey    = float(row["Zey"]) * 1e3
Sy     = float(row["Sy"])  * 1e3
ry     = float(row["ry"])
J      = float(row["J"])   * 1e3
Cw     = float(row["Cw"])  * 1e9       # 10^9 mm^6 -> mm^6

sec = Section(
    designation=selected, section_type=section_type,
    A=A, h=h, b=b, tw=tw, tf=tf, hw=hw,
    Ix=Ix, Iy=Iy, Sx=Sx, Sy=Sy, Zex=Zex, Zey=Zey,
    rx=rx, ry=ry, J=J, Cw=Cw,
)

# ---- Material ----
st.sidebar.header("Material")
steel_grades = {
    "S355JR — fy = 355 MPa": 355,
    "S275JR — fy = 275 MPa": 275,
    "S235JR — fy = 235 MPa": 235,
    "Custom...": None,
}
grade_label = st.sidebar.selectbox("Steel Grade", list(steel_grades.keys()))

if grade_label == "Custom...":
    fy = st.sidebar.number_input(
        "Custom fy (MPa)", min_value=200, max_value=700, value=355, step=5,
    )
else:
    fy = steel_grades[grade_label]
    if tf > 16:
        if   fy == 355: fy = 345
        elif fy == 275: fy = 265
        elif fy == 235: fy = 225

mfg = st.sidebar.radio(
    "Manufacturing type (sets parameter n)",
    ["Hot-rolled (n = 1.34)", "Welded stress-relieved (n = 2.24)"],
)
n_param = 1.34 if "1.34" in mfg else 2.24

mat = Material(fy=fy, n_param=n_param)

# ---- Frame type ----
st.sidebar.header("Frame")
frame_type = st.sidebar.radio(
    "Frame type",
    ["braced", "unbraced"],
    format_func=lambda s: s.capitalize(),
    help=(
        "Braced: U₁ amplification per Cl. 13.8.4 (member-effect P-δ).\n\n"
        "Unbraced: U₁ = 1.0 — caller is expected to have pre-amplified any "
        "sway moments (P-Δ) before entering them here."
    ),
)

# ---- Effective lengths for compression ----
st.sidebar.header("Effective Lengths — Compression")
st.sidebar.caption("Enter KL values. Set to 0 if that buckling mode is restrained.")

KLx = st.sidebar.number_input("KLx — about strong axis (mm)",
                              min_value=0, max_value=20000, value=3200, step=100)
KLy = st.sidebar.number_input("KLy — about weak axis (mm)",
                              min_value=0, max_value=20000, value=3200, step=100)
KLz = st.sidebar.number_input("KLz — torsional (mm)",
                              min_value=0, max_value=20000, value=3200, step=100)

# ---- Unbraced length for LTB ----
st.sidebar.header("Unbraced Length — LTB")
KL_LTB = st.sidebar.number_input(
    "KL for lateral-torsional buckling (mm)",
    min_value=0, max_value=20000, value=3200, step=100,
    help="Distance between lateral supports (= the unbraced length of the "
         "compression flange). May be shorter than the compression KL.",
)

lengths = Lengths(KLx=KLx, KLy=KLy, KLz=KLz, KL_LTB=KL_LTB)

# ---- Factored actions ----
st.sidebar.header("Factored Actions")
Cu  = st.sidebar.number_input("Cu — factored axial compression (kN)",
                              min_value=0.0, value=2200.0, step=10.0)
Mux = st.sidebar.number_input("Mux — factored moment about strong axis (kNm)",
                              min_value=0.0, value=240.0, step=5.0)
Muy = st.sidebar.number_input("Muy — factored moment about weak axis (kNm)",
                              min_value=0.0, value=0.0, step=5.0)
forces = Forces(Cu=Cu, Mux=Mux, Muy=Muy)

# ---- Moment shape factors ----
st.sidebar.header("Moment Shape Factors")

st.sidebar.markdown("**ω₁ₓ — strong-axis amplification (Cl. 13.8.4)**")
omega1x_method = st.sidebar.radio(
    "ω₁ₓ method",
    ["0.85", "1.0", "user_kappa"],
    format_func=lambda s: {
        "0.85": "ω₁ₓ = 0.85 (default, no transverse load)",
        "1.0":  "ω₁ₓ = 1.0  (transverse load, distributed or point)",
        "user_kappa": "ω₁ₓ = 0.6 − 0.4κ  (≥ 0.4)  — end-moment ratio",
    }[s],
    key="om1x_method",
)
omega1x_kappa = 0.0
if omega1x_method == "user_kappa":
    omega1x_kappa = st.sidebar.slider(
        "κₓ (= M_smaller / M_larger; + = double curvature)",
        -1.0, 1.0, 0.75, 0.05, key="om1x_kappa",
    )

st.sidebar.markdown("**ω₁ᵧ — weak-axis amplification**")
omega1y_method = st.sidebar.radio(
    "ω₁ᵧ method",
    ["0.85", "1.0", "user_kappa"],
    format_func=lambda s: {
        "0.85": "ω₁ᵧ = 0.85",
        "1.0":  "ω₁ᵧ = 1.0",
        "user_kappa": "ω₁ᵧ = 0.6 − 0.4κ  (≥ 0.4)",
    }[s],
    index=1,
    key="om1y_method",
)
omega1y_kappa = 0.0
if omega1y_method == "user_kappa":
    omega1y_kappa = st.sidebar.slider(
        "κᵧ", -1.0, 1.0, 0.0, 0.05, key="om1y_kappa",
    )

st.sidebar.markdown("**ω₂ — LTB moment-gradient factor (Cl. 13.6)**")
omega2_method = st.sidebar.radio(
    "ω₂ method",
    ["1.0", "user_kappa"],
    format_func=lambda s: {
        "1.0":  "ω₂ = 1.0 (transverse load, conservative)",
        "user_kappa": "ω₂ = 1.75 + 1.05κ + 0.3κ²  (≤ 2.5) — end moments",
    }[s],
    index=1,
    key="om2_method",
)
omega2_kappa = 0.0
if omega2_method == "user_kappa":
    omega2_kappa = st.sidebar.slider(
        "κ for ω₂ (+ = double curvature, more favourable)",
        -1.0, 1.0, 0.75, 0.05, key="om2_kappa",
    )

mshape = MomentShape(
    omega1x_method=omega1x_method, omega1x_kappa=omega1x_kappa,
    omega1y_method=omega1y_method, omega1y_kappa=omega1y_kappa,
    omega2_method=omega2_method,   omega2_kappa=omega2_kappa,
)

# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════
result = run_full_check(sec, mat, forces, lengths, mshape, frame_type=frame_type)

# ═══════════════════════════════════════════════════════════════════════════
# DISPLAY
# ═══════════════════════════════════════════════════════════════════════════

# ---- Section properties strip ----
st.subheader("Section properties")
props = {
    "Designation":   selected,
    "Section type":  section_type,
    "Mass m":        f"{m_kg:.1f} kg/m",
    "Depth h":       f"{h:.1f} mm",
    "Width b":       f"{b:.1f} mm",
    "tw":            f"{tw:.1f} mm",
    "tf":            f"{tf:.1f} mm",
    "Web hw":        f"{hw:.1f} mm",
    "A":             f"{A:.0f} mm²",
    "Ix":            f"{Ix:.2e} mm⁴",
    "Iy":            f"{Iy:.2e} mm⁴",
    "Sx":            f"{Sx:.2e} mm³",
    "Sy":            f"{Sy:.2e} mm³",
    "Zex":           f"{Zex:.2e} mm³",
    "Zey":           f"{Zey:.2e} mm³",
    "rx":            f"{rx:.1f} mm",
    "ry":            f"{ry:.1f} mm",
    "J":             f"{J:.2e} mm⁴",
    "Cw":            f"{Cw:.2e} mm⁶",
    "fy (used)":     f"{fy} MPa",
}
cols = st.columns(4)
for i, (k, v) in enumerate(props.items()):
    cols[i % 4].markdown(f"**{k}:** {v}")

st.divider()

# ---- Hard stop if Class 4 ----
if result.get("blocked"):
    st.error(f"⛔ **Section blocked.** {result['reason']}")
    c = result["classification"]
    st.write(f"- Flange class: **{c['flange_class']}** "
             f"(b₁/tf = {c['flange_info']['ratio']:.2f})")
    st.write(f"- Web class: **{c['web_class']}** "
             f"(hw/tw = {c['web_info']['ratio']:.2f})")
    st.stop()

# ---- Headline ----
gov_check = result["governing"]["check"]
gov_util  = result["governing"]["utilisation"]
status_icon = "✅ PASS" if result["ok"] else "❌ FAIL"

st.subheader("Headline result")
hc1, hc2, hc3, hc4 = st.columns(4)
hc1.metric("Section class",      result["classification"]["section_class"])
hc2.metric("Governing check",    gov_check.replace("_", " ").title())
hc3.metric("Governing util.",    f"{gov_util:.3f}")
hc4.metric("Status",             status_icon)

st.divider()

# ---- The four checks displayed side-by-side ----
st.subheader("Interaction checks (Cl. 13.8.2 + Eq. 6.26)")

check_titles = {
    "cross_sectional":   "(a) Cross-sectional strength",
    "overall_member":    "(b) Overall member strength",
    "lateral_torsional": "(c) Lateral-torsional buckling",
    "biaxial_moments":   "(d) Biaxial moments (Eq. 6.26)",
}

ck = result["checks"]
amp = result["amplification"]

cc = st.columns(4)
for i, key in enumerate(["cross_sectional", "overall_member",
                         "lateral_torsional", "biaxial_moments"]):
    with cc[i]:
        st.markdown(f"**{check_titles[key]}**")
        chk = ck[key]
        if not chk.get("applicable", True):
            st.info("Not applicable")
            st.caption(chk["rule"])
            continue
        ok_icon = "✅" if chk["ok"] else "❌"
        st.metric("Utilisation", f"{chk['util']:.3f}", delta=ok_icon)
        if key == "biaxial_moments":
            st.caption(
                f"= Mux/Mrx + Muy/Mry\n\n"
                f"Mrx = {chk['Mrx_used_kNm']:.1f} kNm (with LTB)\n\n"
                f"Mry = {chk['Mry_used_kNm']:.1f} kNm"
            )
        else:
            st.caption(
                f"Cu/Cr term    = {chk['axial_term']:.3f}\n\n"
                f"0.85·U₁ₓ·Mux/Mrx = {chk['Mx_term']:.3f}\n\n"
                f"β·U₁ᵧ·Muy/Mry    = {chk['My_term']:.3f}"
            )

st.divider()

# ---- Detailed breakdown (expander) ----
with st.expander("🔎 Detailed breakdown — classification, resistances, factors",
                 expanded=False):

    # 1. Classification
    st.markdown("#### 1. Section classification (Cl. 11 + Eq. 6.1)")
    c = result["classification"]
    fi, wi = c["flange_info"], c["web_info"]
    cls_rows = [
        ("Flange b₁/tf",              f"{fi['ratio']:.2f}"),
        ("Flange Class 1 limit",      f"{fi['limit_c1']:.2f}"),
        ("Flange Class 2 limit",      f"{fi['limit_c2']:.2f}"),
        ("Flange Class 3 limit",      f"{fi['limit_c3']:.2f}"),
        ("→ Flange class",            c["flange_class"]),
        ("Web hw/tw",                 f"{wi['ratio']:.2f}"),
        ("Cu / (φCy)",                f"{wi['Cu_over_phiCy']:.3f}"),
        ("Axial reduction factor",    f"{wi['axial_reduction_factor']:.3f}"),
        ("Web Class 1 limit (Eq.6.1)",f"{wi['limit_c1']:.2f}"),
        ("Web Class 2 limit",         f"{wi['limit_c2']:.2f}"),
        ("Web Class 3 limit",         f"{wi['limit_c3']:.2f}"),
        ("→ Web class",               c["web_class"]),
        ("→ Section class (max)",     c["section_class"]),
    ]
    st.dataframe(pd.DataFrame(cls_rows, columns=["Parameter", "Value"]),
                 hide_index=True, use_container_width=True)

    # 2. Compressive resistance
    st.markdown("#### 2. Compressive resistance (Cl. 13.3)")
    cr = result["compressive_resistance"]
    cr_rows = [
        ("fe_x = π²E/(KLx/rx)²",     f"{cr['fe_x_MPa']:.1f} MPa" if cr['fe_x_MPa'] else "—"),
        ("fe_y = π²E/(KLy/ry)²",     f"{cr['fe_y_MPa']:.1f} MPa" if cr['fe_y_MPa'] else "—"),
        ("fe_z (torsional)",         f"{cr['fe_z_MPa']:.1f} MPa" if cr['fe_z_MPa'] else "—"),
        ("λx = √(fy/fex)",           f"{cr['lambda_x']:.3f}"),
        ("λy = √(fy/fey)",           f"{cr['lambda_y']:.3f}"),
        ("λz = √(fy/fez)",           f"{cr['lambda_z']:.3f}"),
        ("Cr_x",                     f"{cr['Cr_x_kN']:.1f} kN" if cr['Cr_x_kN'] else "—"),
        ("Cr_y",                     f"{cr['Cr_y_kN']:.1f} kN" if cr['Cr_y_kN'] else "—"),
        ("Cr_z",                     f"{cr['Cr_z_kN']:.1f} kN" if cr['Cr_z_kN'] else "—"),
        ("Cr governing",             f"{cr['Cr_governing_kN']:.1f} kN ({cr['governing_mode']})"),
        ("─── Cr per check ───",     ""),
        ("Cr at λ=0 (cross-sec)",    f"{cr['Cr_lambda0_kN']:.1f} kN  = φ·A·fy"),
        ("Cr (overall member)",      f"{cr['Cr_overall_kN']:.1f} kN  — {cr['Cr_overall_basis']}"),
        ("Cr (LTB check)",           f"{cr['Cr_LTB_kN']:.1f} kN  — {cr['Cr_LTB_basis']}"),
    ]
    st.dataframe(pd.DataFrame(cr_rows, columns=["Parameter", "Value"]),
                 hide_index=True, use_container_width=True)

    # 3. Moment resistance
    st.markdown("#### 3. Moment resistance (Cl. 13.5 / 13.6)")
    mr = result["moment_resistance"]
    mr_rows = [
        ("M_ref (basis)",            f"{mr['x_axis']['M_ref_kNm']:.1f} kNm  "
                                     f"({mr['x_axis']['M_ref_label']})"),
        ("Mrx_full = φ·M_ref",       f"{mr['Mrx_full_kNm']:.1f} kNm  "
                                     f"(used in checks (a) and (b))"),
        ("ω₂ used",                  f"{mr['omega2_used']:.3f}"),
        ("Mcr (Eq. 5.10)",           f"{mr['x_axis']['Mcr_kNm']:.1f} kNm"
                                     if mr['x_axis']['Mcr_kNm'] else "— (KL_LTB = 0, restrained)"),
        ("LTB branch",               mr['x_axis']['branch']),
        ("Mrx (with LTB)",           f"{mr['Mrx_LTB_kNm']:.1f} kNm  (used in check (c))"),
        ("Mry",                      f"{mr['Mry_kNm']:.1f} kNm  ({mr['y_axis']['rule']})"),
    ]
    st.dataframe(pd.DataFrame(mr_rows, columns=["Parameter", "Value"]),
                 hide_index=True, use_container_width=True)

    # 4. Amplification factors
    st.markdown("#### 4. Amplification factors (Cl. 13.8.4)")
    amp_rows = [
        ("ω₁ₓ used",                 f"{amp['omega1x_used']:.3f}"),
        ("ω₁ᵧ used",                 f"{amp['omega1y_used']:.3f}"),
        ("Cex = π²·E·Ix/KLx²",       f"{amp['Cex_kN']:.0f} kN"),
        ("Cey = π²·E·Iy/KLy²",       f"{amp['Cey_kN']:.0f} kN"),
        ("U₁ₓ (raw, computed)",      f"{amp['U1x_raw']:.3f}"),
        ("U₁ᵧ (raw, computed)",      f"{amp['U1y_raw']:.3f}"),
        ("─── Per-check values ───", ""),
        ("U₁ₓ used in check (a)",    f"{amp['U1x_a (cross-sec)']:.3f}  (≥1.0 floor)"),
        ("U₁ₓ used in check (b)",    f"{amp['U1x_b (overall)']:.3f}  (no floor)"),
        ("U₁ₓ used in check (c)",    f"{amp['U1x_c (LTB)']:.3f}  (≥1.0 floor)"),
        ("β in check (a)",           f"{amp['beta_a (cross-sec)']:.3f}  (fixed at 0.6)"),
        ("β in checks (b)+(c)",      f"{amp['beta_bc (overall+LTB)']:.3f}  "
                                     f"(= 0.6 + 0.4·λy, max 0.85)"),
    ]
    st.dataframe(pd.DataFrame(amp_rows, columns=["Parameter", "Value"]),
                 hide_index=True, use_container_width=True)

# ---- Save ----
st.divider()
st.subheader("Save calculation")

if not project_info_is_complete(proj):
    st.info(
        "Fill in **Project Number, Project Name, Member Mark, and Designer** "
        "in the sidebar to enable saving."
    )
else:
    # ---- Build payloads ----
    inputs_payload = {
        "section_type":     section_type,
        "designation":      selected,
        "steel_grade":      grade_label.split("—")[0].strip(),
        "fy_MPa":           fy,
        "manufacturing":    "hot_rolled" if n_param == 1.34 else "welded_stress_relieved",
        "frame_type":       frame_type,
        "KLx_mm":           KLx,
        "KLy_mm":           KLy,
        "KLz_mm":           KLz,
        "KL_LTB_mm":        KL_LTB,
        "Cu_kN":            Cu,
        "Mux_kNm":          Mux,
        "Muy_kNm":          Muy,
        "omega1x_method":   omega1x_method,
        "omega1x_kappa":    omega1x_kappa,
        "omega1y_method":   omega1y_method,
        "omega1y_kappa":    omega1y_kappa,
        "omega2_method":    omega2_method,
        "omega2_kappa":     omega2_kappa,
    }

    # results: the full engine output (already JSON-friendly)
    results_payload = result

    # summary: compact subset for dashboard
    summary_payload = {
        "section":         selected,
        "section_type":    section_type,
        "steel_grade":     grade_label.split("—")[0].strip(),
        "section_class":   result["classification"]["section_class"],
        "Cu_kN":           Cu,
        "Mux_kNm":         Mux,
        "Muy_kNm":         Muy,
        "Cr_kN":           round(result["compressive_resistance"]["Cr_governing_kN"], 1),
        "Mrx_kNm":         round(result["moment_resistance"]["Mrx_LTB_kNm"], 1),
        "Mry_kNm":         round(result["moment_resistance"]["Mry_kNm"], 1),
        "governing_check": gov_check,
        "governing_util":  round(gov_util, 3),
        "status":          "pass" if result["ok"] else "fail",
    }

    st.caption(
        f"Will save under: **{proj['project_number']} → {proj['member_mark']}** "
        f"(beam-column)"
    )
    if st.button("💾 Save to project library", type="primary"):
        try:
            calc_id = save_calculation(
                project_number=proj["project_number"],
                project_name=proj["project_name"],
                member_mark=proj["member_mark"],
                member_type=APP_NAME,
                app_name=APP_NAME,
                app_version=APP_VERSION,
                inputs=inputs_payload,
                results=results_payload,
                summary=summary_payload,
                status="pass" if result["ok"] else "fail",
                governing_utilisation=gov_util,
                created_by=proj["designer"],
                calc_label=proj.get("calc_label", ""),
            )
            st.success(
                f"✅ Saved as calc #{calc_id} — "
                f"{proj['project_number']} / {proj['member_mark']} "
                f"({'PASS' if result['ok'] else 'FAIL'})"
            )
        except Exception as e:
            st.error(f"Save failed: {e}")