"""
calculations.py — SANS 10162-1 Beam-Column Design (H/I sections)

Pure-function calculation engine. No Streamlit dependency. All inputs are
plain Python types so the module is easy to unit-test.

Public entry point:
    run_full_check(section, material, forces, lengths, moment_shape, frame_type)
        -> dict (full results payload, ready for viko_db)

Convention for units (must be enforced by the caller):
    Lengths       : mm
    Areas         : mm^2
    Section moduli: mm^3   (Sx, Sy, Zex, Zey)
    Inertias      : mm^4   (Ix, Iy, J)
    Warping const.: mm^6   (Cw)
    Stresses      : MPa
    Forces        : kN     (Cu, Cr, Cf)
    Moments       : kNm    (Mux, Muy, Mrx, Mry, Mp, Mcr)

References below are to:
    SANS 10162-1:2011 (the Code), and
    "Design of Structural Steelwork to SANS 10162 - Edition 3 - 2013"
    (the textbook), Ch. 5 (beams) and Ch. 6 (beam-columns).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

E = 200_000.0          # MPa
G = 77_000.0           # MPa
PHI = 0.90             # resistance factor (Cl. 13.1)


# ---------------------------------------------------------------------------
# Input dataclasses (small, explicit, no surprises)
# ---------------------------------------------------------------------------

@dataclass
class Section:
    """Section properties in raw mm-based units (already converted by caller)."""
    designation: str
    section_type: str          # "I-Section" or "H-Section"
    A: float                   # mm^2
    h: float                   # mm (overall depth)
    b: float                   # mm (flange width)
    tw: float                  # mm
    tf: float                  # mm
    hw: float                  # mm (clear web depth, "d" in CSV)
    Ix: float                  # mm^4
    Iy: float                  # mm^4
    Sx: float                  # mm^3 (plastic modulus, x-axis)
    Sy: float                  # mm^3 (plastic modulus, y-axis)
    Zex: float                 # mm^3 (elastic modulus, x-axis)
    Zey: float                 # mm^3 (elastic modulus, y-axis)
    rx: float                  # mm
    ry: float                  # mm
    J: float                   # mm^4
    Cw: float                  # mm^6


@dataclass
class Material:
    fy: float                  # MPa (post-thickness-adjustment value if applicable)
    n_param: float = 1.34      # 1.34 hot-rolled, 2.24 welded stress-relieved


@dataclass
class Forces:
    """All factored forces. Compression positive."""
    Cu: float                  # kN
    Mux: float                 # kNm  (factored moment about strong axis)
    Muy: float                 # kNm  (factored moment about weak axis)


@dataclass
class Lengths:
    """All lengths in mm. KL = effective length."""
    KLx: float                 # for compressive resistance about x
    KLy: float                 # for compressive resistance about y
    KLz: float                 # for torsional buckling
    KL_LTB: float              # unbraced length for LTB (Cl. 13.6)


@dataclass
class MomentShape:
    """
    Moment-shape factors per Cl. 13.8.4 (omega_1) and Cl. 13.6 (omega_2).
    Each factor has a method ("0.85", "1.0", or "user_kappa") and, if user_kappa,
    a kappa value (M_smaller / M_larger; positive = double curvature).
    """
    omega1x_method: Literal["0.85", "1.0", "user_kappa"]
    omega1x_kappa: float = 0.0
    omega1y_method: Literal["0.85", "1.0", "user_kappa"] = "1.0"
    omega1y_kappa: float = 0.0
    omega2_method: Literal["1.0", "user_kappa"] = "1.0"
    omega2_kappa: float = 0.0


FrameType = Literal["braced", "unbraced"]


# ---------------------------------------------------------------------------
# Helper: omega_1 (Eq. 6.9)  and  omega_2 (Eq. 5.11)
# ---------------------------------------------------------------------------

def omega_1(method: str, kappa: float) -> float:
    """Cl. 13.8.4. omega_1 = 0.6 - 0.4 kappa, with floor of 0.4."""
    if method == "0.85":
        return 0.85
    if method == "1.0":
        return 1.0
    if method == "user_kappa":
        return max(0.6 - 0.4 * kappa, 0.4)
    raise ValueError(f"Unknown omega_1 method: {method!r}")


def omega_2(method: str, kappa: float) -> float:
    """Cl. 13.6. omega_2 = 1.75 + 1.05 kappa + 0.3 kappa^2, capped at 2.5."""
    if method == "1.0":
        return 1.0
    if method == "user_kappa":
        val = 1.75 + 1.05 * kappa + 0.3 * kappa**2
        return min(val, 2.5)
    raise ValueError(f"Unknown omega_2 method: {method!r}")


# ---------------------------------------------------------------------------
# Section classification (Cl. 11 + Eq. 6.1 for web in combined action)
# ---------------------------------------------------------------------------

def classify_flange(b: float, tf: float, fy: float) -> tuple[int, dict]:
    """
    Outstand of compression flange. Cl. 11 / Table 4.
    Returns (class, info_dict).
    """
    b1 = b / 2.0
    ratio = b1 / tf
    lim_c1 = 145.0 / math.sqrt(fy)   # Class 1
    lim_c2 = 170.0 / math.sqrt(fy)   # Class 2
    lim_c3 = 200.0 / math.sqrt(fy)   # Class 3

    if ratio <= lim_c1:
        cls = 1
    elif ratio <= lim_c2:
        cls = 2
    elif ratio <= lim_c3:
        cls = 3
    else:
        cls = 4

    return cls, {
        "ratio": ratio,
        "limit_c1": lim_c1,
        "limit_c2": lim_c2,
        "limit_c3": lim_c3,
        "rule": "b1/tf vs 145/170/200 over sqrt(fy)  [Cl. 11, Table 4]",
    }


def classify_web_combined(hw: float, tw: float, fy: float,
                          Cu: float, A: float, phi: float = PHI) -> tuple[int, dict]:
    """
    Web in combined axial compression and bending. Cl. 11 / Table 4 + Eq. 6.1.
    The Class 1 limit reduces with axial load via the Cu/(phi*Cy) factor.
    Class 2 and Class 3 limits use the same axial-reducing form (textbook p.193).

    Cu in kN; A in mm^2; fy in MPa.
    """
    Cy = A * fy / 1000.0   # kN  (axial yield force = A*fy)
    ratio = hw / tw

    # Axial-load reduction factor (Eq. 6.1 form)
    red = max(1.0 - 0.39 * Cu / (phi * Cy), 0.0)

    # SANS 10162-1 / textbook Table 4 limits for webs subject to combined action
    lim_c1 = (1100.0 / math.sqrt(fy)) * red
    lim_c2 = (1700.0 / math.sqrt(fy)) * red
    lim_c3 = (1900.0 / math.sqrt(fy)) * red

    if ratio <= lim_c1:
        cls = 1
    elif ratio <= lim_c2:
        cls = 2
    elif ratio <= lim_c3:
        cls = 3
    else:
        cls = 4

    return cls, {
        "ratio": ratio,
        "Cy_kN": Cy,
        "Cu_over_phiCy": Cu / (phi * Cy) if Cy > 0 else 0.0,
        "axial_reduction_factor": red,
        "limit_c1": lim_c1,
        "limit_c2": lim_c2,
        "limit_c3": lim_c3,
        "rule": "Eq. 6.1 form — axial-reduced 1100/1700/1900 over sqrt(fy)",
    }


def classify_section(sec: Section, mat: Material, Cu: float) -> dict:
    """
    Returns:
      {
        "flange_class": int,
        "web_class":    int,
        "section_class": int  (= max of the two — most-restrictive),
        "flange_info": {...},
        "web_info":    {...},
      }
    """
    fcls, finfo = classify_flange(sec.b, sec.tf, mat.fy)
    wcls, winfo = classify_web_combined(sec.hw, sec.tw, mat.fy, Cu, sec.A)
    section_class = max(fcls, wcls)
    return {
        "flange_class":  fcls,
        "web_class":     wcls,
        "section_class": section_class,
        "flange_info":   finfo,
        "web_info":      winfo,
    }


# ---------------------------------------------------------------------------
# Compressive resistance (Cl. 13.3)
# ---------------------------------------------------------------------------

def euler_stress(KL: float, r: float) -> float:
    """fe = pi^2 * E / (KL/r)^2.   Returns +inf if KL <= 0 (laterally restrained)."""
    if KL <= 0:
        return float("inf")
    return math.pi**2 * E / (KL / r)**2


def torsional_euler_stress(sec: Section, KLz: float) -> float:
    """
    fez per Cl. 13.3.2(b) for a doubly-symmetric I/H section.
    fez = (pi^2 * E * Cw / KLz^2  +  G*J) / (A * r0^2)
    where r0^2 = rx^2 + ry^2  (shear centre at centroid for doubly-symmetric).
    """
    if KLz <= 0:
        return float("inf")
    r0_sq = sec.rx**2 + sec.ry**2
    return (math.pi**2 * E * sec.Cw / KLz**2 + G * sec.J) / (sec.A * r0_sq)


def Cr_from_lambda(A: float, fy: float, lam: float, n: float,
                   phi: float = PHI) -> float:
    """
    Cr = phi * A * fy * (1 + lambda^(2n))^(-1/n)    [kN]
    Eq. 4.24 / Cl. 13.3.1.
    """
    return phi * A * fy * (1.0 + lam**(2 * n))**(-1.0 / n) / 1000.0


def compressive_resistance(sec: Section, mat: Material,
                           lengths: Lengths) -> dict:
    """
    Compute Cr about each axis and the governing Cr.

    Returns dict with:
      Cr_x_kN, Cr_y_kN, Cr_z_kN (None if KL=0),
      lambda_x, lambda_y, lambda_z,
      fe_x, fe_y, fe_z,
      Cr_governing_kN, governing_mode,
      Cr_lambda0_kN          (for cross-sectional check, lambda=0 -> Cr=phi*A*fy)
    """
    fex = euler_stress(lengths.KLx, sec.rx)
    fey = euler_stress(lengths.KLy, sec.ry)
    fez = torsional_euler_stress(sec, lengths.KLz)

    def safe_lam(fe: float) -> float:
        if not math.isfinite(fe):
            return 0.0
        return math.sqrt(mat.fy / fe)

    lam_x = safe_lam(fex)
    lam_y = safe_lam(fey)
    lam_z = safe_lam(fez)

    # Cr about each axis (None if that mode is restrained)
    Cr_x = Cr_from_lambda(sec.A, mat.fy, lam_x, mat.n_param) if lengths.KLx > 0 else None
    Cr_y = Cr_from_lambda(sec.A, mat.fy, lam_y, mat.n_param) if lengths.KLy > 0 else None
    Cr_z = Cr_from_lambda(sec.A, mat.fy, lam_z, mat.n_param) if lengths.KLz > 0 else None

    # Governing
    candidates = []
    if Cr_x is not None: candidates.append((Cr_x, "x-axis flexural buckling", "x"))
    if Cr_y is not None: candidates.append((Cr_y, "y-axis flexural buckling", "y"))
    if Cr_z is not None: candidates.append((Cr_z, "torsional buckling",        "z"))
    if not candidates:
        # All restrained -> Cr at lambda=0
        Cr_gov = PHI * sec.A * mat.fy / 1000.0
        gov_mode, gov_axis = "yield (all restrained)", "—"
    else:
        Cr_gov, gov_mode, gov_axis = min(candidates, key=lambda t: t[0])

    # Cr at lambda=0 (cross-sectional check)
    Cr_lam0 = PHI * sec.A * mat.fy / 1000.0

    return {
        "fe_x_MPa": fex if math.isfinite(fex) else None,
        "fe_y_MPa": fey if math.isfinite(fey) else None,
        "fe_z_MPa": fez if math.isfinite(fez) else None,
        "lambda_x": lam_x, "lambda_y": lam_y, "lambda_z": lam_z,
        "Cr_x_kN":  Cr_x,  "Cr_y_kN":  Cr_y,  "Cr_z_kN": Cr_z,
        "Cr_governing_kN": Cr_gov,
        "governing_mode":  gov_mode,
        "governing_axis":  gov_axis,
        "Cr_lambda0_kN":   Cr_lam0,
    }


# ---------------------------------------------------------------------------
# Moment resistance — strong axis with LTB (Cl. 13.5/13.6) and weak axis
# ---------------------------------------------------------------------------

def Mp_x(sec: Section, fy: float) -> float:
    """Plastic moment, strong axis, in kNm."""
    return sec.Sx * fy / 1e6


def Mp_y(sec: Section, fy: float) -> float:
    """Plastic moment, weak axis, in kNm."""
    return sec.Sy * fy / 1e6


def My_x(sec: Section, fy: float) -> float:
    """Yield moment, strong axis (Class 3), in kNm."""
    return sec.Zex * fy / 1e6


def My_y(sec: Section, fy: float) -> float:
    """Yield moment, weak axis (Class 3), in kNm."""
    return sec.Zey * fy / 1e6


def Mcr_x(sec: Section, KL_LTB: float, omega2: float) -> float:
    """
    Critical elastic moment, strong-axis LTB, Eq. 5.10 / Cl. 13.6(a). kNm.

        Mcr = (omega2 * pi / KL) * sqrt( E*Iy*GJ + (pi*E/KL)^2 * Iy*Cw )

    (Equivalent algebraic forms exist; this matches the textbook's Eq. 5.10.)
    """
    if KL_LTB <= 0:
        return float("inf")
    term_GJ = E * sec.Iy * G * sec.J
    term_Cw = (math.pi * E / KL_LTB)**2 * sec.Iy * sec.Cw
    Mcr_Nmm = (omega2 * math.pi / KL_LTB) * math.sqrt(term_GJ + term_Cw)
    return Mcr_Nmm / 1e6


def moment_resistance_x(sec: Section, mat: Material,
                        section_class: int,
                        KL_LTB: float, omega2_val: float) -> dict:
    """
    Strong-axis moment resistance Mrx considering LTB.

    Cl. 13.5 / Cl. 13.6:
      - Class 1, 2: M_p (plastic) = Sx * fy
      - Class 3:    M_y (yield)   = Zex * fy

      LTB branches:
        Mcr > 0.67 * M_ref  -> transition zone:  Mr = 1.15 phi M_ref (1 - 0.28 M_ref/Mcr) <= phi M_ref
        Mcr <= 0.67 * M_ref -> elastic:          Mr = phi * Mcr

      where M_ref = Mp (Class 1, 2) or My (Class 3, per Cl. 13.6(b))
    """
    if section_class in (1, 2):
        M_ref = Mp_x(sec, mat.fy)
        m_ref_label = "Mp (= Sx fy)"
        Mr_full = PHI * M_ref          # full plastic resistance, no LTB
    elif section_class == 3:
        M_ref = My_x(sec, mat.fy)
        m_ref_label = "My (= Zex fy)"
        Mr_full = PHI * M_ref          # phi * My  (Eq. 5.2 form)
    else:
        raise ValueError("Class 4 sections not supported in this app.")

    Mcr = Mcr_x(sec, KL_LTB, omega2_val)

    # Branch
    if not math.isfinite(Mcr):
        # KL_LTB = 0 -> beam is fully restrained against LTB -> Mr = Mr_full
        branch = "fully_restrained"
        Mrx = Mr_full
    elif Mcr > 0.67 * M_ref:
        # Transition zone (Eq. 5.8)
        Mrx_trans = 1.15 * PHI * M_ref * (1.0 - 0.28 * M_ref / Mcr)
        Mrx = min(Mrx_trans, Mr_full)
        branch = "transition"
    else:
        # Elastic (Eq. 5.9)
        Mrx = PHI * Mcr
        branch = "elastic"

    return {
        "M_ref_kNm":     M_ref,
        "M_ref_label":   m_ref_label,
        "Mr_full_kNm":   Mr_full,         # phi * M_ref (laterally restrained limit)
        "Mcr_kNm":       Mcr if math.isfinite(Mcr) else None,
        "branch":        branch,
        "Mrx_kNm":       Mrx,
    }


def moment_resistance_y(sec: Section, mat: Material,
                        section_class: int) -> dict:
    """
    Weak-axis moment resistance Mry. No LTB for weak-axis bending.

    Class 1, 2:  Mry = phi * Sy * fy
    Class 3:     Mry = phi * Zey * fy
    """
    if section_class in (1, 2):
        Mry = PHI * Mp_y(sec, mat.fy)
        rule = "phi * Sy * fy"
    elif section_class == 3:
        Mry = PHI * My_y(sec, mat.fy)
        rule = "phi * Zey * fy"
    else:
        raise ValueError("Class 4 sections not supported in this app.")
    return {"Mry_kNm": Mry, "rule": rule}


# ---------------------------------------------------------------------------
# Amplification factors U_1 (Cl. 13.8.4)
# ---------------------------------------------------------------------------

def euler_buckling_load(sec_I: float, KL: float) -> float:
    """
    Ce = pi^2 * E * I / (KL)^2     [kN]
    Used for U1 amplification (Cl. 13.8.4 / Eq. 6.7-form).
    """
    if KL <= 0:
        return float("inf")
    return math.pi**2 * E * sec_I / KL**2 / 1000.0


def U1_factor(omega1: float, Cu: float, Ce: float) -> float:
    """
    U1 = omega1 / (1 - Cu/Ce)        [Cl. 13.8.4 / Eq. 6.20]
    Returns the raw computed value. Clamping (>= 1.0) is applied per check
    in the interaction layer.
    """
    if not math.isfinite(Ce) or Ce <= Cu:
        # Pathological (Cu >= Ce -> the column has already buckled).
        # Return a large number so the check fails dramatically.
        return float("inf")
    return omega1 / (1.0 - Cu / Ce)


# ---------------------------------------------------------------------------
# Beta factor (Eq. 6.15)
# ---------------------------------------------------------------------------

def beta_factor(lambda_y: float) -> float:
    """beta = 0.6 + 0.4 * lambda_y, capped at 0.85."""
    return min(0.6 + 0.4 * lambda_y, 0.85)


# ---------------------------------------------------------------------------
# Interaction checks (Cl. 13.8.2 a/b/c + Eq. 6.26 biaxial)
# ---------------------------------------------------------------------------

def interaction_value(Cu: float, Cr: float,
                      U1x: float, Mux: float, Mrx: float,
                      U1y: float, Muy: float, Mry: float,
                      beta: float) -> dict:
    """
    Generic Eq. 6.14 interaction value with breakdown.
        u = Cu/Cr  +  0.85 * U1x * Mux / Mrx  +  beta * U1y * Muy / Mry
    """
    axial = Cu / Cr if Cr > 0 else float("inf")
    Mx_term = 0.85 * U1x * Mux / Mrx if Mrx > 0 else 0.0
    My_term = beta  * U1y * Muy / Mry if Mry > 0 else 0.0
    util = axial + Mx_term + My_term
    return {
        "axial_term": axial,
        "Mx_term":    Mx_term,
        "My_term":    My_term,
        "util":       util,
        "ok":         util <= 1.0,
        "U1x_used":   U1x,
        "U1y_used":   U1y,
        "beta_used":  beta,
        "Cr_used_kN": Cr,
        "Mrx_used_kNm": Mrx,
        "Mry_used_kNm": Mry,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_full_check(sec: Section, mat: Material, forces: Forces,
                   lengths: Lengths, mshape: MomentShape,
                   frame_type: FrameType) -> dict:
    """
    Run all four interaction checks for a Class 1/2/3 doubly-symmetric I/H section.
    Returns a single dict ready to be JSON-serialised into viko_db.
    """
    # ---- 1. Section classification --------------------------------------------
    cls = classify_section(sec, mat, forces.Cu)
    sec_class = cls["section_class"]
    if sec_class == 4:
        return {
            "ok": False,
            "blocked": True,
            "reason": "Section classifies as Class 4 (slender). "
                      "Class 4 sections are out of scope for this app — "
                      "select a stockier section.",
            "classification": cls,
        }

    # ---- 2. Compressive resistance --------------------------------------------
    comp = compressive_resistance(sec, mat, lengths)

    # For uniaxial strong-axis bending only, the textbook uses Cr = Crx in the
    # overall member check. For biaxial / weak-axis only, use the governing
    # (smallest) Cr considering all buckling modes.
    biaxial   = (forces.Mux > 0) and (forces.Muy > 0)
    weak_only = (forces.Mux == 0) and (forces.Muy > 0)

    if biaxial or weak_only:
        Cr_overall = comp["Cr_governing_kN"]
        Cr_overall_basis = "min of all buckling modes (biaxial / weak-axis bending)"
    else:
        # Strong-axis only (or pure compression -> doesn't matter)
        Cr_overall = comp["Cr_x_kN"] if comp["Cr_x_kN"] is not None \
                     else comp["Cr_governing_kN"]
        Cr_overall_basis = "Crx (uniaxial strong-axis bending)"

    # For LTB check, Cr is based on weak-axis flexural OR torsional, whichever
    # governs. Effectively this is min(Cr_y, Cr_z).
    ltb_candidates = [c for c in (comp["Cr_y_kN"], comp["Cr_z_kN"]) if c is not None]
    if ltb_candidates:
        Cr_LTB = min(ltb_candidates)
    else:
        Cr_LTB = comp["Cr_governing_kN"]
    Cr_LTB_basis = "min(Cr_y, Cr_z) — weak-axis flexural or torsional"

    # ---- 3. Moment shape factors ----------------------------------------------
    om1x = omega_1(mshape.omega1x_method, mshape.omega1x_kappa)
    om1y = omega_1(mshape.omega1y_method, mshape.omega1y_kappa)
    om2  = omega_2(mshape.omega2_method,  mshape.omega2_kappa)

    # ---- 4. Moment resistances ------------------------------------------------
    mres_x = moment_resistance_x(sec, mat, sec_class, lengths.KL_LTB, om2)
    mres_y = moment_resistance_y(sec, mat, sec_class)

    # Mrx,full = phi * M_ref  (laterally-restrained: used in checks (a) and (b))
    # Mrx,LTB  = LTB-reduced  (used in check (c))
    Mrx_full = mres_x["Mr_full_kNm"]
    Mrx_LTB  = mres_x["Mrx_kNm"]
    Mry      = mres_y["Mry_kNm"]

    # ---- 5. Amplification factors U1 ------------------------------------------
    Cex = euler_buckling_load(sec.Ix, lengths.KLx)
    Cey = euler_buckling_load(sec.Iy, lengths.KLy)

    if frame_type == "unbraced":
        # Unbraced frames: no P-delta amplification at member level; user pre-amplifies
        U1x_raw = 1.0
        U1y_raw = 1.0
    else:
        U1x_raw = U1_factor(om1x, forces.Cu, Cex)
        U1y_raw = U1_factor(om1y, forces.Cu, Cey)

    # Per-check clamping rules (validated against E6.1):
    #   (a) cross-sectional: U1 floor of 1.0
    #   (b) overall member:  no floor (use raw value)
    #   (c) LTB:             U1 floor of 1.0
    U1x_a = max(U1x_raw, 1.0)
    U1y_a = max(U1y_raw, 1.0)

    U1x_b = U1x_raw
    U1y_b = U1y_raw

    U1x_c = max(U1x_raw, 1.0)
    U1y_c = max(U1y_raw, 1.0)

    # ---- 6. Beta factors ------------------------------------------------------
    # Cross-sectional:  beta = 0.6 (fixed)
    # Overall + LTB:    beta = 0.6 + 0.4 * lambda_y, capped at 0.85
    beta_a = 0.6
    beta_bc = beta_factor(comp["lambda_y"])

    # ---- 7. The four checks ---------------------------------------------------
    # (a) Cross-sectional: Cr at lambda=0 ; Mrx full ; Mry full ; beta=0.6 ; U1>=1
    check_a = interaction_value(
        Cu=forces.Cu, Cr=comp["Cr_lambda0_kN"],
        U1x=U1x_a, Mux=forces.Mux, Mrx=Mrx_full,
        U1y=U1y_a, Muy=forces.Muy, Mry=Mry,
        beta=beta_a,
    )

    # (b) Overall member: Cr per uniaxial/biaxial rule ; Mrx full ; beta from lambda_y ; U1 raw
    check_b = interaction_value(
        Cu=forces.Cu, Cr=Cr_overall,
        U1x=U1x_b, Mux=forces.Mux, Mrx=Mrx_full,
        U1y=U1y_b, Muy=forces.Muy, Mry=Mry,
        beta=beta_bc,
    )

    # (c) LTB: Cr from weak-axis/torsional ; Mrx LTB-reduced ; beta from lambda_y ; U1>=1
    check_c = interaction_value(
        Cu=forces.Cu, Cr=Cr_LTB,
        U1x=U1x_c, Mux=forces.Mux, Mrx=Mrx_LTB,
        U1y=U1y_c, Muy=forces.Muy, Mry=Mry,
        beta=beta_bc,
    )

    # (d) Biaxial moments interaction (Eq. 6.26) — Class 1/2 I-shapes only
    if sec_class in (1, 2) and forces.Mux > 0 and forces.Muy > 0:
        biax_util = forces.Mux / Mrx_LTB + forces.Muy / Mry
        check_d = {
            "applicable": True,
            "util": biax_util,
            "ok":   biax_util <= 1.0,
            "rule": "Mux/Mrx + Muy/Mry <= 1.0   [Eq. 6.26]",
            "Mrx_used_kNm": Mrx_LTB,
            "Mry_used_kNm": Mry,
        }
    else:
        check_d = {
            "applicable": False,
            "util": 0.0,
            "ok":   True,
            "rule": "Eq. 6.26 only applies to Class 1/2 I-sections under biaxial bending",
        }

    # ---- 8. Governing --------------------------------------------------------
    util_map = {
        "cross_sectional":   check_a["util"],
        "overall_member":    check_b["util"],
        "lateral_torsional": check_c["util"],
        "biaxial_moments":   check_d["util"] if check_d["applicable"] else 0.0,
    }
    governing_check = max(util_map, key=util_map.get)
    governing_util  = util_map[governing_check]
    overall_ok = all([check_a["ok"], check_b["ok"], check_c["ok"], check_d["ok"]])

    # ---- 9. Build full results payload ---------------------------------------
    return {
        "ok":      overall_ok,
        "blocked": False,
        "classification":  cls,
        "compressive_resistance": {
            **comp,
            "Cr_overall_kN":  Cr_overall,
            "Cr_overall_basis": Cr_overall_basis,
            "Cr_LTB_kN":      Cr_LTB,
            "Cr_LTB_basis":   Cr_LTB_basis,
        },
        "moment_resistance": {
            "x_axis":  mres_x,
            "y_axis":  mres_y,
            "Mrx_full_kNm": Mrx_full,
            "Mrx_LTB_kNm":  Mrx_LTB,
            "Mry_kNm":      Mry,
            "omega2_used":  om2,
        },
        "amplification": {
            "Cex_kN":       Cex,
            "Cey_kN":       Cey,
            "omega1x_used": om1x,
            "omega1y_used": om1y,
            "U1x_raw":      U1x_raw,
            "U1y_raw":      U1y_raw,
            "U1x_a (cross-sec)": U1x_a,
            "U1y_a (cross-sec)": U1y_a,
            "U1x_b (overall)":   U1x_b,
            "U1y_b (overall)":   U1y_b,
            "U1x_c (LTB)":       U1x_c,
            "U1y_c (LTB)":       U1y_c,
            "beta_a (cross-sec)": beta_a,
            "beta_bc (overall+LTB)": beta_bc,
        },
        "checks": {
            "cross_sectional":   check_a,
            "overall_member":    check_b,
            "lateral_torsional": check_c,
            "biaxial_moments":   check_d,
        },
        "governing": {
            "check":         governing_check,
            "utilisation":   governing_util,
        },
    }