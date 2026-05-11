"""
test_e6_1.py — Validation against textbook worked Example E6.1.

305x305x118 H-section, S355JR, fy=350 MPa, L=3200 mm, braced frame.
Cu=2200 kN, Mux,top=180 kNm (positive), Mux,bot=240 kNm (negative)
=> kappa = +180/240 = +0.75 (double curvature, kappa positive).

Textbook expected utilisations:
    Cross-sectional:   0.80
    Overall member:    0.63
    Lateral-torsional: 0.87
    Biaxial:           N/A (uniaxial bending only)
"""

from calculations import (
    Section, Material, Forces, Lengths, MomentShape,
    run_full_check,
)


def almost(a: float, b: float, tol: float = 0.02) -> bool:
    """Within +/- tol absolute (utilisations are 0..1+, so 2% absolute is fine)."""
    return abs(a - b) <= tol


# ---- Section 305x305x118 H-section, properties from textbook Fig. E6.1 ----
sec = Section(
    designation="305x305x118",
    section_type="H-Section",
    A   = 15.0e3,         # 15 x 10^3 mm^2
    h   = 314.5,
    b   = 306.8,
    tw  = 11.9,
    tf  = 18.7,
    hw  = 247.0,
    Ix  = 276e6,
    Iy  = 90.1e6,
    Sx  = 1950e3,         # 1950 x 10^3 mm^3 (plastic, x)
    Sy  = 0.0,            # not used in this example (no Muy)
    Zex = 0.0,            # not needed for Class 2
    Zey = 0.0,
    rx  = 136.0,
    ry  = 77.6,
    J   = 1620e3,         # 1620 x 10^3 mm^4
    Cw  = 1970e9,         # 1970 x 10^9 mm^6
)

mat = Material(fy=350.0, n_param=1.34)   # S355 with tf>16 -> fy=350

forces = Forces(Cu=2200.0, Mux=240.0, Muy=0.0)

lengths = Lengths(
    KLx    = 1.0 * 3200.0,
    KLy    = 1.0 * 3200.0,
    KLz    = 1.0 * 3200.0,
    KL_LTB = 3200.0,
)

mshape = MomentShape(
    omega1x_method = "user_kappa",
    omega1x_kappa  = +0.75,
    omega1y_method = "1.0",
    omega1y_kappa  = 0.0,
    omega2_method  = "user_kappa",
    omega2_kappa   = +0.75,
)

# ---- Run ----
result = run_full_check(sec, mat, forces, lengths, mshape, frame_type="braced")

# ---- Print summary ----
print("=" * 70)
print("VALIDATION: Worked Example E6.1")
print("=" * 70)

c = result["classification"]
print(f"\nFlange class: {c['flange_class']}  "
      f"(b1/tf = {c['flange_info']['ratio']:.2f}, "
      f"limit_c2 = {c['flange_info']['limit_c2']:.2f})")
print(f"Web class:    {c['web_class']}  "
      f"(hw/tw = {c['web_info']['ratio']:.2f}, "
      f"limit_c1 = {c['web_info']['limit_c1']:.2f})")
print(f"Section class: {c['section_class']}")
print(f"  Expected:    Class 2 (flange Class 2, web Class 1)")

cr = result["compressive_resistance"]
print(f"\nCr (lambda=0)         = {cr['Cr_lambda0_kN']:.0f} kN  (expected 4725)")
print(f"Cr_x (overall member) = {cr['Cr_x_kN']:.0f} kN  (expected 4574)")
print(f"Cr_LTB (= min Cry,Crz)= {cr['Cr_LTB_kN']:.0f} kN  (expected 4123)")
print(f"  fey = {cr['fe_y_MPa']:.0f} MPa (expected 1162)")
print(f"  fez = {cr['fe_z_MPa']:.0f} MPa (expected 1372)")

mr = result["moment_resistance"]
print(f"\nMrx_full = {mr['Mrx_full_kNm']:.1f} kNm  (expected 614.3)")
print(f"Mcr      = {mr['x_axis']['Mcr_kNm']:.0f} kNm  (expected 7400)")
print(f"omega2   = {mr['omega2_used']:.3f}        (expected 2.5, capped from 2.71)")
print(f"Mrx,LTB  = {mr['Mrx_LTB_kNm']:.0f} kNm  (expected 615) — branch: {mr['x_axis']['branch']}")

amp = result["amplification"]
print(f"\nU1x_raw = {amp['U1x_raw']:.3f}  (expected 0.417)")
print(f"  omega1x = {amp['omega1x_used']:.2f} (expected 0.40, floor)")
print(f"  Cex = {amp['Cex_kN']:.0f} kN (expected 53203)")

ck = result["checks"]
print("\n" + "-" * 70)
print(f"CHECK (a) Cross-sectional:   util = {ck['cross_sectional']['util']:.3f}  "
      f"(expected 0.80) — {'PASS' if almost(ck['cross_sectional']['util'], 0.80) else 'FAIL'}")
print(f"  axial term = {ck['cross_sectional']['axial_term']:.3f}  (expected 0.465)")
print(f"  Mx term    = {ck['cross_sectional']['Mx_term']:.3f}    (expected 0.332)")

print(f"\nCHECK (b) Overall member:    util = {ck['overall_member']['util']:.3f}  "
      f"(expected 0.63) — {'PASS' if almost(ck['overall_member']['util'], 0.63) else 'FAIL'}")
print(f"  axial term = {ck['overall_member']['axial_term']:.3f}  (expected 0.487)")
print(f"  Mx term    = {ck['overall_member']['Mx_term']:.3f}    (expected 0.138)")
print(f"  U1x used   = {ck['overall_member']['U1x_used']:.3f}    (expected 0.417 — un-clamped)")

print(f"\nCHECK (c) Lateral-torsional: util = {ck['lateral_torsional']['util']:.3f}  "
      f"(expected 0.87) — {'PASS' if almost(ck['lateral_torsional']['util'], 0.87) else 'FAIL'}")
print(f"  axial term = {ck['lateral_torsional']['axial_term']:.3f}  (expected 0.534)")
print(f"  Mx term    = {ck['lateral_torsional']['Mx_term']:.3f}    (expected 0.332)")
print(f"  U1x used   = {ck['lateral_torsional']['U1x_used']:.3f}    (expected 1.000 — clamped)")

print(f"\nCHECK (d) Biaxial:           applicable = {ck['biaxial_moments']['applicable']}  "
      f"(expected False — uniaxial)")

print("-" * 70)
print(f"GOVERNING: {result['governing']['check']} = "
      f"{result['governing']['utilisation']:.3f}")
print(f"OVERALL OK: {result['ok']}")
print("=" * 70)