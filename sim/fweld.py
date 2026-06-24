"""
fweld.py - coarse forward physics of the the spot welder resistance-spot weld (station the weld station).

Implements the adversarially-verified sub-models (out/fweld_physics_verified.json):
  - contact_resistance : Holm constriction + bulk, NaN-safe hardness softening
  - joule_heat         : Q = I_pk^2 * R_dyn * t_eff   (t_eff = integral g(t)^2 dt)
  - nugget             : energy partition -> melt margin -> nugget area/diameter, peak temp
  - force_window       : force-follow head force-follow window, LEV-FORCE bands, expulsion bounds
  - electrode_wear     : A_tip(n) mushrooming, reset at each 168-weld dress
  - classify           : the documented decision ladder -> GOOD / NOT-GOOD / NOT-GOOD-FORCE-UP / CAUTION

COARSE: parameters are physics priors; absolute pass/fail is calibrated to plausible RSW
behaviour, NOT to a real the weld controller schedule export. Every quantity is SI.
"""
import math

K = 273.15  # C -> K offset


# ---------------------------------------------------------------- material / resistivity / hardness
def resistivity(rho0, beta, T_K, T0_K):
    """rho(T) = rho0 (1 + beta (T - T0)). [ohm*m]"""
    return rho0 * (1.0 + beta * (T_K - T0_K))


def H_eff(H0, m, T_K, T_melt_K, T0_K, H_floor):
    """NaN-safe temperature-softened hardness: base clamped >=0 BEFORE the power (verified fix)."""
    base = max(0.0, 1.0 - (T_K - T0_K) / (T_melt_K - T0_K))
    return max(H_floor, H0 * (base ** m))


# ---------------------------------------------------------------- contact / dynamic resistance
def contact_resistance(F, T_K, A_tip, p):
    """
    Holm load-bearing real area A_r = min(F/(xi*H_eff(T)), A_tip)  (cap = apparent tip area).
    a-spot radius a = sqrt(A_r/(n_spots*pi)); R_constr = (rho_Al+rho_tab)/(4 a n_spots)  ~ F^-1/2.
    R_dyn = R_bulk(T) + R_constr.   Returns ohm.
    """
    T0_K = p["T0_C"] + K
    H = H_eff(p["H0"], p["m_hard"], T_K, p["T_melt_K"], T0_K, p["H_floor"])
    A_r = min(F / (p["xi"] * H), A_tip)
    A_r = max(A_r, 1e-12)
    a = math.sqrt(A_r / (p["n_spots"] * math.pi))
    rho_pair = (resistivity(p["rho_Al0"], p["beta_res"], T_K, T0_K)
                + resistivity(p["rho_tab0"], p["beta_res"], T_K, T0_K))
    R_constr = rho_pair / (4.0 * a * p["n_spots"])
    R_bulk = p["R_bulk0"] * (1.0 + p["beta_res"] * (T_K - T0_K))
    return R_bulk + R_constr


# ---------------------------------------------------------------- pulse / Joule heat
def t_eff(t_w, t_rise_frac, t_fall_frac):
    """integral_0^tw g(t)^2 dt for a trapezoid: t_eff = t_h + (t_r+t_f)/3. [s]"""
    t_r = t_rise_frac * t_w
    t_f = t_fall_frac * t_w
    t_h = max(0.0, t_w - t_r - t_f)
    return t_h + (t_r + t_f) / 3.0


def joule_heat(I_pk, R_dyn, t_w, t_rise_frac, t_fall_frac):
    """Q_gen = I_pk^2 * R_dyn * t_eff. [J]"""
    return I_pk * I_pk * R_dyn * t_eff(t_w, t_rise_frac, t_fall_frac)


# ---------------------------------------------------------------- electrode wear
def A_tip_of(n_eff, p):
    """A_tip(n) = A_tip0 (1 + n_eff/N_mush)^(2p). n_eff resets to 0 at each dress."""
    return p["A_tip0"] * (1.0 + n_eff / p["N_mush"]) ** (2.0 * p["p_mush"])


# ---------------------------------------------------------------- nugget energy -> geometry / temp
def nugget(Q, A_tip, p, mat):
    """
    Current-concentration: a mushroomed tip de-concentrates current, so the heat reaching the
    nugget scales by (A_tip0/A_tip)^q_conc (verified J=I/A_tip drop -> heat drop).
    E_n = eta_n * Q * (A_tip0/A_tip)^q_conc.
    E_melt = rho_m * V_cv * (c_p (T_m - T0) + L_f),  V_cv = A_n_max * d_melt  (control volume).
    A_n = A_n_max * clamp((E_n - E_melt)/(E_full - E_melt), 0, 1);  d_n = sqrt(4 A_n / pi).
    Peak temp (superheat above T_m if melted), V_HAZ = V_HAZ_factor * V_cv.
    """
    conc = (p["A_tip0"] / A_tip) ** p["q_conc"]
    E_n = p["eta_n"] * Q * conc

    T0_K = mat["T0_C"] + K
    T_m_K = mat["T_m_C"] + K
    V_cv = p["A_n_max"] * mat["d_melt_m"]
    E_melt = mat["rho_m"] * V_cv * (mat["c_p"] * (T_m_K - T0_K) + mat["L_f"])
    E_full = p["E_full_ratio"] * E_melt

    frac = (E_n - E_melt) / max(E_full - E_melt, 1e-9)
    frac = min(1.0, max(0.0, frac))
    A_n = p["A_n_max"] * frac
    d_n = math.sqrt(4.0 * A_n / math.pi) if A_n > 0 else 0.0

    V_HAZ = mat["V_HAZ_factor"] * V_cv
    cap = mat["rho_m"] * mat["c_p"] * V_HAZ
    if E_n > E_melt:
        T_pk_C = mat["T_m_C"] + (E_n - E_melt) / cap
    else:
        T_pk_C = mat["T0_C"] + E_n / cap
    return {"E_n": E_n, "E_melt": E_melt, "melt_margin": E_n / E_melt,
            "A_n": A_n, "d_n": d_n, "T_pk_C": T_pk_C}


# ---------------------------------------------------------------- force window
def force_window(I_pk, F_meas, p):
    """
    Delivered F tracks setpoint (loop). Expulsion lower bound F_min(I) = I*xi*H0/J_expulsion
    (verified-recalibrated); cold-collapse upper bound F_max = xi*H0*A_nugget_max.
    delta_F = (F_meas - F_set)/F_set -> LEV-FORCE 11/12/13.
    """
    J_expulsion = 6.0e9          # A/m^2, verified-recalibrated
    F_min_I = I_pk * p["xi"] * p["H0"] / J_expulsion
    F_max = p["xi"] * p["H0"] * p["A_n_max"]
    delta_F = (F_meas - p["F_set"]) / p["F_set"]
    if delta_F < -p["tol_F"]:
        lev = 11
    elif delta_F > p["tol_F"]:
        lev = 13
    else:
        lev = 12
    return {"F_min_I": F_min_I, "F_max": F_max, "delta_F": delta_F, "lev_force": lev,
            "force_ok": (F_min_I <= F_meas <= F_max)}


# ---------------------------------------------------------------- quality classifier (decision ladder)
def classify(nug, fw, F_meas, r_off, clamp_ok, p):
    """
    Documented ordered ladder (first match fires):
      R0  not clamped OR F < F_min_abs            -> NOT-GOOD-FORCE-UP
      R1  expulsion                               -> NOT-GOOD
      R2  delta_F > +tol_F (band 13)              -> NOT-GOOD-FORCE-UP
      R3  F_pull>=F_pull_min & aligned & band 12 & no expulsion -> GOOD
      R4  caution-grade pull / alignment / band 11 -> CAUTION
      R5  else                                    -> NOT-GOOD
    Strength proxy F_pull = tau_w * A_n * max(0, 1 - r_off/r_max).
    """
    A_eff = nug["A_n"] * max(0.0, 1.0 - r_off / p["r_max"])
    F_pull = p["tau_w"] * A_eff
    expulsion = (nug["T_pk_C"] >= p["T_exp_C"])

    if (not clamp_ok) or (F_meas < p["F_min_abs"]):
        cls = "NOT-GOOD-FORCE-UP"
    elif expulsion:
        cls = "NOT-GOOD"
    elif fw["delta_F"] > p["tol_F"]:
        cls = "NOT-GOOD-FORCE-UP"
    elif (F_pull >= p["F_pull_min"] and nug["d_n"] >= p["d_n_min"]
          and r_off <= p["r_caution"] and abs(fw["delta_F"]) <= p["tol_F"] and not expulsion):
        cls = "GOOD"
    elif (p["F_pull_caution"] <= F_pull < p["F_pull_min"]
          or p["r_caution"] < r_off <= p["r_max"] or fw["delta_F"] < -p["tol_F"]):
        cls = "CAUTION"
    else:
        cls = "NOT-GOOD"
    return {"class": cls, "F_pull": F_pull, "expulsion": int(expulsion), "lev_force": fw["lev_force"]}
