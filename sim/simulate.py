"""
simulate.py - f_weld as a forward Structural Causal Model (Pearl), per the verified causal spec.

Per weld j the endogenous chain is:
  setpoints(SCH->I,t ; F_set) -> wear A_tip(n) -> R_dyn(F,T,A_tip) -> Q -> nugget(d_n,T_pk) -> class
Exogenous U_j (current/force/resistance/alignment noise) are independent per weld; ONE shared
wear-noise process per 168-weld pass is the cross-weld confounder. do()-interventions are graph
surgery on setpoints/wear; counterfactuals replay the captured U (abduction-action-prediction).

Outputs out/sim_results.json and prints a summary. Pure stdlib + math (no deps).
"""
import json, math, os, random

HERE = os.path.dirname(__file__)
OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
import fweld as fw  # noqa: E402  (same dir)


def load_config():
    return json.load(open(os.path.join(HERE, "config.json")))


def params(cfg, rng=None, spread=0.08):
    """
    Nominal params if rng is None. Otherwise an EPISTEMIC draw = nominal*(1 +/- spread), clipped to
    [low,high]. This represents calibration/schedule uncertainty AROUND the tuned operating point
    (the setpoints are do-controlled knobs, not uniform-random over the full order-of-magnitude
    envelope). The full [low,high] envelope is reserved for the do()-sweeps. Merges material.
    """
    p = {}
    for k, spec in cfg["params"].items():
        if rng is None:
            p[k] = spec["nominal"]
        else:
            v = spec["nominal"] * (1.0 + rng.uniform(-spread, spread))
            p[k] = min(spec["high"], max(spec["low"], v))
    mat = dict(cfg["material_governing_member"])
    p["T0_C"] = mat["T0_C"]              # physics fns need ambient ref
    return p, mat


# --------------------------------------------------------------------- single weld (one SCM eval)
def weld(p, mat, setpoints, n_eff, U):
    """One structural evaluation. U = captured exogenous noise dict (replayable for counterfactuals)."""
    I_pk = setpoints["I_pk"] * (1.0 + U["u_I"])
    F_meas = setpoints["F_set"] * (1.0 + U["u_F"])
    n_eff_w = n_eff * U["wear_rate"]                      # shared per-pass wear confounder
    A_tip = fw.A_tip_of(n_eff_w, p)

    T_K = (mat["T0_C"] + fw.K) + 250.0                    # coarse mid-pulse interface temp
    R_dyn = fw.contact_resistance(F_meas, T_K, A_tip, p) * (1.0 + U["u_R"])
    Q = fw.joule_heat(I_pk, R_dyn, setpoints["t_w"], p["t_rise_frac"], p["t_fall_frac"])
    nug = fw.nugget(Q, A_tip, p, mat)
    fwd = fw.force_window(I_pk, F_meas, p)
    out = fw.classify(nug, fwd, F_meas, U["r_off"], U["clamp_ok"], p)
    return {"n_eff": n_eff, "I_pk": round(I_pk, 1), "F_meas": round(F_meas, 1),
            "A_tip_um2": round(A_tip * 1e12, 1), "R_uohm": round(R_dyn * 1e6, 2),
            "Q_J": round(Q, 3), "d_n_mm": round(nug["d_n"] * 1e3, 3),
            "T_pk_C": round(nug["T_pk_C"], 0), "melt_margin": round(nug["melt_margin"], 3),
            "F_pull_N": round(out["F_pull"], 1), "lev_force": out["lev_force"],
            "expulsion": out["expulsion"], "class": out["class"]}


def draw_U(rng, p):
    dx = rng.gauss(0, p["sigma_align"]); dy = rng.gauss(0, p["sigma_align"])
    return {"u_I": rng.gauss(0, p["sigma_I"]), "u_F": rng.gauss(0, p["sigma_F"]),
            "u_R": rng.gauss(0, p["sigma_R"]), "r_off": math.hypot(dx, dy),
            "clamp_ok": rng.random() > 0.002, "wear_rate": 1.0}  # wear_rate set per pass below


# --------------------------------------------------------------------- one module = 336 welds
def module(p, mat, setpoints, rng, dress=168, n_welds=336, capture=False):
    recs, Us = [], []
    wear_rate = 1.0
    for w in range(n_welds):
        if w % dress == 0:                               # dress event: fresh tip + new shared wear noise
            wear_rate = max(0.4, rng.gauss(1.0, 0.10))   # U_wear0/step shared within the pass
        n_eff = w % dress
        U = draw_U(rng, p); U["wear_rate"] = wear_rate
        recs.append(weld(p, mat, setpoints, n_eff, U))
        if capture:
            Us.append(U)
    counts = {"GOOD": 0, "CAUTION": 0, "NOT-GOOD": 0, "NOT-GOOD-FORCE-UP": 0}
    for r in recs:
        counts[r["class"]] += 1
    bad = counts["NOT-GOOD"] + counts["NOT-GOOD-FORCE-UP"]
    summary = {"counts": counts, "bad": bad, "good_rate": round(counts["GOOD"] / n_welds, 4),
               "bad_rate": round(bad / n_welds, 4), "module_accept": bad == 0}
    return recs, summary, Us


# --------------------------------------------------------------------- Monte-Carlo over priors
def monte_carlo(cfg, n_modules=300, seed=7):
    rng = random.Random(seed)
    good_rates, bad_rates, accepts = [], [], []
    pos_bad = [0] * 168; pos_n = [0] * 168               # within-pass position -> bad rate (wear signature)
    for _ in range(n_modules):
        p, mat = params(cfg, rng)
        sp = {"I_pk": p["I_pk"], "t_w": p["t_w"], "F_set": p["F_set"]}
        recs, summ, _ = module(p, mat, sp, rng)
        good_rates.append(summ["good_rate"]); bad_rates.append(summ["bad_rate"])
        accepts.append(1 if summ["module_accept"] else 0)
        for r in recs:
            pos_bad[r["n_eff"]] += (r["class"].startswith("NOT-GOOD"))
            pos_n[r["n_eff"]] += 1
    def mean(x): return sum(x) / len(x)
    # bin the within-pass position effect into 6 segments
    seg = []
    for s in range(6):
        a, b = s * 28, (s + 1) * 28
        nb = sum(pos_bad[a:b]); nn = sum(pos_n[a:b])
        seg.append({"welds_since_dress": f"{a}-{b-1}", "bad_rate": round(nb / max(nn, 1), 4)})
    return {"n_modules": n_modules, "mean_good_rate": round(mean(good_rates), 4),
            "mean_bad_rate": round(mean(bad_rates), 4), "module_accept_rate": round(mean(accepts), 4),
            "bad_rate_min": round(min(bad_rates), 4), "bad_rate_max": round(max(bad_rates), 4),
            "wear_signature_bad_rate_by_pass_position": seg}


# --------------------------------------------------------------------- do()-interventions: tuning curves
def sweep(cfg, key, lo, hi, n=11, n_modules=120, seed=11):
    """do(setpoint=v): bad-rate vs a swept setpoint, averaged over prior draws."""
    rng = random.Random(seed); curve = []
    for i in range(n):
        v = lo + (hi - lo) * i / (n - 1); brs = []
        for _ in range(n_modules):
            p, mat = params(cfg, rng)
            sp = {"I_pk": p["I_pk"], "t_w": p["t_w"], "F_set": p["F_set"]}
            sp[key] = v                                  # graph surgery: clamp the setpoint
            _, summ, _ = module(p, mat, sp, rng)
            brs.append(summ["bad_rate"])
        curve.append({key: round(v, 1), "bad_rate": round(sum(brs) / len(brs), 4)})
    return curve


def dress_interval_study(cfg, intervals=(28, 42, 56, 84, 168), n_modules=160, seed=23):
    """do(dress-every-N): the actionable lever - how much does more frequent electrode dressing help?"""
    rng = random.Random(seed); res = []
    for d in intervals:
        brs = []
        for _ in range(n_modules):
            p, mat = params(cfg, rng)
            sp = {"I_pk": p["I_pk"], "t_w": p["t_w"], "F_set": p["F_set"]}
            _, summ, _ = module(p, mat, sp, rng, dress=d)
            brs.append(summ["bad_rate"])
        res.append({"dress_interval": d, "bad_rate": round(sum(brs) / len(brs), 4)})
    return res


# --------------------------------------------------------------------- per-weld counterfactual
def counterfactual_example(cfg, seed=99):
    """
    Per-weld causal attribution by abduction-action-prediction (Pearl): take a factual NOT-GOOD weld,
    KEEP its exogenous draw U (abduction), then test candidate do()-interventions (action) and re-run
    with the SAME U (prediction). The intervention(s) that recover GOOD name the cause.
    """
    rng = random.Random(seed)
    p, mat = params(cfg)
    sp = {"I_pk": p["I_pk"], "t_w": p["t_w"], "F_set": p["F_set"]}
    recs, _, Us = module(p, mat, sp, rng, capture=True)
    for j, r in enumerate(recs):
        if r["class"].startswith("NOT-GOOD") and r["n_eff"] > 20:   # a wear-developed late-pass defect
            U = Us[j]                                                # ABDUCTION
            tests = [
                ("do(force x1.5)",      {**sp, "F_set": sp["F_set"] * 1.5}, r["n_eff"]),
                ("do(current x1.3)",    {**sp, "I_pk": sp["I_pk"] * 1.3},   r["n_eff"]),
                ("do(current x1.6)",    {**sp, "I_pk": sp["I_pk"] * 1.6},   r["n_eff"]),
                ("do(electrode_fresh)", sp,                                 0),
            ]
            out = []
            for name, sp2, ne in tests:                              # ACTION + PREDICTION (same U)
                cf = weld(p, mat, sp2, ne, U)
                out.append({"intervention": name, "cf_class": cf["class"], "cf_d_n_mm": cf["d_n_mm"]})
            recov = [t["intervention"] for t in out if t["cf_class"] == "GOOD"]
            return {"weld_index": j, "n_eff_welds_since_dress": r["n_eff"],
                    "factual_class": r["class"], "factual_d_n_mm": r["d_n_mm"],
                    "interventions_tested": out, "recovers_GOOD": recov,
                    "causal_reading": ("wear-developed defect: recovered by " + ", ".join(recov)
                                       if recov else "no single tested lever recovers it")}
    return {"note": "no late-pass NOT-GOOD weld in the nominal sample"}


# --------------------------------------------------------------------- run all + log
def main():
    cfg = load_config()
    rng = random.Random(1)
    p, mat = params(cfg)
    sp = {"I_pk": p["I_pk"], "t_w": p["t_w"], "F_set": p["F_set"]}
    nominal_recs, nominal_summary, _ = module(p, mat, sp, rng)

    results = {
        "config_meta": cfg["meta"],
        "nominal_setpoints": {"I_pk_A": sp["I_pk"], "t_w_s": sp["t_w"], "F_set_N": sp["F_set"]},
        "nominal_module_summary": nominal_summary,
        "nominal_first10_welds": nominal_recs[:10],
        "nominal_welds_160to170 (approaching dress)": nominal_recs[160:170],
        "monte_carlo": monte_carlo(cfg),
        "schedule_sweep_current_I_pk": sweep(cfg, "I_pk", 1800, 4500, n=10),
        "force_sweep_F_set": sweep(cfg, "F_set", 120, 900, n=10),
        "dress_interval_study": dress_interval_study(cfg),
        "counterfactual_example": counterfactual_example(cfg),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sim_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)

    # console summary
    mc = results["monte_carlo"]
    print("=== the spot welder f_weld simulator ===")
    print(f"nominal module: good_rate={nominal_summary['good_rate']} bad_rate={nominal_summary['bad_rate']} "
          f"counts={nominal_summary['counts']}")
    print(f"MC ({mc['n_modules']} modules): mean_good={mc['mean_good_rate']} mean_bad={mc['mean_bad_rate']} "
          f"module_accept_rate={mc['module_accept_rate']}")
    print("wear signature (bad-rate by welds-since-dress):")
    for s in mc["wear_signature_bad_rate_by_pass_position"]:
        print(f"   {s['welds_since_dress']:>8} welds: bad_rate={s['bad_rate']}")
    print("dress-interval lever:")
    for d in results["dress_interval_study"]:
        print(f"   dress every {d['dress_interval']:>3}: bad_rate={d['bad_rate']}")
    print("counterfactual:", results["counterfactual_example"])
    print(f"-> wrote {os.path.join(OUT, 'sim_results.json')}")


if __name__ == "__main__":
    main()
