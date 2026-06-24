"""
scm_reasoner.py - SCM-backed replacement for nesy_diag_smach's KnowledgeGraphQueryTool.

Exposes the exact qt.query_* surface the reasoning states call, but answers from our f_weld SCM
(mechanism chain + simulator) instead of an affected_by knowledge graph. Drop-in for a forked
nesy_diag_smach; here it also powers the standalone phase-1 diagnosis loop.

Reasoning swap:
  query_suspect_components_by_error_code      -> actionable causal do-handles of the mistake
  query_priority_id_by_error_code_and_sus_comp-> counterfactual rank (how often do(c) flips NG->GOOD)
  query_affected_by_relations_by_suspect_comp -> mechanism parents (the cause chain), not KG edges
"""
import json, os, sys
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "sim")))
import fweld as fw  # the verified physics

# Mechanism cause-graph derived from the f_weld SCM (child -> its direct causes), used for fault-path traversal.
AFFECTED_BY = {
    "WELD_NG":               ["NUGGET_TOO_SMALL", "OVERHEAT_EXPULSION", "FORCE_OUT_OF_BAND"],
    "NUGGET_TOO_SMALL":      ["LOW_HEAT"],
    "LOW_HEAT":              ["CURRENT_DECONCENTRATION", "WELD_CURRENT", "WELD_TIME"],
    "CURRENT_DECONCENTRATION": ["ELECTRODE_WEAR"],
    "OVERHEAT_EXPULSION":    ["WELD_CURRENT", "WELD_TIME"],
    "FORCE_OUT_OF_BAND":     ["ELECTRODE_FORCE"],
    # root do-handles (no further causes)
    "ELECTRODE_WEAR": [], "WELD_CURRENT": [], "WELD_TIME": [], "ELECTRODE_FORCE": [],
}
ROOT_HANDLES = ["ELECTRODE_WEAR", "WELD_CURRENT", "ELECTRODE_FORCE", "WELD_TIME"]
HUMAN_LABEL = {
    "ELECTRODE_WEAR": "electrode wear (dress the tip)", "WELD_CURRENT": "weld current setpoint",
    "ELECTRODE_FORCE": "electrode force setpoint", "WELD_TIME": "weld time setpoint",
    "NUGGET_TOO_SMALL": "weld nugget below minimum", "OVERHEAT_EXPULSION": "expulsion / burn-through",
    "FORCE_OUT_OF_BAND": "force outside band", "LOW_HEAT": "insufficient Joule heat",
    "CURRENT_DECONCENTRATION": "current spread by worn tip", "WELD_NG": "weld failed quality",
}


class SCMReasoner:
    def __init__(self, config_path=None):
        cfg = json.load(open(config_path or os.path.join(HERE, "..", "sim", "config.json")))
        self.p = {k: v["nominal"] for k, v in cfg["params"].items()}
        self.mat = dict(cfg["material_governing_member"]); self.p["T0_C"] = self.mat["T0_C"]
        self.scenario = None
        self.i_lo, self.i_hi = self._good_window("I")        # GOOD current window at a fresh tip
        self.f_lo, self.f_hi = self._good_window("F")

    # ---- forward pass capturing all mechanism internals (noiseless = deterministic diagnosis) ----
    def forward(self, I_kA, F, t_ms, ne):
        A_tip = fw.A_tip_of(ne, self.p)
        T = self.mat["T0_C"] + fw.K + 250.0
        R = fw.contact_resistance(F, T, A_tip, self.p)
        Q = fw.joule_heat(I_kA * 1e3, R, t_ms / 1e3, self.p["t_rise_frac"], self.p["t_fall_frac"])
        nug = fw.nugget(Q, A_tip, self.p, self.mat)
        fwd = fw.force_window(I_kA * 1e3, F, self.p)
        out = fw.classify(nug, fwd, F, 0.0, True, self.p)
        return {"A_tip": A_tip, "R": R, "Q": Q, **nug, **fwd, **out}

    def weld_class(self, I_kA, F, t_ms, ne):
        return self.forward(I_kA, F, t_ms, ne)["class"]

    def _good_window(self, knob):
        base = dict(I=3.0, F=300.0, t=5.0)
        good = []
        rng = [1.6 + .1 * k for k in range(33)] if knob == "I" else [120 + 20 * k for k in range(40)]
        for v in rng:
            s = dict(base); s[knob] = v
            if self.weld_class(s["I"], s["F"], s["t"], 0) == "GOOD":
                good.append(v)
        return (min(good), max(good)) if good else (None, None)

    # ---- per-node anomaly verdicts for the current scenario ----
    def node_anomalies(self):
        I, F, t, ne = self.scenario
        v = self.forward(I, F, t, ne)
        worn = fw.A_tip_of(ne, self.p) > 1.10 * self.p["A_tip0"]
        return {
            "WELD_NG": v["class"].startswith("NOT-GOOD"),
            "NUGGET_TOO_SMALL": v["d_n"] < self.p["d_n_min"],
            "OVERHEAT_EXPULSION": bool(v["expulsion"]),
            "FORCE_OUT_OF_BAND": (not v["force_ok"]) or abs(v["delta_F"]) > self.p["tol_F"] or F < self.p["F_min_abs"],
            "LOW_HEAT": v["E_n"] < v["E_melt"],
            "CURRENT_DECONCENTRATION": worn,
            "ELECTRODE_WEAR": worn,
            "WELD_CURRENT": not (self.i_lo <= I <= self.i_hi),
            "WELD_TIME": not (3.0 <= t <= 9.0),
            "ELECTRODE_FORCE": not (self.f_lo <= F <= self.f_hi),
        }

    # ===================== nesy_diag_smach qt.query_* SURFACE =====================
    def set_scenario(self, I_kA, F, t_ms, ne):
        self.scenario = (I_kA, F, t_ms, ne)

    def query_suspect_components_by_error_code(self, error_code):
        return list(ROOT_HANDLES)

    def query_affected_by_relations_by_suspect_component(self, comp, *_):
        return list(AFFECTED_BY.get(comp, []))

    def query_priority_id_by_error_code_and_sus_comp(self, error_code, comp, *_):
        # priority: out-of-range (anomalous) handles first (root-cause likelihood), then by counterfactual flip
        anom = self.node_anomalies()
        rank = sorted(ROOT_HANDLES, key=lambda c: (not anom.get(c, False), -self.counterfactual_flip_rate(c)))
        return [str(rank.index(comp))] if comp in rank else ["99"]

    def query_diag_association_instance_by_error_code_and_sus_comp(self, error_code, comp, *_):
        return ["assoc#" + HUMAN_LABEL.get(comp, comp)]

    # ===================== counterfactual machinery (abduction-action-prediction) =====================
    # Each handle maps to its actual FIX action (do(.)), held against the same scenario, noiseless.
    def _fix_action(self, comp):
        I, F, t, ne = self.scenario
        return {
            "ELECTRODE_WEAR":  (I, F, t, 0),          # do(dress) -> fresh tip
            "WELD_CURRENT":    (I * 1.3, F, t, ne),   # do(current +30%) -> compensate
            "WELD_TIME":       (I, F, t * 1.4, ne),   # do(weld-time +40%)
            "ELECTRODE_FORCE": (I, F * 1.5, t, ne),   # do(force +50%)
        }.get(comp)

    def counterfactual_flip_rate(self, comp, trials=1):
        """Does the fix-action for comp recover GOOD, holding the scenario? (deterministic)"""
        act = self._fix_action(comp)
        return 1.0 if act and self.weld_class(*act) == "GOOD" else 0.0

    INTERVENTION = {
        "ELECTRODE_WEAR": "dress the electrode", "WELD_CURRENT": "increase weld current (+30%)",
        "WELD_TIME": "increase weld time (+40%)", "ELECTRODE_FORCE": "increase electrode force (+50%)",
    }

    def recommended_interventions(self):
        """do()-interventions that recover GOOD for this scenario; and those that do not."""
        recover = [self.INTERVENTION[c] for c in ROOT_HANDLES if self.counterfactual_flip_rate(c) >= 1.0]
        no_help = [self.INTERVENTION[c] for c in ROOT_HANDLES if self.counterfactual_flip_rate(c) < 1.0]
        return recover, no_help
