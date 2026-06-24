"""
diag_loop.py - phase-1 standalone driver that mirrors the nesy_diag_smach state graph
(READ_FAULT_CONTEXT -> SELECT_ERROR_CODE -> SUGGEST_SUSPECTS -> CLASSIFY_COMPONENTS ->
ISOLATE_PROBLEM -> PROVIDE_DIAG_AND_TRACE), but every reasoning call goes to the SCM reasoner
and the sim classifier instead of the affected_by KG. The control flow / HITL / trace are the
adopted "polish"; the reasoning core is our f_weld SCM.

Run:  python3 diag/diag_loop.py
"""
import json, os, sys
HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from scm_reasoner import SCMReasoner, HUMAN_LABEL
from scm_providers import SCMDataAccessor, SCMModelAccessor, SCMDataProvider
from recorder import Recorder

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))


def isolate_fault_paths(reasoner):
    """ISOLATE: from WELD_NG, walk mechanism causes keeping only ANOMALOUS nodes, to the root cause(s).
    (Faithful to nesy's affected_by traversal + longest-path, restricted to anomalies = our SCM verdicts.)"""
    anom = reasoner.node_anomalies()
    paths = []
    def dfs(node, path):
        path = path + [node]
        anomalous_children = [c for c in reasoner.query_affected_by_relations_by_suspect_component(node)
                              if anom.get(c, False)]
        if not anomalous_children:
            paths.append(path)                       # reached an anomalous root cause
            return
        for c in anomalous_children:
            dfs(c, path)
    if anom.get("WELD_NG", False):
        dfs("WELD_NG", [])
    # unique longest paths
    paths = sorted(paths, key=len, reverse=True)
    uniq = []
    for p in paths:
        if not any("-".join(p) in "-".join(u) for u in uniq):
            uniq.append(p)
    return uniq, anom


def run(scenario, error_codes, entity_id, verbose=True):
    reasoner = SCMReasoner()
    reasoner.set_scenario(*scenario)
    da = SCMDataAccessor(reasoner, error_codes, entity_id)
    ma = SCMModelAccessor(reasoner)
    dp = SCMDataProvider()
    rec = Recorder()
    log = []
    def step(name, msg):
        log.append({"state": name, "info": msg});
        if verbose: print(f"[{name}] {msg}")

    # 1. READ_FAULT_CONTEXT
    ctx = da.get_fault_context()
    step("READ_FAULT_CONTEXT", f"entity={ctx.diag_entity_id} error_codes={ctx.error_code_list} "
                               f"(scenario: I={scenario[0]}kA F={scenario[1]}N t={scenario[2]}ms, "
                               f"weld #{scenario[3]} since dress)")
    # 2. SELECT_ERROR_CODE
    ec = ctx.error_code_list[0]
    step("SELECT_ERROR_CODE", f"selected '{ec}'")
    # 3. SUGGEST_SUSPECTS (priority-ordered by counterfactual effect)
    suspects = reasoner.query_suspect_components_by_error_code(ec)
    ordered = sorted(suspects, key=lambda c: int(reasoner.query_priority_id_by_error_code_and_sus_comp(ec, c)[0]))
    step("SUGGEST_SUSPECTS", "priority order (by counterfactual flip of NG->GOOD): "
                             + ", ".join(f"{HUMAN_LABEL[c]}" for c in ordered))
    # 4. CLASSIFY_COMPONENTS (sim detector = our f_weld classifier)
    verdicts = {}
    for c in ordered:
        acc, n = ma.get_sim_univariate_ts_classification_model_by_component(c)
        anomaly = acc[1] == "True"
        verdicts[c] = anomaly
        rec.extend_knowledge_graph_with_signal_classification(anomaly, ec, c, acc[0])
    step("CLASSIFY_COMPONENTS", "anomalous: " + (", ".join(HUMAN_LABEL[c] for c in ordered if verdicts[c]) or "none"))
    # 5. ISOLATE_PROBLEM (mechanism traversal over anomalous nodes -> root cause)
    fault_paths, anom = isolate_fault_paths(reasoner)
    for p in fault_paths:
        rec.record_fault_path(p)
    readable = [" -> ".join(HUMAN_LABEL.get(n, n) for n in p) for p in fault_paths]
    roots = [p[-1] for p in fault_paths]
    step("ISOLATE_PROBLEM", "fault path(s): " + (" | ".join(readable) or "none"))
    # 6. PROVIDE_DIAG_AND_TRACE
    fixes, no_help = reasoner.recommended_interventions()
    diagnosis = {
        "entity": entity_id, "error_code": ec,
        "root_cause": [HUMAN_LABEL[r] for r in roots],
        "fault_paths": readable,
        "recommended_interventions_counterfactual": fixes,
        "did_not_recover": no_help,
    }
    dp.provide_diagnosis(diagnosis)
    step("PROVIDE_DIAG_AND_TRACE",
         f"ROOT CAUSE = {diagnosis['root_cause']}; FIXES = {fixes}; force won't fix it: "
         f"{'increase electrode force (+50%)' in no_help}")

    os.makedirs(OUT, exist_ok=True)
    rec.dump(os.path.join(OUT, "diag_provenance.json"))
    result = {"trace": log, "transitions_count": len(dp.transitions), "diagnosis": diagnosis,
              "node_anomalies": anom}
    json.dump(result, open(os.path.join(OUT, "diag_run.json"), "w"), indent=1)
    return result


if __name__ == "__main__":
    print("=" * 78)
    print("END-TO-END DIAGNOSIS (nesy_diag_smach control flow + f_weld SCM reasoning core)")
    print("Case: nominal settings, electrode overdue for dressing (weld #260) -> NG weld")
    print("=" * 78)
    res = run(scenario=(3.0, 300.0, 5.0, 260), error_codes=["WELD_NG"], entity_id="module_A1")
    print("\n--- DIAGNOSIS ---")
    print(json.dumps(res["diagnosis"], indent=2))
