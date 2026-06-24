"""
scm_providers.py - SCM/simulator-backed implementations of nesy_diag_smach's three DI interfaces
(DataAccessor, ModelAccessor, DataProvider). Exact method signatures, so these inject into a forked
nesy_diag_smach unchanged. Dependency-free (no Fuseki, no TensorFlow): the sim IS the detector.
"""


class FaultContext:
    def __init__(self, error_code_list, diag_entity_id):
        self.error_code_list = error_code_list
        self.diag_entity_id = diag_entity_id


class SCMDataAccessor:
    """DataAccessor: fault context + signals + human judgements. Holds the failing scenario."""
    def __init__(self, reasoner, error_code_list, diag_entity_id):
        self.reasoner = reasoner
        self._ctx = FaultContext(error_code_list, diag_entity_id)

    def get_fault_context(self):
        return self._ctx

    def get_signals_by_components(self, components):
        # phase-1 sim mode classifies analytically; no raw signal needed. Return a placeholder per comp.
        return [{"component": c, "time_series": []} for c in components]

    def get_manual_judgement_for_component(self, component):
        # HITL hook (auto-defer to the SCM verdict in headless phase-1)
        return self.reasoner.node_anomalies().get(component, False)

    def get_manual_judgement_for_sensor(self):
        return False


class SCMModelAccessor:
    """ModelAccessor: the sim path IS our f_weld classifier; the real-CNN path stays None until sensor data."""
    def __init__(self, reasoner):
        self.reasoner = reasoner

    def get_keras_univariate_ts_classification_model_by_component(self, component):
        return None  # no trained CNN yet (awaits weld-controller sensor export)

    def get_sim_univariate_ts_classification_model_by_component(self, component):
        anomalies = self.reasoner.node_anomalies()
        gt = bool(anomalies.get(component, False))
        # deterministic mechanistic verdict -> report as a high-accuracy "model" with the SCM ground truth
        return ([0.99, str(gt)], 1)


class SCMDataProvider:
    """DataProvider: collects diagnosis, transitions, and (later) visualizations."""
    def __init__(self):
        self.transitions = []
        self.diagnosis = None
        self.heatmaps = []
        self.causal_graphs = []

    def provide_state_transition(self, state_transition):
        self.transitions.append(state_transition)

    def provide_diagnosis(self, fault_paths):
        self.diagnosis = fault_paths

    def provide_heatmaps(self, heatmaps, title):
        self.heatmaps.append(title)

    def provide_causal_graph_visualizations(self, visualizations):
        self.causal_graphs.append(len(visualizations))
