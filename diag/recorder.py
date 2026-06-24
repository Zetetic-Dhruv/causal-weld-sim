"""
recorder.py - lightweight JSON provenance, replacing nesy_diag_smach's OntologyInstanceGenerator.
Keeps the diagnostic trace (every classification / fault path) without a knowledge graph / Fuseki.
Mirrors the instance_gen.extend_knowledge_graph_with_* surface the states call.
"""
import json, os


class Recorder:
    def __init__(self):
        self._n = 0
        self.classifications = []
        self.fault_paths = []

    def _id(self, kind):
        self._n += 1
        return f"{kind}#{self._n}"

    def extend_knowledge_graph_with_signal_classification(self, anomaly, reason, comp, pred, *_):
        cid = self._id("classification")
        self.classifications.append({"id": cid, "component": comp, "anomaly": bool(anomaly),
                                     "pred": pred, "reason": reason})
        return cid

    def extend_knowledge_graph_with_manual_inspection(self, anomaly, reason, comp):
        cid = self._id("manual")
        self.classifications.append({"id": cid, "component": comp, "anomaly": bool(anomaly),
                                     "reason": reason, "type": "manual"})
        return cid

    def extend_knowledge_graph_with_sensor_signal(self, values):
        return self._id("signal")

    def extend_knowledge_graph_with_heatmap(self, method, heatmap):
        return self._id("heatmap")

    def record_fault_path(self, path):
        self.fault_paths.append(path)

    def dump(self, path):
        json.dump({"classifications": self.classifications, "fault_paths": self.fault_paths},
                  open(path, "w"), indent=1)
