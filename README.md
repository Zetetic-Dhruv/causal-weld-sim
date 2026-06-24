# the plant the weld station weld simulator + root-cause analysis

A coarse, physics-based forward simulator of the **a resistance-spot-weld station** of an the plant
battery battery line, with a live **root-cause analysis** loop. Built as a research arc: from a flat fault graph
to a genuine mechanistic causal model that runs and diagnoses itself.

**Live demo:** open `web/index.html` (self-contained, no build) or the hosted page (GitHub Pages, `/docs`).

## What it shows
- **Electrode wear degrades welds** — defect rate rises across a weld pass as the tip mushrooms.
- **Current sits in a window** — too little: no nugget; too much: burn-through (expulsion).
- **Root-cause diagnosis** — for any failed weld, a *mechanism* fault path to the root cause, and the fix
  named by abduction-action-prediction (which intervention recovers a good weld). The three regimes
  (worn tip / over-current / off-force) yield three different root causes.

Read the shapes and the cause, not the digits: the percentages are coarse physics priors; one settings
export from the weld-controller weld controller calibrates them. The patterns and the causal attribution hold either way.

## Layout
- `sim/` — the f_weld forward model: `config.json` (params + priors), `fweld.py` (verified RSW sub-models),
  `simulate.py` (Pearl SCM: per-weld + electrode-wear confounder, Monte-Carlo, do-interventions, counterfactuals).
- `diag/` — the RCA integration: `scm_reasoner.py` (SCM-backed reasoner exposing the `nesy_diag_smach`
  `query_*` surface), `scm_providers.py` (the 3 DI interfaces), `recorder.py` (JSON provenance),
  `diag_loop.py` (state-graph driver -> end-to-end diagnosis).
- `web/` + `docs/` — the live interactive demo (`index.html`).
- `out/` — logged results + the causal-DAG export (`fweld_scm_dag.json`).
- `PLAN.md`, `INTEGRATION_nesy_wrapper.md` — the build plan and the wrapper-integration spec.

## Run
```
python3 sim/simulate.py     # run the simulator, log results to out/
python3 diag/diag_loop.py   # end-to-end root-cause diagnosis on a failing weld
```

The physics is a coarse, adversarially-checked forward model with order-of-magnitude priors; it is not yet
calibrated to a specific line. Diagnosis is mechanistic, not a dependency-graph traversal.
