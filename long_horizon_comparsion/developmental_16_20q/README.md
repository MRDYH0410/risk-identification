# RQ2 developmental method: 16–20Q current-state early fusion

## What “16–20Q” means

`Q` is continuous event time, not a fiscal-quarter label:

```text
quarters_to_endpoint = (endpoint_date - call_date) / 91.3125
```

The analysis retains calls satisfying `16 < quarters_to_endpoint <= 20`,
approximately four to five years before the locked endpoint. For each company,
the call nearest to the 18-quarter target is retained. The locked endpoint is
mainly the Compustat delisting date and is not asserted to be the legal
bankruptcy petition date.

## Frozen developmental design

- Sample: 93 companies, including 43 bankruptcy and 50 comparison companies.
- Model A: 15 current financial variables.
- Model B: 29 current earnings-call text variables derived from frozen RQ1
  sentence scores.
- Model C: direct concatenation of the same 15 + 29 variables; no C-only
  variable is permitted.
- Learners: L2 Logistic, LightGBM, and XGBoost.
- Validation: the same 30 company-level train/validation splits used by RQ1.
- Preprocessing: fold-local median imputation; fold-local standardization for
  Logistic; balanced training weights.
- Consensus: average repeated held-out probabilities by
  model/learner/company, percentile-rank within model and learner, and equal
  average across the three learners.
- Inference: 20,000 outcome-stratified paired company bootstrap samples for
  confidence intervals and 20,000 paired score-swap randomizations for
  one-sided p-values.
- Joint decision: both C−A and C−B must be at least 0.03, both 95% CI lower
  bounds must exceed zero, and the intersection–union p-value
  `max[p(C−A), p(C−B)]` must be below 0.05.

This is an internally validated developmental analysis. The 16–20Q cell was
selected after inspection of multiple windows, so it does not replace the
frozen 12–16Q history-block primary test and is not prospectively
multiplicity-controlled.

## Run

From:

```text
C:\MRDYH\paper\risk identification\code\pythonProject - Copy
```

run the complete cached pipeline:

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.run_pipeline
```

Force a full deterministic refit:

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.run_pipeline --rebuild-models
```

Run acceptance tests only:

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.verify
```

## Outputs

- `output/developmental_16_20q/heldout_predictions_30split.csv.gz`
- `output/developmental_16_20q/company_consensus_scores.csv`
- `output/developmental_16_20q/tables/model_performance.csv`
- `output/developmental_16_20q/tables/learner_performance.csv`
- `output/developmental_16_20q/tables/paired_inference.csv`
- `output/developmental_16_20q/developmental_16_20q_conclusion.json`
- `output/developmental_16_20q/model_fit_manifest.json`
- `output/developmental_16_20q/rq1_integrity_check.json`
- `figures_output/developmental_16_20q/`

Every prediction cache is validated against SHA-256 hashes of the landmark
panel, feature metadata, and frozen RQ1 split file. The pipeline also hashes
the RQ1 code, formal outputs, key frozen inputs, figures, and reports before
and after execution and fails if any RQ1 asset changes.

