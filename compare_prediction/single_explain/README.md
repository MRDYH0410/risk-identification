# Single-model Model C attribution

This module reproduces the formal out-of-fold attribution framework for the
fixed 50/50 LightGBM-XGBoost Ensemble alone.  It uses the same 149-company
common sample, 30 shared 119/30 outer splits, training-fold preprocessing,
Model C inputs, and validation-fold perturbations as
`compare_prediction/explain`.

From the project root:

```powershell
$env:FORCE_REBUILD = "1"
python -m compare_prediction.single_explain.run_ensemble_attribution
python -m compare_prediction.single_explain.plot_ensemble_attribution
```

When the completed three-learner attribution output is available, the exact
Ensemble rows can be materialized after a standalone split has passed the
built-in equality check:

```powershell
$env:REUSE_VERIFIED_SHARED = "1"
python -m compare_prediction.single_explain.run_ensemble_attribution
```

Formal outputs are written to:

```text
compare_prediction/single_explain/output/
```
