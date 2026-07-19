# Model C attribution for Sections 4.3.1–4.3.3

This folder replaces the original Model B-only attribution logic with an attribution design that is faithful to the combined Model C.

## Why the old attribution cannot be reused unchanged

The earlier `predict/explain/attribution.py` explains a text-only surrogate. Model C contains both role-specific text-risk shares and traditional financial or macro-financial variables. A role or risk theme should therefore be interpreted by its incremental contribution while the hard-information block remains inside the fitted prediction model.

The main grouped attribution is

```text
Delta_G(m,z) = P_C(z | X_m) - P_C(z | X_m without group G)
```

The quantity is computed only on validation firms under the existing repeated stratified splits. It is a predictive attribution and should not be described as a causal effect.

## Counterfactual construction

- **Text block**: all role-risk shares are set to zero.
- **Hard-information block**: financial variables are replaced by training-fold medians.
- **Speaker role**: all four risk shares of the focal role are set to zero.
- **Risk theme**: the focal theme is removed from every role and the remaining three theme shares are renormalised within each role.
- **Role-risk pair**, optional: the focal cell is removed and the remaining themes for that role are renormalised.

Every textual counterfactual recomputes `fold_prior_z1`, `fold_prior_z2`, and `fold_prior_z3` using the training-fold role-risk association map. This step is essential. Otherwise the removed text signal would remain indirectly in the text-prior features.

## Main command

Run from the project root:

```bash
python compare_prediction/explain/run_model_c_attribution.py --learner Ensemble
```

The default ensemble selects class-specific LightGBM/XGBoost weights using an inner cross-validation loop on the training firms only. The outer validation labels are not used to choose ensemble weights.

Quick smoke test:

```bash
python compare_prediction/explain/run_model_c_attribution.py \
  --learner LightGBM \
  --max-splits 2
```

Create optional role-risk fingerprints:

```bash
python compare_prediction/explain/run_model_c_attribution.py \
  --learner Ensemble \
  --include-pairs
```

Replot from existing tables:

```bash
python compare_prediction/explain/plot_model_c_attribution.py
```

## Winner policy

The default is:

```bash
--winner-policy positive
```

A firm is assigned `No positive textual driver` when every role or risk-theme contribution is non-positive. This is informative in Model C because hard financial information may carry the prediction for some firms. To reproduce the earlier practice of always assigning a winner, use:

```bash
--winner-policy max
```

## Outputs

Files are written to `compare_prediction/output/explain/`.

### Tables

- `model_c_attribution_by_split_long.csv`
- `model_c_attribution_by_firm.csv`
- `model_c_group_mean_contributions.csv`
- `model_c_dominant_group_by_firm.csv`
- `model_c_dominance_summary.csv`
- `section_4_3_1_information_block_summary.csv`
- `section_4_3_2_role_dominance_summary.csv`
- `section_4_3_3_risk_dominance_summary.csv`
- `model_c_attribution_metrics_by_split.csv`
- `model_c_inner_cv_ensemble_weights.csv`, for the ensemble

### Figures

- `figure6_model_c_information_block_attribution.png/pdf`
- `figure7_model_c_role_dominance.png/pdf`
- `figure8_model_c_risk_theme_dominance.png/pdf`
- `figure9_model_c_role_risk_fingerprint.png/pdf`, only with `--include-pairs`

## Suggested manuscript interpretation

- **4.3.1** introduces the grouped probability attribution and distinguishes text-block and hard-information contributions.
- **4.3.2** reports which role has the largest positive incremental text contribution after hard variables are controlled.
- **4.3.3** reports which risk theme dominates after the theme-removal counterfactual and within-role renormalisation.

The firm is the inferential unit. Repeated validation appearances are averaged before winner shares and confidence intervals are calculated, so repeated splits are not treated as independent firms.
