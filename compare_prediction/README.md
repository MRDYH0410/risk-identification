# compare_prediction

This folder runs the fair layered comparison required by the review comments.

## Goal

Construct and evaluate three feature sets on exactly the same common sample:

- **Model A**: traditional financial / market / macro variables only.
- **Model B**: text-only LLM-derived role-risk features only.
- **Model C**: Model B text features + Model A traditional features.

The scripts train separate fitted models for each feature set under the same split protocol and the same algorithms. This makes the comparison isolate the contribution of the information set rather than differences in sample composition or train/validation split.

## Files

```text
compare_prediction/
  common.py
  input/build_comparison_inputs.py
  run_tree_comparison.py
  run_deep_comparison.py
  output/
```

## Recommended commands

From the project root:

```bash
python compare_prediction/input/build_comparison_inputs.py --n-splits 30 --val-size 0.2 --seed 42
python compare_prediction/run_tree_comparison.py
python compare_prediction/run_deep_comparison.py --model mlp
python compare_prediction/run_deep_comparison.py --model ft_transformer
```

For quick testing:

```bash
python compare_prediction/run_tree_comparison.py --max-splits 2
python compare_prediction/run_deep_comparison.py --model mlp --max-splits 2 --epochs 40
```

## Leakage note

The upstream `combine_identification` output includes full-sample `prior_z1`, `prior_z2`, and `prior_z3`. These are useful for checking the interface, but final out-of-sample prediction should avoid using full-sample priors. Therefore, by default, both `run_tree_comparison.py` and `run_deep_comparison.py` recompute fold-level prior projections using only the training firms in each split. Use `--use-precomputed-prior` only for debugging or comparison with the earlier pipeline.

## Main outputs

```text
compare_prediction/output/prepared_inputs/
  common_sample.csv
  model_a_comparison.csv
  model_b_comparison.csv
  model_c_comparison.csv
  feature_manifest.csv
  comparison_input_summary.json

compare_prediction/output/splits/
  repeated_stratified_splits.csv
  split_summary.csv

compare_prediction/output/tree_models/
  metrics_by_split.csv
  metrics_summary.csv
  predictions_val_all.csv
  confusion_matrices_by_split.csv

compare_prediction/output/deep_models/
  metrics_by_split_mlp.csv
  metrics_summary_mlp.csv
  predictions_val_all_mlp.csv
```
