# compare_prediction/compare

This folder generates the horizontal comparison figures for the layered Model A/B/C framework.

## Input files

Run the upstream pipeline first:

```bash
python finance_identification/build_model_a_features.py
python combine_identification/build_model_c_features.py
python compare_prediction/input/build_comparison_inputs.py --n-splits 30 --val-size 0.2 --seed 42
python compare_prediction/run_tree_comparison.py
python compare_prediction/run_deep_comparison.py --model mlp
python compare_prediction/run_deep_comparison.py --model ft_transformer
```

The plotting scripts read:

- `compare_prediction/output/tree_models/metrics_by_split.csv`
- `compare_prediction/output/tree_models/predictions_val_all.csv`
- `compare_prediction/output/tree_models/confusion_matrices_by_split.csv`
- `compare_prediction/output/deep_models/metrics_by_split_mlp.csv` optional
- `compare_prediction/output/deep_models/metrics_by_split_ft_transformer.csv` optional
- `compare_prediction/output/prepared_inputs/model_c_comparison.csv`

## Generate Figure 1–5

```bash
python compare_prediction/compare/plot_figures_1_5.py --main-learner LightGBM
```

The default uses `nominal_macro_f1` as the main metric and LightGBM as the unoptimized main learner for class-specific, confusion-matrix and boundary figures. You can also use Ensemble if you want figures based on the type-wise ensemble:

```bash
python compare_prediction/compare/plot_figures_1_5.py --main-learner Ensemble
```

## Output files

Figures are written to:

`compare_prediction/output/compare/`

Main outputs:

1. `figure1_overall_model_performance.png/pdf`
2. `figure2_incremental_value_model_c.png/pdf`
3. `figure3_class_specific_heatmap_<learner>.png/pdf`
4. `figure4_confusion_matrices_<learner>_nominal.png/pdf`
5. `figure5_boundary_analysis_<learner>.png/pdf`

The folder also exports CSV tables behind the figures, including Model C incremental deltas, class-specific summaries, normalized confusion matrices, and boundary-condition metrics.

## Interpretation

- Figure 1 answers whether Model C is the strongest overall feature set.
- Figure 2 directly tests the incremental value of Model C over Model A and Model B.
- Figure 3 shows whether improvements are concentrated in a specific outcome class.
- Figure 4 shows how each feature set changes the error structure.
- Figure 5 shows boundary conditions: financial distress regions and A/B agreement vs disagreement regions.
