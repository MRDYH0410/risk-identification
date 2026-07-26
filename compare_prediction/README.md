# Final Model A/B/C prediction pipeline

The formal comparison uses 149 common firms and 30 shared repeated stratified
119/30 train-validation splits.

## Information sets

- **Model A - Financial:** the locked 15-variable point-in-time block.
- **Model B - Textual:** cutoff-aligned TF-IDF, 24 training-fold FinBERT PCA
  components, and 56 role-theme `a_mij` features.
- **Model C - Combined:** `X_C = [X_B || X_A]`, with the identical 15 Model A
  columns and values.

For Logistic, Model B retains the training-fold sparse TF-IDF vocabulary and
adds 24 FinBERT plus 56 `a_mij` components. For dense learners, TF-IDF is
compressed to 16 training-fold components, so Model B has 96 dense features
and Model C has 111. The text dimension must not be described as a fixed 59 or
the combined model as a fixed 74.

## Learners

1. TF-IDF/FinBERT multinomial Logistic
2. LightGBM
3. XGBoost
4. fixed 50/50 LightGBM-XGBoost Ensemble
5. FT-Transformer

The Logistic specification is a conventional linear statistical-learning
model; TF-IDF is its text representation, not a neural-network layer.
FT-Transformer is the only deep-learning learner in the formal comparison.

The selected prediction diagnostics and all attribution results use the same
three focal learners: TF-IDF/FinBERT Logistic, the fixed tree Ensemble, and
FT-Transformer.

Vocabulary, IDF, dimensionality reduction, finance imputation, and scaling are
fitted inside each training fold. No outcome-derived text prior is included.

## Reproduction

From the project root:

```powershell
python compare_prediction/input/build_comparison_inputs.py --n-splits 30 --val-size 0.2 --seed 42
python -m compare_prediction.run_finbert_semantic_comparison
python -m compare_prediction.plot_finbert_results

$env:DIAGNOSTIC_ONLY = "1"
python -m compare_prediction.run_finbert_semantic_comparison
python -m compare_prediction.plot_selected_prediction_diagnostics

$env:FORCE_REBUILD = "1"
python -m compare_prediction.explain.run_three_learner_attribution
python -m compare_prediction.explain.plot_three_learner_attribution
python -m compare_prediction.explain.plot_attribution_multiview
```

Formal outputs are written to:

```text
compare_prediction/output/finbert_semantic_final/
compare_prediction/output/selected_prediction_diagnostics/
compare_prediction/output/attribution_three_learners/
```
