# Final Model A/B/C prediction pipeline

This folder contains the formal prediction specification used in the final
report. Earlier tree, deep-model, semantic-SVD, and parameter-screening test
files are not part of this delivery.

## Final information sets

- **Model A — Financial:** 15 financial, market, and macro-financial variables.
- **Model B — Textual:** word-level TF-IDF features constructed from the
  LLM-identified risk-salient earnings-call sentences.
- **Model C — Combined:** the identical TF-IDF matrix concatenated with the 15
  Model A variables.

All three information sets use the same balanced multinomial Logistic
classifier and the same 30 repeated stratified 80/20 splits.

## Leakage controls

- Sentence salience uses only the existing near-risk ratio and LLM confidence.
- Company names, generic call headers, and explicit date strings are removed.
- Outcome labels, `source_type`, document paths, and validation observations do
  not enter the text feature matrix.
- Vocabulary, IDF weights, financial imputation, scaling, and class weights are
  fitted independently in each outer training fold.
- `C=1.0`, the 20,000-term cap, and nominal argmax prediction are fixed in
  advance; outer validation labels do not select parameters or thresholds.

## Run

From the project root:

```bash
python compare_prediction/input/build_comparison_inputs.py --n-splits 30 --val-size 0.2 --seed 42
python -m compare_prediction.run_tfidf_logistic_comparison
```

## Formal outputs

```text
compare_prediction/output/tfidf_logistic/
  company_documents.csv.gz
  metrics_by_split.csv
  metrics_summary.csv
  predictions_outer_validation.csv
  run_summary.json
```

The completed 30-split mean validation results are:

| Feature set | Accuracy | Macro-F1 |
|---|---:|---:|
| Model A | 0.6867 | 0.5425 |
| Model B | 0.6678 | 0.4666 |
| Model C | 0.7678 | 0.5814 |
