# Model C: point-in-time combined construction

`combine_identification` creates the firm-level late-fusion interface:

```text
X_C = [X_B || X_A] in R^(d_B + 15)
```

Model A contributes the locked 15-variable financial block from
`finance_identification/output/model_a_features.csv`. Model B contributes the
cutoff-aligned 56 role-theme `a_mij` features from
`identification/output/a_mij__sentence_ctx.csv`. The prediction module attaches
training-fold TF-IDF and FinBERT representations to the same company rows.

No outcome-derived `f_ijz` or `prior_z` feature is constructed or used.

## Run

```bash
python combine_identification/build_model_c_features.py
```

## Formal outputs

- `output/model_b_features__sentence_ctx.csv`
- `output/model_c_features__sentence_ctx.csv`
- `output/model_c_features.csv`
- `output/model_c_feature_metadata__sentence_ctx.csv`
- `output/model_c_build_summary.json`
- `output/haxi_mapping_normalized.csv`

The formal common sample contains 149 firms. The finance block in the prepared
Model C table is asserted to have the same names, order, and values as Model A.
Missing finance values remain unfilled until training-fold preprocessing.

For sparse Logistic, `d_B` is the training-fold TF-IDF vocabulary plus 24
FinBERT PCA and 56 `a_mij` features. For dense learners, `d_B = 16 + 24 + 56 =
96`, and Model C has 111 dense predictors. The final interface must not be
reported as fixed 59/74 dimensions.
