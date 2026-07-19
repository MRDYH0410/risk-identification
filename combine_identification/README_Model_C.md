# Model C combined identification layer

## Purpose

`combine_identification` builds the prediction-ready interface for Model C:

```text
Model C = Model B text features + Model A financial, market and macro features
```

It does not retrain or modify the sentence-level LLM. The text classifier remains a pure text-identification module. Model C is built by late fusion at the firm-level feature stage.

## Current input files

The latest identification code produces:

```text
identification/output/a_mij__sentence_ctx.csv
identification/output/sentences_scored_llm_ctx.csv
```

`a_mij__sentence_ctx.csv` is the preferred input. If it is missing, the script can reconstruct role-risk shares from `sentences_scored_llm_ctx.csv` using the `prob_risk_*` columns.

Model A is read from:

```text
finance_identification/output/model_a_features.csv
```

## Run

From the project root:

```bash
python combine_identification/build_model_c_features.py
```

For the current core Model A variables only:

```bash
python combine_identification/build_model_c_features.py --no-expanded-model-a
```

## Output files

```text
combine_identification/output/model_b_features__sentence_ctx.csv
combine_identification/output/f_ijz__sentence_ctx.csv
combine_identification/output/model_c_features__sentence_ctx.csv
combine_identification/output/model_c_features.csv
combine_identification/output/model_c_feature_metadata__sentence_ctx.csv
combine_identification/output/model_c_build_summary.json
combine_identification/output/company_id_mapping_template.csv
```

## Important identifier issue

The current project stores Model B company identifiers as transcript company names, while Model A stores company identifiers as finance/security identifiers such as CUSIP or ticker. Because these identifiers do not overlap exactly, Model C cannot produce a non-empty common sample until a mapping file is supplied.

Create this file if needed:

```text
combine_identification/input/company_id_mapping.csv
```

Required columns:

```text
text_company_id, finance_company_id
```

Optional columns:

```text
source_type, outcome_z
```

The script writes a template to:

```text
combine_identification/output/company_id_mapping_template.csv
```

Fill `finance_company_id` using values from `finance_identification/output/model_a_features.csv`, save it as `combine_identification/input/company_id_mapping.csv`, and rerun the script.

## Prediction interface

The Model B output contains:

```text
sample_id
text_company_id
source_type
outcome_z
prior_z1, prior_z2, prior_z3
text__a__ROLE__RISK columns
```

The Model C output contains the same text columns plus Model A variables prefixed as:

```text
fin__firm_return_1y
fin__distance_to_default
fin__tb3ms_decimal
fin__roa
fin__current_ratio
...
```

For the strict final validation, the text prior weights `f_ijz` should be re-estimated inside each training fold to avoid label leakage. This script provides a full-sample prediction-ready version for pipeline construction and preliminary experiments.
