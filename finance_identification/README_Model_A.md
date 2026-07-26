# Model A: point-in-time financial construction

This module constructs the hard-information benchmark on the same information
cutoff used by the textual model.

## Data contract

`build_data_contract.py` creates one row per locked firm:

```text
(company, outcome_z, event_date, cutoff_date)
```

The cutoff is the latest earnings call no later than twelve months before the
terminal event. Market dates, accounting availability dates, macro dates, and
text document dates must not exceed the cutoff. Annual accounting observations
become available 90 days after fiscal period-end.

The formal sample contains 149 firms. The 124 firms with exact event dates are
also exported as a prespecified robustness sample.

## Locked 15-variable specification

1. `firm_return_1y`
2. `market_dd_proxy`
3. `book_dd_proxy`
4. `market_dd_available`
5. `market_equity_m`
6. `roa`
7. `current_ratio`
8. `quick_ratio`
9. `cfo_current_liabilities`
10. `free_cash_flow_margin`
11. `total_debt_total_assets_pct`
12. `total_debt_equity_pct`
13. `lt_debt_total_assets`
14. `price_book`
15. `tb3ms_decimal`

`market_dd_proxy` has constant market-informed semantics and is never filled
with `book_dd_proxy`. Its missing values are imputed only inside each prediction
training fold, with `market_dd_available` retaining the observation status.

`default_point_used` is an audit intermediate, not a predictor.
`asset_default_gap_ratio` is available only in the robustness output, where it
replaces `book_dd_proxy`; the two are not used together.

## Formal outputs

- `output/data_contract.csv`
- `output/model_a_features.csv`
- `output/model_a_features_exact_event.csv`
- `output/model_a_features_robust_ag.csv`
- `output/model_a_feature_metadata.csv`

