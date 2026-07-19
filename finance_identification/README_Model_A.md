# Model A financial identification module

This folder constructs the hard-information baseline used as Model A.
It is intentionally separate from `identification/`, because Model B is a text-identification module while Model A is a financial-market-macro feature-construction module.

## Core output

`output/model_a_features.csv`

Each row is a firm-outcome observation identified by `sample_id = type::company_id`.
The current type-to-label mapping is:

- `type_1` -> `outcome_z = 1`
- `type_2` -> `outcome_z = 2`
- `type_3` -> `outcome_z = 3`

## Core Model A variables

1. `firm_return_1y`

   `ln(P_m,t / P_m,t-12)`

2. `default_point_used`

   `max(ST Debt & Current Portion LT Debt, Total Current Liabilities) + 0.5 * Long-Term Debt`

3. `distance_to_default`

   Preferred value is `merton_dd_proxy` when market equity and volatility are available:

   `[ln((E + D) / D) + (r - 0.5 * sigma_V^2)] / sigma_V`

   where `E = price_t * shares_outstanding_m`, `D = default_point_used`, and `sigma_V = E/(E+D) * sigma_E`.

   Fallback value is `book_dd_proxy = ln(total_assets / default_point_used)`.

4. `tb3ms_decimal`

   `TB3MS / 100` matched to the firm reference month.

5. `market_return_1y`

   `ln(SPX_t / SPX_t-12)` matched to the firm reference month.

   The current uploaded project does not include a true S&P 500 price-history file. The old `latest_SPX_t` field is audited and not used because it duplicates firm stock return.
