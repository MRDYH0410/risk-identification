# RQ2 Model C Development Specification v2 — 2026-07-26

## Why a second specification exists

The first frozen 30-split test used current-plus-history blocks at 12–16 quarters. Model C was higher than A and B, but its gain over Model A was not statistically resolved. That failure remains part of the permanent output and is not overwritten.

The locked secondary analysis then showed that the high-dimensional rolling-history expansion was not the source of the useful complementarity. A more parsimonious current-state early-fusion Model C produced a large, consistent advantage in the 16–20-quarter band. This document records that model as the recommended RQ2 development specification for independent replication.

Because the same sample informed this choice, the current result is pilot or developmental evidence, not a fresh confirmatory test.

## Recommended RQ2

> At a distant pre-bankruptcy stage, does the joint current-state representation of textual and financial information identify eventual bankruptcy risk more accurately than either current-state information source alone?

## Fixed development specification

- Primary development band: 16–20 quarters before the locked endpoint, centred at 18 quarters.
- Model A: the 15 point-in-time financial fields available at the selected earnings-call date.
- Model B: 29 low-dimensional current-call textual measurements derived from frozen RQ1 sentence-risk scores, role structure, theme probabilities, salience, and analyst–management gaps.
- Model C: early feature concatenation of those exact A and B blocks.
- Learners: Logistic Regression, LightGBM, and XGBoost.
- Validation: the 30 shared RQ1 company splits; all calls and bands for a company remain on the same side.
- Consensus: average each learner’s repeated held-out probability by company, convert to a within-band percentile rank, then equally average the three ranks. The identical rule applies to A, B, and C.
- Inference: 20,000 paired, outcome-stratified company bootstrap resamples for confidence intervals and 20,000 company-paired score-swap permutations for one-sided p-values.
- Joint support requires C−A and C−B each to be at least 0.03 AUC, each 95% paired interval to be positive, and the intersection–union p-value to be below 0.05.

## Interpretation of “accumulation”

The data do not support estimating a high-dimensional longitudinal history for most bankruptcy firms: 26 of 77 have no call within 16 quarters and 43 have fewer than four. Accordingly, the recommended model treats each landmark as a joint state estimate. Financial statements and the current earnings call summarize information accumulated through different institutional channels; Model C tests whether combining those contemporaneous state estimates reveals risk that either view misses.

Explicit rolling-history A/B/C models remain a sensitivity analysis. They cannot replace the current-state result and, on this sample, they do not pass the joint Model C test.

## Current pilot evidence

At the 16–20-quarter band (93 companies; 43 bankruptcy and 50 comparison):

- Model A AUC = 0.699.
- Model B AUC = 0.641.
- Model C AUC = 0.815.
- C−A = 0.117, paired 95% CI [0.020, 0.216].
- C−B = 0.174, paired 95% CI [0.082, 0.272].
- Intersection–union permutation p = 0.011.
- PR AUC: A = 0.650, B = 0.733, C = 0.805.

All three individual learners also have a higher Model C point estimate than both A and B in this band. This cross-learner direction is a robustness check; the equal learner consensus remains the reported estimator.

## Claims that remain prohibited

- The current result is not an independent confirmation because the sample was used during method development.
- It does not establish that C dominates at every horizon.
- It does not establish legal-bankruptcy lead time while most endpoints remain Compustat delisting dates.
- It does not generalize to healthy continuing firms because the current comparison group consists of acquisition/merger and liquidation outcomes.
