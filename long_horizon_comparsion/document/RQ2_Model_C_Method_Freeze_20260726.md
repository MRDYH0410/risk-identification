# RQ2 Model C Method Freeze — 2026-07-26

## Status and scientific boundary

This document is the archival transcription of the revised RQ2 protocol stated in the task log before the new 30-split run. Its filesystem timestamp was later changed by an encoding correction and is therefore not, by itself, evidence of prospective registration. The current dataset had already been examined during earlier RQ2 development, so every result obtained on it is developmental/internal-validation evidence. Confirmatory language requires replication after the method is prospectively registered on new transcripts, corrected legal-bankruptcy dates, or an independent company sample.

Within this developmental audit, no analysis may redefine the recorded primary band, learners, ensemble rule, effect measure, or decision rule after the corresponding 30-split results are observed.

## Revised RQ2

In the distant pre-bankruptcy stage, does a combined model that jointly uses dynamic financial and textual information identify eventual bankruptcy risk more accurately than either single-modality model?

## Model information sets

- **Model A:** the locked 15 financial variables at the landmark plus past-only rolling-four-call mean, most recent change, rolling slope, and expanding mean for each variable.
- **Model B:** frozen RQ1 sentence-risk measurements aggregated at the current call plus past-only rolling-four-call and expanding-history summaries.
- **Model C:** early feature fusion of exactly the Model A and Model B blocks. It is not a post-hoc weighted average of A and B predictions.

All temporal features may use the current or earlier call only. All preprocessing is fitted on outer-training companies only.

## Observation and validation design

- One call nearest the centre of each four-quarter event-time band per company.
- Outcome is fixed by company: eventual bankruptcy versus the existing comparison outcomes; it does not flip with horizon.
- Primary band: **12–16 quarters before the locked endpoint**, centred at 14 quarters.
- The 30 shared RQ1 company splits are reused. Every call and band from one company stays on the same side of a split.
- Fixed learners: regularised Logistic Regression, LightGBM, and XGBoost.
- Each learner is trained on the full outer-training subset for the band. Median imputation, scaling, and all learned transformations are fold-local.

## Symmetric learner-consensus rule

The same rule is applied independently to Models A, B, and C:

1. Average a company’s held-out probabilities across the outer splits in which it appears in validation, separately by learner and model.
2. Convert those held-out consensus probabilities to percentile ranks within the model–learner–band risk set.
3. Take an unweighted mean of the three learner-specific percentile ranks.

The rule is label-free and gives A, B, and C the same ensemble budget.

## Primary estimands and joint decision rule

At the 12–16-quarter band:

- \(\Delta_{CA}=\mathrm{AUC}_C-\mathrm{AUC}_A\)
- \(\Delta_{CB}=\mathrm{AUC}_C-\mathrm{AUC}_B\)
- joint advantage \(=\min(\Delta_{CA},\Delta_{CB})\)

Confidence intervals use a stratified, paired company bootstrap with 20,000 resamples. One-sided p-values use 20,000 company-paired score-swap permutations. The revised RQ2 is supported only if:

1. both point gains are at least 0.03 AUC;
2. both paired 95% bootstrap confidence intervals exclude zero; and
3. the intersection–union permutation p-value \(\max(p_{CA},p_{CB})\) is below 0.05.

A/B equivalence is not part of the revised hypothesis and is not required.

## Locked secondary analyses

- Individual-learner A/B/C results at 12–16 quarters.
- Adjacent bands 8–12 and 16–20 quarters.
- Current-only versus current-plus-history information sets.
- PR AUC and recall at fixed false-positive rates as secondary metrics.
- Event-date-source and coverage diagnostics.
- Sensitivity using equal probability rather than percentile-rank consensus.

Secondary analyses cannot overturn a failed primary joint test and cannot be used to move the primary window.

## Known data limitations

- The sample contains no continuing healthy control group.
- Most bankruptcy endpoints are Compustat delisting dates, not verified legal-bankruptcy filing dates.
- Transcript coverage is asymmetric and sparse at long lead times.
- The revised dynamic Model B is derived from frozen RQ1 sentence measurements but is not numerically identical to RQ1’s cumulative TF–IDF/FinBERT company representation.
