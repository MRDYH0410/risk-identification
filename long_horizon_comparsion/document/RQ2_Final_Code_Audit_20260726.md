# RQ2 Final Code Audit — 2026-07-26

## Final status

**PASS**, with the scientific result explicitly split into:

- frozen history-block primary: `PRIMARY_MODEL_C_HYPOTHESIS_NOT_SUPPORTED`;
- current-only 16–20Q candidate: developmental joint Model C support, permutation IUT p = 0.010599.

The second result does not replace the first and requires independent preregistered replication.

## Verified pipeline

- 14 active Python modules compile successfully.
- No active Python file or README references the deleted baseline, coverage-aware, or complementarity entry points.
- End-to-end reconstruction succeeds after rebuilding call documents, financial landmarks, the firm-band panel, all 30 model splits, inference, figures, and calibrated sensitivities.
- Final smoke test:
  - panel rows: 487;
  - stable-band companies: 126;
  - base prediction rows: 23,706;
  - outer splits: 30;
  - frozen-primary companies: 94;
  - developmental candidate: 16–20Q;
  - status: PASS.

## Audit fixes incorporated

1. **Chunk-safe salience aggregation.** `build_call_documents.py` now aggregates salience sum and sentence count across 150,000-row chunks before computing the call mean. This corrects four cross-chunk calls.
2. **Coverage diagnostics.** `evaluate_model_c_advantage.py` now counts unique calls available by each landmark date from the call-feature file. At 12–16Q the bankruptcy/comparison medians are 10/27; at 16–20Q they are 7/24.5.
3. **Cache provenance.** Model cache reuse requires matching SHA-256 hashes for the firm-band panel, feature metadata, and RQ1 split file. Evaluation cache reuse requires matching prediction, panel, and call-feature hashes plus all derived artifacts.
4. **Formal p-values.** Paired 95% confidence intervals use outcome-stratified company bootstrap; one-sided p-values use company-paired score-swap permutation. The IUT uses the maximum of the two permutation p-values.
5. **Operational threshold calibration.** The optional module now treats 5% as a target upper bound. When a calibration cohort has fewer than 20 negatives, it selects a threshold strictly above the relevant negative quantile, producing zero empirical calibration false positives rather than incorrectly calling an 8–11% rate “5%”.
6. **Expanded smoke test.** The test now verifies input/output hashes, the corrected coverage diagnostic, permutation method, the unique 16–20Q supportive cell, and the calibrated empirical-FPR bound.

## Final numerical results

### Frozen history-block primary, 12–16Q

- AUC(A) = 0.669351
- AUC(B) = 0.590888
- AUC(C) = 0.702025
- C−A = 0.032674, paired 95% CI [−0.052462, 0.119190], permutation p = 0.221239
- C−B = 0.111137, paired 95% CI [0.012885, 0.212385], permutation p = 0.010649
- IUT p = 0.221239; joint hypothesis not supported

### Developmental current-only candidate, 16–20Q

- companies = 93 (43 bankruptcy, 50 comparison)
- AUC(A) = 0.698605; PR AUC = 0.650466
- AUC(B) = 0.641163; PR AUC = 0.732663
- AUC(C) = 0.815349; PR AUC = 0.804575
- C−A = 0.116744, paired 95% CI [0.020000, 0.216047], permutation p = 0.010599
- C−B = 0.174186, paired 95% CI [0.082326, 0.272326], permutation p < 0.001
- IUT p = 0.010599; developmental joint rule passes

## Provenance hashes

- `firm_band_panel.csv.gz`: `d91e8fe2c0a03815c5fc06478359672d2f6c07deba01d9320b0485e18790fb5f`
- `base_predictions_30split.csv.gz`: `f1af75c46665b12a9837a9bf029cde9a098ba0ce192fa54af3f98ea564bff52c`
- `current_only_predictions_30split.csv.gz`: `a235485c4b77ab8feea5de53eb2e06177466ebe9c319e69f0417302d37e1d214`
- final DOCX: `ebd36974e9263da996aa4d0827faa39af666e42f9552d045fce1b4ae70fe346d`

## Legacy cleanup

- deleted files: 107;
- deleted bytes: 257,517,207;
- deletion manifest: `RQ2_Legacy_Deletion_Manifest_20260726.csv`;
- lightweight recovery archive SHA-256: `09CF18EC1B335A3F1B3414C67925D71B13780E8BDB983EA3AAAAEB096A4A9848`;
- full frozen snapshot SHA-256: `66BB5C7470546F01E743CB66ADB7A03B7A762DF7EF9A95E8308967B4E9DE9DA7`.

All large deleted targets were confirmed present in the full frozen snapshot before removal.
