# Descriptive evidence for Model B identification outputs

## Construction represented by the files

The sentence file contains the sentence-level posterior vector s_mijk. The a_mij file aggregates
those posteriors by firm and role, then normalizes across the four risk themes. All reported risk
shares therefore describe probability mass rather than hard-label counts.

## Dataset checks

- Firms: 149
- Roles: 14
- Firm-role cells: 693
- a_mij rows: 2,772
- Maximum normalization error |sum_j a_mij - 1|: 3.331e-16

## Main descriptive patterns

- The largest role by sentence volume is **Analyst**, representing
  **76.8%** of sentence units and appearing in
  **98.7%** of firms.
- The largest pooled risk theme is **External shock**, accounting for
  **29.5%** of total sentence-level probability mass.
- Dominant pooled theme by observed outcome:
- Type_1: External shock (29.4%).
- Type_2: External shock (30.1%).
- Type_3: External shock (28.8%).

## Interpretation limits

`N_sent` counts sentence/clause units produced by the identification preprocessing stage; it is not
a word count or speaking-time measure. The word cloud is a descriptive visualization. Its role and
theme weights come from the full a_mij matrix, while lexical extraction uses a deterministic hash
sample of the large sentence file for computational tractability. The call-operator role is retained
in formal tables but excluded from the lexical cloud to reduce boilerplate turn-taking language.
