# Model B identification: descriptive statistics and paper-ready figures

This module adds descriptive evidence for the two identification outputs used by the text model:

- `identification/output/sentences_scored_llm_ctx.csv`: sentence-level posterior vectors
  \(s_{mijk}\).
- `identification/output/a_mij__sentence_ctx.csv`: firm-role risk shares \(a_{mij}\).

For sentence \(k\), the classifier outputs four probabilities corresponding to uncertainty, legal or
regulatory pressure, internal constraints, and external shocks. The firm-role matrix is constructed as

\[
a_{mij}=
\frac{\sum_k s^{(j)}_{mijk}}
{\sum_{j'}\sum_k s^{(j')}_{mij'k}}.
\]

Because the four sentence probabilities sum to one, the denominator is numerically equivalent to the
number of sentence units for the firm-role cell. The script verifies this relationship and checks that
each firm-role row sums to one across themes.

## Run

From the project root:

```bash
python -m identification.stats_performance
```

Direct execution also works:

```bash
python identification/stats_performance/run_a_mij_stats.py
```

Install the small visualization dependency set when necessary:

```bash
pip install -r identification/stats_performance/requirements.txt
```

## Main options

```bash
python -m identification.stats_performance \
  --top-roles 8 \
  --top-role-theme-cells 10 \
  --wordcloud-target-rows-per-group 140000 \
  --wordcloud-ngram-max 2 \
  --wordcloud-min-risk-ratio 0.0 \
  --wordcloud-min-companies 3
```

Use `--skip-wordcloud` for a fast run that produces the formal tables and non-lexical figures only.
The input and output paths can be overridden with `--a-mij`, `--sentences`, and `--output-dir`.

## Outputs

The module writes to `identification/stats_performance/output/`.

### Compact tables

Each formal table is exported as CSV, XLSX, and a booktabs-style LaTeX fragment.

1. `table_01_sample_overview`: firms, transcripts, sentence units, role-firm cells, and median
   sentence units per firm by observed failure outcome.
2. `table_02_role_risk_profile`: the top roles plus a compact `Other` row. It reports firm coverage,
   sentence volume, corpus share, and the four within-role risk shares.
3. `table_03_outcome_risk_profile`: four-theme composition by acquisition/merger, bankruptcy, and
   liquidation.
4. `table_04_top_role_theme_cells`: the ten largest role-risk cells in the pooled identification panel.

The paper tables are deliberately limited to eight named roles, four themes, and at most ten ranked
cells. Full-precision raw tables are saved with the `_raw` suffix.

### Figures

- `figure_01_role_speech_share`: role-level sentence share with firm coverage.
- `figure_02_role_risk_composition`: 100% stacked role-risk composition.
- `figure_03_outcome_risk_heatmap`: risk-theme composition by failure outcome.
- `figure_04_role_theme_bubble`: global role-theme exposure and within-role theme share.
- `figure_05_role_theme_weighted_wordcloud`: two-panel, Figure-16-style lexical summary for
  management/corporate speakers and analyst questions.
- `figure_06_theme_specific_role_weighted_wordclouds`: four theme-specific clouds in which word
  color identifies whether the term is carried more strongly by management/corporate speakers or
  by analysts.

Figures are saved in PNG (600 dpi), PDF, and SVG formats.

## Word-cloud weighting logic

The word cloud is not a raw word-frequency cloud. It combines the sentence output with the formal
role-theme structure:

1. The full `a_mij` matrix determines role importance through sentence-unit share and theme
   importance through pooled posterior probability mass.
2. The large sentence file is scanned in full, while lexical tokenization uses a deterministic hash
   sample within each speaker group. The same input therefore produces the same cloud.
3. By default, only sampled sentences with positive `sc_near_risk_ratio` are retained. Sentence weight
   combines lexical risk salience, LLM posterior confidence, role importance, and theme importance.
4. Each sentence contributes softly to all four risk themes rather than only to its top class. Term
   weights then apply class-based TF-IDF and theme-lift shrinkage, which suppress generic call language
   and prevents tiny cells from producing unstable weights.
5. Terms must recur across an approximate minimum number of firms. Company names, generic
   conference-call language, and common stopwords are removed. The call `Operator` role remains in
   formal tables but is excluded from lexical clouds because boilerplate turn-taking language can
   dominate without adding economic content.
6. The two-panel cloud emphasizes the management-versus-analyst channel. The four-panel cloud fixes
   the risk theme and colors each term by the speaker group that carries the larger theme-specific
   contribution.

The exact retained terms and weights are saved in `wordcloud_role_theme_weights.csv`.

## Interpretation limits

- `N_sent` is the number of sentence or clause units created by preprocessing. It is not a word count,
  speaking time, or number of speaking turns.
- The formal descriptive tables are based on all rows of `a_mij`.
- The lexical clouds are descriptive and sampled for computational efficiency; they should not be
  treated as formal hypothesis tests.
- The code reports both machine-readable raw outputs and paper-formatted versions so that the table
  length can be controlled without discarding the underlying statistics.
