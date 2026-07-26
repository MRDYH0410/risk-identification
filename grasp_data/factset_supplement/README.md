# FactSet transcript supplementation before the RQ1 rebuild

## 1. Build the 77-firm search queue

From the project root:

```powershell
python grasp_data/build_factset_supplement_manifest.py
```

The queue is written to:

```text
grasp_data/factset_supplement/input/factset_supplement_manifest.csv
```

Gap audits are written under `grasp_data/factset_supplement/output/`.

## 2. FactSet login and transcript download

`grasp_data/factset_ec_scraper.py` accepts credentials only through temporary
process environment variables. Never save a password or MFA code in this
repository.

```powershell
$env:FACTSET_USERNAME = "<temporary username>"
$env:FACTSET_PASSWORD = "<temporary password>"
$env:FACTSET_MFA_CODE = "<one-time code, only when requested>"
$env:FACTSET_OUTPUT_TYPE = "Type_2"
$env:FACTSET_SEARCH_QUERY = "<portfolio, ticker, CUSIP, or FactSet ID>"
python grasp_data/factset_ec_scraper.py
```

The current FactSet page controls must be verified before running the complete
77-firm queue. If the generic login or global-search selectors do not match the
institutional login page, capture the relevant input/button HTML or stable
attributes and update the selectors before continuing.

The scraper never silently overwrites an existing transcript. It appends an
auditable record to:

```text
grasp_data/factset_supplement/output/download_ledger.csv
```

## 3. Rebuild sentence inputs from old and new text

After all downloaded transcripts pass the quality and duplicate checks:

```powershell
python wordbag/rebuild_sentence_inputs.py
```

This applies the unchanged `wordbag/calculate_distance.py` logic to all
Type_1/2/3 raw text, writes a corpus manifest and fingerprint, and removes the
`REBUILD_IN_PROGRESS.json` lock only after a successful complete rebuild.

Do not run identification while that lock exists.
