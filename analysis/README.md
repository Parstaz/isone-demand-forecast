# analysis/

One-off checks, run by hand. Nothing in `src/` imports these scripts or reads their data, and a test enforces that.

## target_check.py
- **Checked:** whether the API's demand (D) matches the bulk files' "Demand (MW)" or "Demand (MW) (Adjusted)". It compares every hour, using a full-history API pull from 2026-12-05 (`data/raw/api_target_check/`).
- **Found:** no hour differs in any pairing. API D matches both columns on all 69,476 hours where all three exist.
- **Found:** where reported demand is empty, API D carries EIA's imputed value, which equals "Adjusted". So the target is adjusted demand.
- **Found:** the API's history starts on 2019-01-01. Earlier hours exist only in the bulk files.
- **Run:** `python -m analysis.target_check pull` (done once), then `python -m analysis.target_check`. Writes `target_check_result.json`.

## pumped_storage_check.py
- **Checked:** whether pumped-storage pumping load explains why ISO-NE's forecast runs below EIA demand overnight. Covers test-period hours with a pumped-storage value (2024-11-07 to 2026-12-04).
- **Found:** EIA never reports ISNE pumped storage as negative (0 hours), so pumping load cannot be measured from this data.
- **Found:** the bias stays unexplained: on average ISO-NE's forecast runs 258 MWh below demand in this window.
- **Run:** `python -m analysis.pumped_storage_check`. Writes `pumped_storage_result.json`.
