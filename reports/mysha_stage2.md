# Mysha Stage 2: Data Validation

**Group:** G082  
**Problem ID:** MP254  
**Responsibility:** Reusable data validation  
**Date:** 2026-11-23

## Implementation

Added reusable checks in `src/mp254/data_validation.py` for:

- Missing-value counts and exact duplicate-row counts.
- Non-finite numeric values, negative values in non-negative measurement
  columns, and soil pH values outside the broad 0–14 scale.
- Required target presence, missing or non-numeric target entries, negative
  target values, and values above the suspicious threshold of 50 qtl/acre.
- Leakage protection: `check_feature_columns` raises a clear `ValueError` if
  `yield_from_mandi_receipt` appears in a model feature list.
- `validate_dataset`, which brings the checks together without changing the
  input DataFrame.

Existing exploratory helpers remain available for compatibility. This work
does not duplicate preprocessing or apply cleaning transformations. Fertilizer
unit correction and seed-variety normalization remain with their assigned
owners.

## Results from the local CSV files

All files were opened with pandas. The validation functions reported:

| Dataset | Rows × columns | Missing cells | Exact duplicate rows | Numeric issues | Target check |
|---|---:|---:|---:|---|---|
| `train.csv` | 1,044 × 12 | 0 | 44 | None found | 0 missing/non-numeric, 0 negative, 0 above 50 |
| `later.csv` | 300 × 12 | 0 | 0 | None found | 0 missing/non-numeric, 0 negative, 0 above 50 |
| `holdout_features.csv` | 250 × 10 | 0 | 0 | None found | Target is not present, as expected for holdout features |

The training feature split was checked: `yield_from_mandi_receipt` is removed
from the model features, and `yield_qtl_per_acre` is returned as the target.
The raw CSV files were not modified. The numeric checks are broad validation
rules; they do not certify agronomic correctness or resolve the known
fertilizer-unit anomaly.

## Tests

`tests/test_data_validation.py` covers missing counts, exact duplicates,
numeric domain checks, target issues and missing-target errors, leakage
protection, and the existing validation helper interfaces. Running
`python -m pytest -q` completed with **26 passed**. Pytest emitted one warning
because it could not write its optional `.pytest_cache` files; the tests
themselves passed.
