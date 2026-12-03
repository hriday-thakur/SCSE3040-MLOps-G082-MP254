# MP254 Testing Report — Additional Unit & Contract Tests

**Contributor:** Nirmallya Bhowmick (`Nirmallya07`)  
**Branch:** `nirmallya`  
**Group:** `G082`  
**Problem ID:** `MP254` (Wheat Yield per Acre — Surat)  
**Date:** 2026-12-04

---

## 1. Purpose

After merging `origin/main` into `nirmallya` (bringing all four pipeline stages into sync), three key areas lacked dedicated automated test coverage:

1. **`src/mp254/data_quality.py`**: None of its eight public Stage 1 data-quality inspection helpers had unit tests.
2. **`src/mp254/train.py`**: The v1 training, MLflow experiment tracking, model registration, and `joblib` export pipeline had no automated tests.
3. **`app/main.py` contract & logging**: Existing `tests/test_api.py` tested `JsonLogFormatter` in isolation and tested `POST /predict` only with a simple `FakeModel`. End-to-end JSON log emission during `POST /predict`, boundary validation, seed-variety normalization across variants, and serialization round-trip with a real scikit-learn `Pipeline` needed explicit contract coverage.

---

## 2. Testing Methodology

All new tests were designed to run safely in local environments and GitHub Actions CI **without requiring DVC-tracked CSVs** and **without mutating any committed repository artifacts**:

* **Synthetic in-memory DataFrames** (`tests/test_data_quality.py`): Small pandas DataFrames test normal data, injected anomalies, and boundary/edge cases without reading `data/raw/*.csv`.
* **Filesystem & MLflow isolation** (`tests/test_train.py`): Uses `pytest`'s `tmp_path` and `monkeypatch.chdir(tmp_path)` so `train.main()` writes its temporary `mlflow.db`, `mlruns/`, and `models/model.joblib` inside `tmp_path`, clears MLflow environment variables via `monkeypatch.delenv`, and restores the previous MLflow tracking URI, registry URI, and active experiment ID (`mlflow.tracking.fluent._active_experiment_id`) in a `finally` block. The repository's committed `mlflow.db`, `mlruns/`, and `models/model.joblib` remain untouched.
* **Stubbed & temporary pipeline models** (`tests/test_api_contract.py`): Captures `api.logger` output via a temporary `logging.StreamHandler(io.StringIO())` during `TestClient` calls, and serializes/loads a small synthetic `Pipeline` in `tmp_path` via `joblib` rather than relying on the production `models/model.joblib`.

---

## 3. Implemented Test Suites & Cases

### 3.1 `tests/test_data_quality.py` (12 test cases)

| Test Case | Target Function | What It Verifies |
|---|---|---|
| `test_load_datasets_reads_configured_csv_paths` | `load_datasets` | Reads `TRAIN_PATH`, `LATER_PATH`, and `HOLDOUT_PATH` cleanly when patched to temporary CSVs. |
| `test_check_leaking_column_detects_leakage_when_missing_from_holdout` | `check_leaking_column` | Flags `yield_from_mandi_receipt` when target correlation > 0.95 and column is absent from holdout. |
| `test_check_leaking_column_false_when_present_in_holdout_or_low_corr` | `check_leaking_column` | Returns `present=False` when column exists in holdout or when constant values yield `NaN` correlation. |
| `test_check_leaking_column_false_for_non_constant_low_correlation` | `check_leaking_column` | Uses non-constant, genuinely low-correlation values (`abs(correlation) < 0.95`, finite) and verifies `present=False`. |
| `test_check_unit_mixup_detects_1000x_tehsil_west_and_normal_case` | `check_unit_mixup` | Returns `present=False` for normal kg values and `present=True` (`factor=1000`) when `Tehsil West` is 1000× `Tehsil North`. |
| `test_check_unit_mixup_missing_tehsil_raises_key_error` | `check_unit_mixup` | Confirms `KeyError` is raised if a required tehsil (`Tehsil West`) is missing. |
| `test_check_sentinel_value_clean_sentinel_and_domain_violations` | `check_sentinel_value` | Distinguishes clean data, `common_sentinel` (`9999`), and `outside_valid_range` (`soil_ph=15.0`, `sowing_delay_days=-3`). |
| `test_check_sentinel_value_handles_missing_optional_columns` | `check_sentinel_value` | Skips optional domain columns (e.g., missing target in holdout-like DataFrames) without failing. |
| `test_check_duplicate_rows_detects_extra_copies_and_empty_df` | `check_duplicate_rows` | Returns `0` for unique/empty DataFrames and exact extra row count (`2`) when duplicates exist. |
| `test_check_spelling_variants_detects_variants_and_clean_match` | `check_spelling_variants` | Matches clean levels (`present=False`), drops `NaN`, and flags extra training spellings (`"PBW."`, `" DBW-187 "`). |
| `test_check_stuck_sensor_normal_vs_three_day_identical_run_and_gap` | `check_stuck_sensor` | Confirms clean data is not flagged, 3 consecutive identical multi-observation days flag `suspicious=True` with exact `start_date`/`end_date`, and a calendar gap resets the run. |
| `test_check_target_typos_normal_10x_typo_and_iqr_outlier` | `check_target_typos` | Distinguishes clean targets, moderate IQR outliers (`< 10×` median, `present=False`), and `>= 10×` median typos (`present=True`). |

### 3.2 `tests/test_train.py` (2 test cases)

| Test Case | Target | What It Verifies |
|---|---|---|
| `test_train_feature_and_target_configuration_excludes_leakage` | `train.FEATURES`, `train.TARGET`, `train.MODEL_NAME` | Confirms exact 8 model features, target `yield_qtl_per_acre`, and exclusion of `yield_from_mandi_receipt`, `record_id`, `date`, and target. |
| `test_train_main_logs_runs_registers_model_and_saves_joblib_in_isolation` | `train.main` | Runs full training on 30 unique + 2 duplicate synthetic rows in `tmp_path`; verifies 4 `FINISHED` MLflow runs (`v1-config-1/2/3`, `v1-best-registered`), `data_sha256` matching the synthetic CSV, `v1-best-registered` matching the lowest `validation_mae` and parameters (`n_estimators`, `max_depth`, `min_samples_leaf`) among `v1-config-1..3`, exclusion of leakage in logged `features`, version `1` registration of `mp254-wheat-yield`, valid `models/model.joblib` inference, and full MLflow global-state cleanup. |

### 3.3 `tests/test_api_contract.py` (7 test cases)

| Test Case | Target | What It Verifies |
|---|---|---|
| `test_predict_emits_single_json_log_line_without_input_features` | `POST /predict` + `JsonLogFormatter` | Confirms one valid JSON log line per prediction with `level`, `logger`, `message`, `event`, `prediction`, `timestamp`, and excludes all eight raw prediction input fields (`rainfall_mm`, `fertilizer_kg`, `sowing_delay_days`, `irrigation_count`, `soil_ph`, `farm_acres`, `seed_variety`, `tehsil`). |
| `test_predict_normalizes_seed_variety_and_keeps_fertilizer_kg_unchanged` (4 parametrized cases) | `POST /predict` | Verifies `" PBW."`, `"pbw-343 "`, `"dbw."`, and `" hd-. "` normalize cleanly and `fertilizer_kg` for `Tehsil West` is passed unchanged (not divided by 1000). |
| `test_predict_accepts_exact_boundary_values_and_rejects_violations` | `PredictionRequest` | Confirms boundary acceptance (`farm_acres=20.0`, `sowing_delay_days=0` -> `200`) and rejection (`farm_acres=20.01`, non-numeric `rainfall_mm` -> `422`). |
| `test_predict_works_with_temporary_serialized_joblib_pipeline` | `POST /predict` + `create_preprocessor` | Serializes and reloads a synthetic `RandomForestRegressor` `Pipeline` via `joblib` in `tmp_path` and confirms `POST /predict` returns a finite float `prediction`. |

---

## 4. Execution Commands & Observed Results

### 4.1 Individual New Test Suite Runs

1. **`tests/test_data_quality.py`**
   ```bash
   PYTHONPATH=.:src pytest tests/test_data_quality.py -v -ra
   ```
   * **Result:** `12 passed, 2 warnings in 0.32s` (NumPy `RuntimeWarning` on constant-column correlation test).

2. **`tests/test_train.py`**
   ```bash
   PYTHONPATH=.:src pytest tests/test_train.py -v -ra
   ```
   * **Result:** `2 passed, 1 warning in 12.69s` (SQLAlchemy `SADeprecationWarning` from MLflow).

3. **`tests/test_api_contract.py`**
   ```bash
   PYTHONPATH=.:src pytest tests/test_api_contract.py -v -ra
   ```
   * **Result:** `7 passed, 1 warning in 1.07s` (Starlette `DeprecationWarning` on `anyio.abc.BlockingPortal`).

### 4.2 Complete Repository Test Suite Run

```bash
PYTHONPATH=.:src pytest -v -ra
```

* **Result:** **`67 passed, 0 failed, 0 skipped, 4 warnings in 12.84s`**
  * `tests/test_api.py`: 7 passed
  * `tests/test_api_contract.py`: 7 passed
  * `tests/test_data_cleaning.py`: 5 passed
  * `tests/test_data_quality.py`: 12 passed
  * `tests/test_data_splitting.py`: 4 passed
  * `tests/test_data_validation.py`: 13 passed
  * `tests/test_feature_engineering.py`: 2 passed
  * `tests/test_preprocessing.py`: 4 passed
  * `tests/test_stage4.py`: 11 passed
  * `tests/test_train.py`: 2 passed

### 4.3 Artifact Integrity Verification

* `git diff --stat` confirms only the test/report additions were touched: no existing teammate source modules, existing tests, `reports/findings.yaml`, `.dvc` files, `mlflow.db`, `models/model.joblib`, or `.github/workflows/ci.yml` were modified.
