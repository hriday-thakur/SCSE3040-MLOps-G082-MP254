# EDA Dataset Overview

## Scope

This report summarizes the initial audit of `data/raw/train.csv`, `data/raw/later.csv`, and `data/raw/holdout_features.csv`. No source CSV files or existing team reports/code were modified.

## 1. Dataset dimensions and column counts

| dataset | rows | columns | numerical_columns | categorical_columns | target_present |
| --- | --- | --- | --- | --- | --- |
| train | 1044 | 12 | 8 | 4 | True |
| later | 300 | 12 | 8 | 4 | True |
| holdout_features | 250 | 10 | 6 | 4 | False |

## 2. Column names and data types

### train

| column | dtype |
| --- | --- |
| record_id | object |
| date | object |
| rainfall_mm | int64 |
| fertilizer_kg | float64 |
| sowing_delay_days | int64 |
| irrigation_count | int64 |
| soil_ph | float64 |
| farm_acres | float64 |
| seed_variety | object |
| tehsil | object |
| yield_from_mandi_receipt | float64 |
| yield_qtl_per_acre | float64 |

### later

| column | dtype |
| --- | --- |
| record_id | object |
| date | object |
| rainfall_mm | int64 |
| fertilizer_kg | float64 |
| sowing_delay_days | int64 |
| irrigation_count | int64 |
| soil_ph | float64 |
| farm_acres | float64 |
| seed_variety | object |
| tehsil | object |
| yield_from_mandi_receipt | float64 |
| yield_qtl_per_acre | float64 |

### holdout_features

| column | dtype |
| --- | --- |
| record_id | object |
| date | object |
| rainfall_mm | int64 |
| fertilizer_kg | float64 |
| sowing_delay_days | int64 |
| irrigation_count | int64 |
| soil_ph | float64 |
| farm_acres | float64 |
| seed_variety | object |
| tehsil | object |

## 3. Numerical and categorical columns

| dataset | numerical | categorical |
| --- | --- | --- |
| train | rainfall_mm, fertilizer_kg, sowing_delay_days, irrigation_count, soil_ph, farm_acres, yield_from_mandi_receipt, yield_qtl_per_acre | record_id, date, seed_variety, tehsil |
| later | rainfall_mm, fertilizer_kg, sowing_delay_days, irrigation_count, soil_ph, farm_acres, yield_from_mandi_receipt, yield_qtl_per_acre | record_id, date, seed_variety, tehsil |
| holdout_features | rainfall_mm, fertilizer_kg, sowing_delay_days, irrigation_count, soil_ph, farm_acres | record_id, date, seed_variety, tehsil |

> `record_id` and `date` are object/categorical in pandas at load time; `date` is parsed only for range validation.

## 4. Missing values

### Missing-value summary

| dataset | columns_with_missing | total_missing_cells |
| --- | --- | --- |
| train | 0 | 0 |
| later | 0 | 0 |
| holdout_features | 0 | 0 |

### Missing values by column

| dataset | column | missing_count | missing_pct |
| --- | --- | --- | --- |
| train | record_id | 0 | 0 |
| train | date | 0 | 0 |
| train | rainfall_mm | 0 | 0 |
| train | fertilizer_kg | 0 | 0 |
| train | sowing_delay_days | 0 | 0 |
| train | irrigation_count | 0 | 0 |
| train | soil_ph | 0 | 0 |
| train | farm_acres | 0 | 0 |
| train | seed_variety | 0 | 0 |
| train | tehsil | 0 | 0 |
| train | yield_from_mandi_receipt | 0 | 0 |
| train | yield_qtl_per_acre | 0 | 0 |
| later | record_id | 0 | 0 |
| later | date | 0 | 0 |
| later | rainfall_mm | 0 | 0 |
| later | fertilizer_kg | 0 | 0 |
| later | sowing_delay_days | 0 | 0 |
| later | irrigation_count | 0 | 0 |
| later | soil_ph | 0 | 0 |
| later | farm_acres | 0 | 0 |
| later | seed_variety | 0 | 0 |
| later | tehsil | 0 | 0 |
| later | yield_from_mandi_receipt | 0 | 0 |
| later | yield_qtl_per_acre | 0 | 0 |
| holdout_features | record_id | 0 | 0 |
| holdout_features | date | 0 | 0 |
| holdout_features | rainfall_mm | 0 | 0 |
| holdout_features | fertilizer_kg | 0 | 0 |
| holdout_features | sowing_delay_days | 0 | 0 |
| holdout_features | irrigation_count | 0 | 0 |
| holdout_features | soil_ph | 0 | 0 |
| holdout_features | farm_acres | 0 | 0 |
| holdout_features | seed_variety | 0 | 0 |
| holdout_features | tehsil | 0 | 0 |

All datasets have 0% missing values in every column.

## 5. Duplicate records and IDs

| dataset | duplicate_rows | duplicate_record_ids |
| --- | --- | --- |
| train | 44 | 44 |
| later | 0 | 0 |
| holdout_features | 0 | 0 |

Duplicate rows and duplicate `record_id` values are consistent in `train.csv` (44 each). `later.csv` and `holdout_features.csv` have none.

## 6. Numerical descriptive statistics

### train

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rainfall_mm | 1044 | 707.1944 | 289.2047 | 201 | 447.25 | 727.5 | 950 | 1200 |
| fertilizer_kg | 1044 | 28420.2698 | 45475.2688 | 20.1 | 70.275 | 117.4 | 51625 | 148600 |
| sowing_delay_days | 1044 | 21.0584 | 11.6448 | 0 | 11 | 22 | 31 | 40 |
| irrigation_count | 1044 | 3.9665 | 2.404 | 0 | 2 | 4 | 6 | 8 |
| soil_ph | 1044 | 7.0169 | 0.8772 | 5.5 | 6.27 | 7.015 | 7.8 | 8.5 |
| farm_acres | 1044 | 5.9664 | 3.2118 | 0.5 | 2.9775 | 5.95 | 8.6025 | 12 |
| yield_from_mandi_receipt | 1044 | 20.796 | 4.3447 | 8.99 | 17.56 | 20.54 | 23.855 | 33.32 |
| yield_qtl_per_acre | 1044 | 20.8078 | 4.3516 | 8.78 | 17.5475 | 20.495 | 23.8625 | 33.17 |

### later

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rainfall_mm | 300 | 722.6267 | 285.2063 | 201 | 489.25 | 713 | 961 | 1197 |
| fertilizer_kg | 300 | 86.9403 | 40.3275 | 20.1 | 48.15 | 88.25 | 126.225 | 149.9 |
| sowing_delay_days | 300 | 19.45 | 11.6447 | 0 | 9 | 20 | 29 | 40 |
| irrigation_count | 300 | 4.0233 | 2.4115 | 0 | 2 | 4 | 6 | 8 |
| soil_ph | 300 | 6.9821 | 0.8292 | 5.51 | 6.3275 | 6.97 | 7.66 | 8.5 |
| farm_acres | 300 | 10.8542 | 3.2203 | 5.23 | 8.075 | 10.93 | 13.4625 | 16.68 |
| yield_from_mandi_receipt | 300 | 28.9186 | 6.2022 | 14.32 | 23.9675 | 28.825 | 32.465 | 47.53 |
| yield_qtl_per_acre | 300 | 28.9429 | 6.2102 | 14.28 | 23.9775 | 28.745 | 32.5275 | 47.77 |

### holdout_features

| column | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rainfall_mm | 250 | 700.58 | 284.9579 | 203 | 453.25 | 710 | 936.5 | 1192 |
| fertilizer_kg | 250 | 84.4132 | 36.7483 | 20 | 52.5 | 86.25 | 116.125 | 149.7 |
| sowing_delay_days | 250 | 19.264 | 11.6534 | 0 | 9 | 17 | 30 | 40 |
| irrigation_count | 250 | 3.936 | 2.355 | 0 | 2 | 4 | 6 | 8 |
| soil_ph | 250 | 6.9724 | 0.8754 | 5.5 | 6.2175 | 6.96 | 7.6575 | 8.49 |
| farm_acres | 250 | 10.6028 | 3.388 | 5.22 | 7.765 | 10.445 | 13.35 | 16.67 |

## 7. Unique-value counts for categorical columns

| dataset | column | unique_values |
| --- | --- | --- |
| train | record_id | 1000 |
| train | date | 179 |
| train | seed_variety | 15 |
| train | tehsil | 3 |
| later | record_id | 300 |
| later | date | 61 |
| later | seed_variety | 3 |
| later | tehsil | 3 |
| holdout_features | record_id | 250 |
| holdout_features | date | 30 |
| holdout_features | seed_variety | 3 |
| holdout_features | tehsil | 3 |

## 8. Target column presence

| dataset | target_present |
| --- | --- |
| train | True |
| later | True |
| holdout_features | False |

`yield_qtl_per_acre` is present in `train.csv` and `later.csv`, but absent from `holdout_features.csv`, which is feature-only.

## 9. Date and record ID ranges

| dataset | date_min | date_max | invalid_date_count | record_id_min | record_id_max |
| --- | --- | --- | --- | --- | --- |
| train | 2026-01-01 | 2026-06-30 | 0 | R00001 | R01000 |
| later | 2026-07-01 | 2026-08-31 | 0 | R20001 | R20300 |
| holdout_features | 2026-09-01 | 2026-09-30 | 0 | R50001 | R50250 |

The date coverage is sequential: training covers January-June, later covers July-August, and holdout covers September 2026.

## 10. Schema comparison

| column | train | later | holdout_features |
| --- | --- | --- | --- |
| date | object | object | object |
| farm_acres | float64 | float64 | float64 |
| fertilizer_kg | float64 | float64 | float64 |
| irrigation_count | int64 | int64 | int64 |
| rainfall_mm | int64 | int64 | int64 |
| record_id | object | object | object |
| seed_variety | object | object | object |
| soil_ph | float64 | float64 | float64 |
| sowing_delay_days | int64 | int64 | int64 |
| tehsil | object | object | object |
| yield_from_mandi_receipt | float64 | float64 | MISSING |
| yield_qtl_per_acre | float64 | float64 | MISSING |

### Key schema observations

- `train.csv` and `later.csv` have identical 12-column schemas and identical data types.
- `holdout_features.csv` contains the same 10 feature columns as the training datasets.
- Holdout omits `yield_from_mandi_receipt` and `yield_qtl_per_acre`; this is expected for a feature-only holdout.
- Both feature datasets use 6 numerical feature columns plus `record_id`, `date`, `seed_variety`, and `tehsil`.

## Initial audit conclusion

- No missing values or invalid parsed dates were detected.
- `train.csv` has 44 duplicate rows and 44 duplicate `record_id` values; later and holdout contain no duplicates.
- The target is available only in the supervised datasets.
- Schema drift is limited to the intended holdout target/receipt-column removal.
