"""Unit tests for public data-quality checks in mp254.data_quality."""

import numpy as np
import pandas as pd
import pytest

from mp254 import data_quality


def _make_clean_df():
    """Create a small, clean synthetic dataset covering three consecutive dates."""
    return pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5", "R6"],
            "date": [
                "2026-01-01",
                "2026-01-01",
                "2026-01-02",
                "2026-01-02",
                "2026-01-03",
                "2026-01-03",
            ],
            "rainfall_mm": [500, 520, 540, 560, 580, 600],
            "fertilizer_kg": [80.0, 82.0, 84.0, 86.0, 88.0, 90.0],
            "sowing_delay_days": [5, 8, 10, 12, 15, 18],
            "irrigation_count": [2, 3, 4, 2, 3, 4],
            "soil_ph": [6.5, 6.8, 7.0, 7.2, 6.9, 7.1],
            "farm_acres": [4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            "seed_variety": [
                "PBW-343",
                "DBW-187",
                "HD-2967",
                "PBW-343",
                "DBW-187",
                "HD-2967",
            ],
            "tehsil": [
                "Tehsil North",
                "Tehsil West",
                "Tehsil South",
                "Tehsil North",
                "Tehsil West",
                "Tehsil South",
            ],
            "yield_from_mandi_receipt": [18.1, 19.2, 20.0, 21.1, 22.0, 23.2],
            "yield_qtl_per_acre": [18.0, 19.0, 20.0, 21.0, 22.0, 23.0],
        }
    )


def test_load_datasets_reads_configured_csv_paths(tmp_path, monkeypatch):
    train_df = _make_clean_df()
    later_df = train_df.iloc[:2].copy()
    holdout_df = train_df.drop(
        columns=["yield_from_mandi_receipt", "yield_qtl_per_acre"]
    )

    train_path = tmp_path / "train.csv"
    later_path = tmp_path / "later.csv"
    holdout_path = tmp_path / "holdout_features.csv"

    train_df.to_csv(train_path, index=False)
    later_df.to_csv(later_path, index=False)
    holdout_df.to_csv(holdout_path, index=False)

    monkeypatch.setattr(data_quality, "TRAIN_PATH", train_path)
    monkeypatch.setattr(data_quality, "LATER_PATH", later_path)
    monkeypatch.setattr(data_quality, "HOLDOUT_PATH", holdout_path)

    loaded_train, loaded_later, loaded_holdout = data_quality.load_datasets()

    assert loaded_train.shape == train_df.shape
    assert loaded_later.shape == later_df.shape
    assert loaded_holdout.shape == holdout_df.shape


def test_check_leaking_column_detects_leakage_when_missing_from_holdout():
    train = _make_clean_df()
    holdout = train.drop(columns=["yield_from_mandi_receipt", "yield_qtl_per_acre"])

    result = data_quality.check_leaking_column(train, holdout)

    assert result["present"] == True
    assert result["column"] == "yield_from_mandi_receipt"
    assert result["correlation"] > 0.95


def test_check_leaking_column_false_when_present_in_holdout_or_low_corr():
    train = _make_clean_df()
    holdout_with_col = train.drop(columns=["yield_qtl_per_acre"])

    res_in_holdout = data_quality.check_leaking_column(train, holdout_with_col)
    assert res_in_holdout["present"] == False

    low_corr_train = train.copy()
    low_corr_train["yield_from_mandi_receipt"] = [10, 10, 10, 10, 10, 10]
    holdout_clean = train.drop(columns=["yield_from_mandi_receipt", "yield_qtl_per_acre"])

    res_low_corr = data_quality.check_leaking_column(low_corr_train, holdout_clean)
    assert res_low_corr["present"] == False
    assert np.isnan(res_low_corr["correlation"])


def test_check_leaking_column_false_for_non_constant_low_correlation():
    train = _make_clean_df()
    # Non-constant values whose correlation with yield_qtl_per_acre is well below 0.95
    train["yield_from_mandi_receipt"] = [10.0, 22.0, 14.0, 25.0, 11.0, 19.0]
    holdout = train.drop(columns=["yield_from_mandi_receipt", "yield_qtl_per_acre"])

    result = data_quality.check_leaking_column(train, holdout)

    assert result["present"] == False
    assert result["column"] == "yield_from_mandi_receipt"
    assert np.isfinite(result["correlation"])
    assert abs(result["correlation"]) < 0.95


def test_check_unit_mixup_detects_1000x_tehsil_west_and_normal_case():
    clean = _make_clean_df()
    clean_res = data_quality.check_unit_mixup(clean)
    assert clean_res["present"] == False
    assert np.isclose(clean_res["ratio"], 85.0 / 83.0)

    mixed = clean.copy()
    mixed.loc[mixed["tehsil"] == "Tehsil West", "fertilizer_kg"] *= 1000
    mixed_res = data_quality.check_unit_mixup(mixed)
    assert mixed_res["present"] == True
    assert mixed_res["column"] == "fertilizer_kg"
    assert mixed_res["group_value"] == "Tehsil West"
    assert mixed_res["factor"] == 1000
    assert 900 <= mixed_res["ratio"] <= 1100


def test_check_unit_mixup_missing_tehsil_raises_key_error():
    df = _make_clean_df()
    df = df[df["tehsil"] != "Tehsil West"].copy()

    with pytest.raises(KeyError):
        data_quality.check_unit_mixup(df)


def test_check_sentinel_value_clean_sentinel_and_domain_violations():
    clean = _make_clean_df()
    assert data_quality.check_sentinel_value(clean) == {
        "present": False,
        "findings": [],
    }

    with_sentinel = clean.copy()
    with_sentinel.loc[0, "rainfall_mm"] = 9999
    sentinel_res = data_quality.check_sentinel_value(with_sentinel)
    assert sentinel_res["present"] is True
    assert any(
        item["column"] == "rainfall_mm"
        and item["issue"] == "common_sentinel"
        and item["value"] == 9999
        and item["count"] == 1
        for item in sentinel_res["findings"]
    )

    with_domain_err = clean.copy()
    with_domain_err.loc[0, "soil_ph"] = 15.0
    with_domain_err.loc[1, "sowing_delay_days"] = -3
    domain_res = data_quality.check_sentinel_value(with_domain_err)
    assert domain_res["present"] is True
    assert {item["column"] for item in domain_res["findings"]} == {
        "soil_ph",
        "sowing_delay_days",
    }
    assert all(
        item["issue"] == "outside_valid_range" for item in domain_res["findings"]
    )


def test_check_sentinel_value_handles_missing_optional_columns():
    holdout_like = _make_clean_df().drop(
        columns=["yield_from_mandi_receipt", "yield_qtl_per_acre"]
    )
    res = data_quality.check_sentinel_value(holdout_like)
    assert res["present"] is False
    assert res["findings"] == []


def test_check_duplicate_rows_detects_extra_copies_and_empty_df():
    clean = _make_clean_df()
    assert data_quality.check_duplicate_rows(clean) == {
        "present": False,
        "count": 0,
    }

    with_dups = pd.concat([clean, clean.iloc[[0, 1]]], ignore_index=True)
    assert data_quality.check_duplicate_rows(with_dups) == {
        "present": True,
        "count": 2,
    }

    empty = clean.iloc[0:0]
    assert data_quality.check_duplicate_rows(empty) == {
        "present": False,
        "count": 0,
    }


def test_check_spelling_variants_detects_variants_and_clean_match():
    later = _make_clean_df()
    clean_train = _make_clean_df()

    clean_res = data_quality.check_spelling_variants(clean_train, later)
    assert clean_res["present"] is False
    assert clean_res["true_levels"] == ["DBW-187", "HD-2967", "PBW-343"]

    messy_train = clean_train.copy()
    messy_train.loc[0, "seed_variety"] = "PBW."
    messy_train.loc[1, "seed_variety"] = " DBW-187 "
    messy_train.loc[2, "seed_variety"] = None
    messy_res = data_quality.check_spelling_variants(messy_train, later)
    assert messy_res["present"] is True
    assert "PBW." in messy_res["training_levels"]
    assert messy_res["true_levels"] == ["DBW-187", "HD-2967", "PBW-343"]


def test_check_stuck_sensor_normal_vs_three_day_identical_run_and_gap():
    clean = _make_clean_df()
    clean_result = data_quality.check_stuck_sensor(clean)
    assert set(clean_result["column"]) == {
        "rainfall_mm",
        "fertilizer_kg",
        "sowing_delay_days",
        "irrigation_count",
        "soil_ph",
    }
    assert not clean_result["suspicious"].any()

    # Create a 3-day consecutive stuck run (>= 2 identical readings/day) on soil_ph
    stuck = clean.copy()
    stuck["soil_ph"] = 7.0
    stuck_result = data_quality.check_stuck_sensor(stuck).set_index("column")
    soil_row = stuck_result.loc["soil_ph"]
    assert soil_row["identical_reading_days"] == 3
    assert soil_row["longest_repeated_daily_average"] == 3
    assert bool(soil_row["suspicious"]) is True
    assert soil_row["start_date"] == pd.Timestamp("2026-01-01")
    assert soil_row["end_date"] == pd.Timestamp("2026-01-03")

    # Non-consecutive calendar dates should reset the run
    gapped = stuck.copy()
    gapped.loc[gapped["date"] == "2026-01-02", "date"] = "2026-01-05"
    gapped_result = data_quality.check_stuck_sensor(gapped).set_index("column")
    gapped_soil = gapped_result.loc["soil_ph"]
    assert gapped_soil["identical_reading_days"] == 1
    assert gapped_soil["longest_repeated_daily_average"] == 1
    assert bool(gapped_soil["suspicious"]) is False


def test_check_target_typos_normal_10x_typo_and_iqr_outlier():
    clean = _make_clean_df()
    clean_res = data_quality.check_target_typos(clean)
    assert clean_res == {"present": False, "count": 0, "iqr_outlier_count": 0}

    # Moderate statistical outlier (< 10x median) should not be flagged as 10x typo
    mild_outlier = clean.copy()
    mild_outlier.loc[0, "yield_qtl_per_acre"] = 45.0
    mild_res = data_quality.check_target_typos(mild_outlier)
    assert mild_res["present"] is False
    assert mild_res["count"] == 0
    assert mild_res["iqr_outlier_count"] == 1

    # 10x typo (>= 10 * median) should be flagged
    typo = clean.copy()
    typo.loc[0, "yield_qtl_per_acre"] = 250.0
    typo_res = data_quality.check_target_typos(typo)
    assert typo_res["present"] is True
    assert typo_res["count"] == 1
    assert typo_res["iqr_outlier_count"] == 1
