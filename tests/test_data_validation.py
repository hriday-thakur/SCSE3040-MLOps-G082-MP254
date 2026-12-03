
import pandas as pd
import pytest

from mp254.data_validation import (
    check_missing_values,
    check_duplicates,
    check_leakage,
    check_sentinel_values,
    check_unit_mixup,
    check_target_anomalies,
    check_spelling_variants,
    check_numeric_values,
    check_target_values,
    check_feature_columns,
    validate_dataset
)
from mp254.data_cleaning import separate_features_target


def test_check_missing_values():
    df = pd.DataFrame({
        "rainfall_mm": [10, None],
        "soil_ph": [6.5, 7.0]
    })

    result = check_missing_values(df)

    assert result["rainfall_mm"] == 1
    assert result["soil_ph"] == 0


def test_check_duplicates():
    df = pd.DataFrame({
        "value": [10, 10, 20]
    })

    assert check_duplicates(df) == 1


def test_check_leakage():
    df = pd.DataFrame({
        "yield_from_mandi_receipt": [20, 22]
    })

    assert check_leakage(df, "yield_from_mandi_receipt") is True
    assert check_leakage(df, "unknown_column") is False


def test_check_sentinel_values():
    df = pd.DataFrame({
        "rainfall_mm": [10, -999, 20],
        "soil_ph": [6.5, 7.0, 7.5]
    })

    assert check_sentinel_values(df) == {"rainfall_mm": 1}


def test_check_unit_mixup():
    df = pd.DataFrame({
        "tehsil": ["Tehsil North"] * 3 + ["Tehsil South"] * 3 + ["Tehsil West"] * 3,
        "fertilizer_kg": [80, 90, 100, 85, 95, 105, 80000, 90000, 100000]
    })

    result = check_unit_mixup(df)

    assert result["group"] == "Tehsil West"
    assert result["ratio"] > 100


def test_check_target_anomalies():
    df = pd.DataFrame({
        "yield_qtl_per_acre": [10, 20, 30, 60]
    })

    assert check_target_anomalies(df) == 1


def test_check_spelling_variants():
    df = pd.DataFrame({
        "seed_variety": ["PBW-343", "PBW.", "DBW-187", "HD-2967"]
    })

    result = check_spelling_variants(df)

    assert result["variant_counts"]["PBW."] == 1
    assert result["unexpected_levels"] == []


def test_check_numeric_values_reports_invalid_domains():
    df = pd.DataFrame({
        "rainfall_mm": [10, -1],
        "soil_ph": [6.5, 15],
        "temperature": [20.0, float("inf")],
    })

    result = check_numeric_values(df)

    assert result["rainfall_mm"]["negative"] == 1
    assert result["soil_ph"]["outside_ph_scale_0_to_14"] == 1
    assert result["temperature"]["non_finite"] == 1


def test_check_target_values_reports_missing_negative_and_suspicious():
    df = pd.DataFrame({"yield_qtl_per_acre": [20, -1, 55, None]})

    result = check_target_values(df)

    assert result["missing_or_non_numeric"] == 2
    assert result["negative"] == 1
    assert result["above_suspicious_upper"] == 1


def test_check_target_values_has_useful_error_when_column_missing():
    with pytest.raises(ValueError, match="Required target column"):
        check_target_values(pd.DataFrame({"feature": [1]}))


def test_check_feature_columns_rejects_leakage_column():
    assert check_feature_columns(["rainfall_mm", "soil_ph"]) is True
    with pytest.raises(ValueError, match="must be excluded"):
        check_feature_columns(["rainfall_mm", "yield_from_mandi_receipt"])


def test_training_feature_split_excludes_leakage_column():
    df = pd.DataFrame({
        "rainfall_mm": [10, 20],
        "yield_from_mandi_receipt": [19, 21],
        "yield_qtl_per_acre": [18, 20],
    })

    features, target = separate_features_target(df)

    assert check_feature_columns(features.columns) is True
    assert target.tolist() == [18, 20]


def test_validate_dataset_returns_expected_checks():
    df = pd.DataFrame({
        "rainfall_mm": [10, 10],
        "yield_qtl_per_acre": [20, 20],
    })

    result = validate_dataset(df)

    assert result["missing_values"]["rainfall_mm"] == 0
    assert result["duplicate_rows"] == 1
    assert result["numeric_issues"] == {}
    assert result["target"]["above_suspicious_upper"] == 0
