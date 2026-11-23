
import pandas as pd

from mp254.data_validation import (
    check_missing_values,
    check_duplicates,
    check_leakage,
    check_sentinel_values,
    check_unit_mixup,
    check_target_anomalies,
    check_spelling_variants
)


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
