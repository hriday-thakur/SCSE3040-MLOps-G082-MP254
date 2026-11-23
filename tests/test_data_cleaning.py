
import pandas as pd

from mp254.data_cleaning import (
    remove_duplicates,
    correct_fertilizer_units,
    normalize_seed_variety,
    clean_training_data,
    separate_features_target
)


def test_remove_duplicates():
    df = pd.DataFrame({
        "record_id": ["R1", "R1", "R2"],
        "value": [10, 10, 20]
    })

    result = remove_duplicates(df)

    assert len(result) == 2
    assert result.duplicated().sum() == 0


def test_correct_fertilizer_units():
    df = pd.DataFrame({
        "tehsil": ["Tehsil West", "Tehsil North"],
        "fertilizer_kg": [85000, 90]
    })

    result = correct_fertilizer_units(df)

    assert result.loc[0, "fertilizer_kg"] == 85
    assert result.loc[1, "fertilizer_kg"] == 90


def test_normalize_seed_variety():
    df = pd.DataFrame({
        "seed_variety": [" PBW-343", "Dbw-187", "HD-2967 ", "PBW."]
    })

    result = normalize_seed_variety(df)

    assert result["seed_variety"].tolist() == [
        "PBW-343", "DBW-187", "HD-2967", "PBW-343"
    ]


def test_separate_features_target():
    df = pd.DataFrame({
        "rainfall_mm": [100, 120],
        "yield_from_mandi_receipt": [20, 22],
        "yield_qtl_per_acre": [19, 21]
    })

    x, y = separate_features_target(df)

    assert "yield_qtl_per_acre" not in x.columns
    assert "yield_from_mandi_receipt" not in x.columns
    assert y.tolist() == [19, 21]


def test_cleaning_does_not_modify_original():
    df = pd.DataFrame({
        "tehsil": ["Tehsil West"],
        "fertilizer_kg": [85000],
        "seed_variety": [" PBW-343"]
    })

    original = df.copy(deep=True)

    clean_training_data(df)

    pd.testing.assert_frame_equal(df, original)
