
import pandas as pd

from mp254.feature_engineering import engineer_features


def test_engineer_features():
    df = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "date": ["2026-01-15", "2026-06-20"],
        "rainfall_mm": [100, 120],
        "fertilizer_kg": [80, 90],
        "seed_variety": ["PBW-343", "DBW-187"]
    })

    result = engineer_features(df)

    assert "record_id" not in result.columns
    assert "date" not in result.columns
    assert result["month"].tolist() == [1, 6]
    assert len(result) == 2


def test_engineer_features_does_not_modify_original():
    df = pd.DataFrame({
        "record_id": ["R1"],
        "date": ["2026-03-10"],
        "rainfall_mm": [100]
    })

    original = df.copy(deep=True)

    engineer_features(df)

    pd.testing.assert_frame_equal(df, original)
