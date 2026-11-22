
import pandas as pd

from mp254.preprocessing import (
    prepare_training_data,
    prepare_holdout_data
)


def test_prepare_training_data():
    df = pd.DataFrame({
        "record_id": ["R1", "R1", "R2"],
        "date": ["2026-01-15", "2026-01-15", "2026-02-15"],
        "rainfall_mm": [100, 100, 120],
        "fertilizer_kg": [85000, 85000, 90],
        "sowing_delay_days": [2, 2, 3],
        "irrigation_count": [4, 4, 5],
        "soil_ph": [6.5, 6.5, 7.0],
        "farm_acres": [2, 2, 3],
        "seed_variety": [" PBW-343", " PBW-343", "DBW-187"],
        "tehsil": ["Tehsil West", "Tehsil West", "Tehsil North"],
        "yield_from_mandi_receipt": [20, 20, 22],
        "yield_qtl_per_acre": [19, 19, 21]
    })

    x, y = prepare_training_data(df)

    assert len(x) == 2
    assert len(y) == 2
    assert "record_id" not in x.columns
    assert "date" not in x.columns
    assert "yield_from_mandi_receipt" not in x.columns
    assert "yield_qtl_per_acre" not in x.columns
    assert x.loc[0, "fertilizer_kg"] == 85


def test_prepare_holdout_data():
    df = pd.DataFrame({
        "record_id": ["H1", "H2"],
        "date": ["2026-01-15", "2026-02-15"],
        "rainfall_mm": [100, 120],
        "fertilizer_kg": [85, 90],
        "sowing_delay_days": [2, 3],
        "irrigation_count": [4, 5],
        "soil_ph": [6.5, 7.0],
        "farm_acres": [2, 3],
        "seed_variety": ["PBW-343", "DBW-187"],
        "tehsil": ["Tehsil West", "Tehsil North"]
    })

    ids, x = prepare_holdout_data(df)

    assert ids.tolist() == ["H1", "H2"]
    assert len(x) == 2
    assert "record_id" not in x.columns
    assert x.loc[0, "fertilizer_kg"] == 85
    assert x["month"].tolist() == [1, 2]

def test_create_preprocessor():
    import pandas as pd
    from mp254.preprocessing import create_preprocessor

    data = pd.DataFrame({
        "seed_variety": ["PBW-343", "DBW-187", "HD-2967"],
        "tehsil": ["Tehsil North", "Tehsil South", "Tehsil West"],
        "rainfall_mm": [100, 120, 140],
        "fertilizer_kg": [80, 90, 100],
        "sowing_delay_days": [2, 3, 4],
        "irrigation_count": [1, 2, 3],
        "soil_ph": [6.5, 7.0, 6.8],
        "farm_acres": [2, 3, 4],
        "month": [1, 2, 3]
    })

    preprocessor = create_preprocessor()
    encoded = preprocessor.fit_transform(data)

    assert encoded.shape == (3, 13)


def test_preprocessor_handles_unknown_categories():
    import pandas as pd
    from mp254.preprocessing import create_preprocessor

    train = pd.DataFrame({
        "seed_variety": ["PBW-343", "DBW-187"],
        "tehsil": ["Tehsil North", "Tehsil South"],
        "rainfall_mm": [100, 120],
        "fertilizer_kg": [80, 90],
        "sowing_delay_days": [2, 3],
        "irrigation_count": [1, 2],
        "soil_ph": [6.5, 7.0],
        "farm_acres": [2, 3],
        "month": [1, 2]
    })

    test = train.iloc[[0]].copy()
    test["seed_variety"] = "NEW-VARIETY"

    preprocessor = create_preprocessor()
    preprocessor.fit(train)
    encoded = preprocessor.transform(test)

    assert encoded.shape == (1, 11)  # 2 original + 9 one-hot encoded features