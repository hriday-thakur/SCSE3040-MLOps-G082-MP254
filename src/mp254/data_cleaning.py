
import pandas as pd

CANONICAL_VARIETIES = {
    "PBW-343": "PBW-343",
    "PBW.": "PBW-343",
    "DBW-187": "DBW-187",
    "DBW.": "DBW-187",
    "HD-2967": "HD-2967",
    "HD-.": "HD-2967"
}

def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)

def correct_fertilizer_units(df):
    data = df.copy()
    mask = data["tehsil"].eq("Tehsil West")
    data.loc[mask, "fertilizer_kg"] = data.loc[mask, "fertilizer_kg"] / 1000
    return data

def normalize_seed_variety(df):
    data = df.copy()
    data["seed_variety"] = (
        data["seed_variety"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace({
            "PBW.": "PBW-343",
            "PBW-343": "PBW-343",
            "DBW.": "DBW-187",
            "DBW-187": "DBW-187",
            "HD-.": "HD-2967",
            "HD-2967": "HD-2967"
        })
    )
    return data

def clean_training_data(df):
    data = remove_duplicates(df)
    data = correct_fertilizer_units(data)
    data = normalize_seed_variety(data)
    return data

def separate_features_target(df, target_column="yield_qtl_per_acre"):
    data = df.copy()
    leakage_column = "yield_from_mandi_receipt"

    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' is missing")

    y = data[target_column].copy()
    x = data.drop(columns=[target_column, leakage_column], errors="ignore")

    return x, y
