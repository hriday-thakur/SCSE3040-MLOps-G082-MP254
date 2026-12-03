
import pandas as pd


TARGET_COLUMN = "yield_qtl_per_acre"
LEAKAGE_COLUMN = "yield_from_mandi_receipt"

# Broad domain limits used to catch impossible values. These are validation
# checks, not agronomic recommendations or cleaning rules.
NON_NEGATIVE_COLUMNS = (
    "rainfall_mm",
    "fertilizer_kg",
    "sowing_delay_days",
    "irrigation_count",
    "farm_acres",
    TARGET_COLUMN,
)

def check_missing_values(df):
    return df.isnull().sum().to_dict()

def check_duplicates(df):
    return int(df.duplicated().sum())


def check_numeric_values(df):
    """Report non-finite and broadly invalid numeric measurements.

    Only columns present in the frame are checked. Fertilizer values are
    checked for impossible negative/non-finite values; unit consistency is
    handled separately by the existing unit-mixup check.
    """
    findings = {}
    for column in df.select_dtypes(include="number").columns:
        values = df[column]
        non_finite = int(
            (values.isna() | values.isin([float("inf"), float("-inf")])).sum()
        )
        invalid = {"non_finite": non_finite}
        if column in NON_NEGATIVE_COLUMNS:
            invalid["negative"] = int((values < 0).sum())
        if column == "soil_ph":
            invalid["outside_ph_scale_0_to_14"] = int(((values < 0) | (values > 14)).sum())
        if any(invalid.values()):
            findings[column] = invalid
    return findings


def check_target_values(df, target_column=TARGET_COLUMN, suspicious_upper=50):
    """Validate target availability and report invalid and suspicious values."""
    if target_column not in df.columns:
        raise ValueError(f"Required target column '{target_column}' is missing")
    values = pd.to_numeric(df[target_column], errors="coerce")
    non_numeric = int((values.isna() & df[target_column].notna()).sum())
    missing = int(df[target_column].isna().sum())
    invalid = int((values < 0).sum()) + non_numeric + missing
    suspicious = int((values > suspicious_upper).sum())
    return {
        "column": target_column,
        "missing_or_non_numeric": invalid,
        "negative": int((values < 0).sum()),
        "above_suspicious_upper": suspicious,
        "suspicious_upper": suspicious_upper,
    }


def check_feature_columns(columns, leakage_column=LEAKAGE_COLUMN):
    """Raise a clear error if a model feature list contains the leakage field."""
    if leakage_column in columns:
        raise ValueError(
            f"Leakage column '{leakage_column}' must be excluded from model features"
        )
    return True


def validate_dataset(df, target_column=TARGET_COLUMN):
    """Run reusable structure and quality checks without modifying the data."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    target = check_target_values(df, target_column=target_column)
    return {
        "missing_values": check_missing_values(df),
        "duplicate_rows": check_duplicates(df),
        "numeric_issues": check_numeric_values(df),
        "target": target,
    }

def check_leakage(df, leakage_column):
    return leakage_column in df.columns

def check_sentinel_values(df):
    sentinels = [-999, -99, -1, 999, 9999, 99999]
    results = {}
    for col in df.select_dtypes(include="number").columns:
        count = int(df[col].isin(sentinels).sum())
        if count > 0:
            results[col] = count
    return results

def check_unit_mixup(df, column="fertilizer_kg", group_column="tehsil"):
    medians = df.groupby(group_column)[column].median()
    if len(medians) < 2:
        return {}
    reference = medians.drop("Tehsil West", errors="ignore").median()
    if pd.isna(reference) or reference == 0 or "Tehsil West" not in medians:
        return {}
    ratio = medians["Tehsil West"] / reference
    return {"group": "Tehsil West", "ratio": float(ratio)} if ratio > 100 else {}

def check_stuck_sensor(df, date_column="date", min_run=10):
    results = {}
    numeric_columns = df.select_dtypes(include="number").columns
    data = df.sort_values(date_column)
    for col in numeric_columns:
        if col == "yield_qtl_per_acre":
            continue
        groups = data[col].ne(data[col].shift()).cumsum()
        runs = data.groupby(groups).agg(
            value=(col, "first"),
            count=(col, "size"),
            start=(date_column, "first"),
            end=(date_column, "last")
        )
        long_runs = runs[runs["count"] >= min_run]
        if not long_runs.empty:
            results[col] = long_runs.to_dict("records")
    return results

def check_target_anomalies(df, target_column="yield_qtl_per_acre", upper_limit=50):
    if target_column not in df.columns:
        return None
    return int((df[target_column] > upper_limit).sum())



def check_spelling_variants(df, column="seed_variety"):
    canonical = ["PBW-343", "DBW-187", "HD-2967"]
    values = df[column].dropna().astype(str)
    counts = values.value_counts()

    variants = {
        "PBW.": "PBW-343",
        " PBW-343": "PBW-343",
        "Pbw-343": "PBW-343",
        "PBW-343 ": "PBW-343",
        "Dbw-187": "DBW-187",
        "DBW.": "DBW-187",
        "DBW-187 ": "DBW-187",
        " DBW-187": "DBW-187",
        " HD-2967": "HD-2967",
        "Hd-2967": "HD-2967",
        "HD-.": "HD-2967",
        "HD-2967 ": "HD-2967"
    }

    return {
        "canonical_levels": canonical,
        "variant_counts": {key: int(counts.get(key, 0)) for key in variants},
        "unexpected_levels": sorted(set(values.unique()) - set(canonical) - set(variants))
    }


def inspect_data_quality(df):
    return {
        "missing_values": check_missing_values(df),
        "duplicate_rows": check_duplicates(df),
        "leakage_column_present": check_leakage(df, "yield_from_mandi_receipt"),
        "sentinel_values": check_sentinel_values(df),
        "unit_mixup": check_unit_mixup(df),
        "stuck_sensors": check_stuck_sensor(df),
        "target_anomalies": check_target_anomalies(df),
        "spelling_variants": check_spelling_variants(df)
    }
