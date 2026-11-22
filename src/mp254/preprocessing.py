
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from mp254.data_cleaning import (
    clean_training_data,
    separate_features_target,
    normalize_seed_variety
)

from mp254.feature_engineering import engineer_features


def prepare_training_data(df):
    data = clean_training_data(df)

    x, y = separate_features_target(data)

    x = engineer_features(x)

    return x, y


def prepare_holdout_data(df):
    record_ids = df["record_id"].copy()

    data = normalize_seed_variety(df)

    x = engineer_features(data)

    return record_ids, x

def create_preprocessor():
    categorical_columns = ["seed_variety", "tehsil"]

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ],
        remainder="passthrough"
    )