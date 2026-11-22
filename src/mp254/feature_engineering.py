
import pandas as pd


def engineer_features(df):
    data = df.copy()

    data["date"] = pd.to_datetime(data["date"])
    data["month"] = data["date"].dt.month

    data = data.drop(columns=["record_id", "date"])

    return data
