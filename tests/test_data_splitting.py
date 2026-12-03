
import pandas as pd

from mp254.data_splitting import split_data


def test_split_data_sizes():
    x = pd.DataFrame({"feature": range(1000)})
    y = pd.Series(range(1000))

    x_train, x_val, x_test, y_train, y_val, y_test = split_data(x, y)

    assert len(x_train) == 600
    assert len(x_val) == 200
    assert len(x_test) == 200
    assert len(y_train) == 600
    assert len(y_val) == 200
    assert len(y_test) == 200


def test_split_data_reproducibility():
    x = pd.DataFrame({"feature": range(100)})
    y = pd.Series(range(100))

    first = split_data(x, y)
    second = split_data(x, y)

    for first_part, second_part in zip(first, second):
        assert first_part.equals(second_part)
def test_split_data_different_seed():
    x = pd.DataFrame({"feature": range(100)})
    y = pd.Series(range(100))

    first = split_data(x, y, random_seed=42)
    second = split_data(x, y, random_seed=7)

    assert not first[0].equals(second[0])


def test_split_data_no_overlap():
    x = pd.DataFrame({"record_id": range(100)})
    y = pd.Series(range(100))

    x_train, x_val, x_test, _, _, _ = split_data(x, y)

    train_ids = set(x_train["record_id"])
    val_ids = set(x_val["record_id"])
    test_ids = set(x_test["record_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)