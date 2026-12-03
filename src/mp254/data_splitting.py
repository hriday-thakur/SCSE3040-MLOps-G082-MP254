from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split


def load_split_parameters():
    """Load split configuration from params.yaml."""
    params_path = Path(__file__).resolve().parents[2] / "params.yaml"

    with open(params_path, "r") as file:
        params = yaml.safe_load(file)

    return {
        "random_seed": params["random_seed"],
        "test_size": params["preprocessing"]["test_size"],
        "validation_size": params["preprocessing"]["validation_size"],
    }


def split_data(
    x,
    y,
    test_size=None,
    validation_size=None,
    random_seed=None,
):
    """
    Split data into train, validation and test sets.

    If parameters are not supplied, they are loaded from params.yaml.
    """

    if (
        test_size is None
        or validation_size is None
        or random_seed is None
    ):
        config = load_split_parameters()

        if test_size is None:
            test_size = config["test_size"]

        if validation_size is None:
            validation_size = config["validation_size"]

        if random_seed is None:
            random_seed = config["random_seed"]

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_seed,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=validation_size,
        random_state=random_seed,
    )

    return (
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
    )
