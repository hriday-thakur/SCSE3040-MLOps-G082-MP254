
from sklearn.model_selection import train_test_split


def split_data(x, y, test_size=0.20, validation_size=0.25, random_seed=42):
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_seed
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=validation_size,
        random_state=random_seed
    )

    return x_train, x_val, x_test, y_train, y_val, y_test
