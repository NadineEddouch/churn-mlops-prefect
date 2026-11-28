"""Tests unitaires de model_pipeline."""

import pandas as pd

from model_pipeline import prepare_data, train_model


def _make_csv(path):
    n = 20
    df = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(100, 100 + n),
            "Surname": ["Test"] * n,
            "CreditScore": [600 + i for i in range(n)],
            "Geography": ["France"] * n,
            "Gender": ["Male", "Female"] * (n // 2),
            "Age": [30 + i for i in range(n)],
            "Tenure": [i % 10 for i in range(n)],
            "Balance": [1000.0 * i for i in range(n)],
            "NumOfProducts": [1 + i % 3 for i in range(n)],
            "HasCrCard": [i % 2 for i in range(n)],
            "IsActiveMember": [(i + 1) % 2 for i in range(n)],
            "EstimatedSalary": [50000.0 + i for i in range(n)],
            "Exited": [0, 1] * (n // 2),
        }
    )
    df.to_csv(path, index=False)


def test_prepare_data_split(tmp_path):
    csv = tmp_path / "data.csv"
    _make_csv(csv)
    x_train, x_test, y_train, y_test = prepare_data(str(csv))
    assert len(x_train) == 16
    assert len(x_test) == 4
    assert "Exited" not in x_train.columns


def test_train_model_predicts(tmp_path):
    csv = tmp_path / "data.csv"
    _make_csv(csv)
    x_train, x_test, y_train, _ = prepare_data(str(csv))
    model = train_model(x_train, y_train, n_estimators=5)
    assert len(model.predict(x_test)) == len(x_test)
