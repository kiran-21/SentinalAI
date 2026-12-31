import pandas as pd
import numpy as np

from sentinel_ai.features import build_historical_features


def test_historical_average():
    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 11:00"
        ]),
        "From Bank": [10, 10, 10],
        "Account": ["A100", "A100", "A100"],
        "Payment Currency": ["US Dollar", "US Dollar", "US Dollar"],
        "Amount Paid": [100, 200, 1000]
    })

    result = build_historical_features(df)

    assert pd.isna(result.loc[0, "historical_average_amount"])
    assert result.loc[1, "historical_average_amount"] == 100
    assert result.loc[2, "historical_average_amount"] == 150
    assert result.loc[2, "amount_ratio"] == 1000 / 150


def test_same_timestamp_no_leakage():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 10:00",
            "2022-09-01 11:00"
        ]),
        "From Bank": [10, 10, 10, 10],
        "Account": ["A100", "A100", "A100", "A100"],
        "Payment Currency": ["US Dollar", "US Dollar", "US Dollar","US Dollar"],
        "Amount Paid": [100, 200, 300, 1000]
    })

    result = build_historical_features(df)

    # Both 10:00 transactions should only see the 09:00 transaction
    assert result.loc[1, "historical_average_amount"] == 100
    assert result.loc[2, "historical_average_amount"] == 100

    # At 11:00, all three earlier transactions are available
    assert result.loc[3, "historical_average_amount"] == 200

    # Verify the amount ratios
    assert result.loc[1, "amount_ratio"] == 2
    assert result.loc[2, "amount_ratio"] == 3
    assert result.loc[3, "amount_ratio"] == 5


def test_bank_account_isolation():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 10:00"
        ]),
        "From Bank": [10, 20, 10, 20],
        "Account": ["A100", "A100", "A100", "A100"],
        "Payment Currency": ["US Dollar", "US Dollar", "US Dollar","US Dollar"],
        "Amount Paid": [100, 900, 200, 1800]
    })

    result = build_historical_features(df)

    # Bank 10 should use only its own history
    assert result.loc[2, "historical_average_amount"] == 100
    assert result.loc[2, "amount_ratio"] == 2

    # Bank 20 should use only its own history
    assert result.loc[3, "historical_average_amount"] == 900
    assert result.loc[3, "amount_ratio"] == 2


def test_currency_isolation():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 11:00"
        ]),
        "From Bank": [10, 10, 10],
        "Account": ["A100", "A100", "A100"],
        "Payment Currency": ["US Dollar", "Euro", "US Dollar"],
        "Amount Paid": [100, 200, 300]
    })

    result = build_historical_features(df)

    assert pd.isna(result.loc[0, "historical_average_amount"])
    assert pd.isna(result.loc[1, "historical_average_amount"])

    assert result.loc[2, "historical_average_amount"] == 100
    assert result.loc[2, "amount_ratio"] == 3


def test_has_history():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 11:00"
        ]),
        "From Bank": [10, 10, 10],
        "Account": ["A100", "A100", "A100"],
        "Payment Currency": ["US Dollar", "Euro", "US Dollar"],
        "Amount Paid": [100, 200, 300]
    })

    result = build_historical_features(df)

    assert result["has_history"].tolist() == [0, 0, 1]


def test_log_amount_ratio():
    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 11:00"
        ]),
        "From Bank": [10, 10, 10],
        "Account": ["A100", "A100", "A100"],
        "Payment Currency": ["US Dollar"] * 3,
        "Amount Paid": [100, 200, 1000]
    })

    result = build_historical_features(df)

    assert pd.isna(result.loc[0, "log_amount_ratio"])

    assert np.isclose(
        result.loc[1, "log_amount_ratio"],
        np.log1p(2)
    )

    assert np.isclose(
        result.loc[2, "log_amount_ratio"],
        np.log1p(1000 / 150)
    )

def test_transaction_velocity_60min():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:20",
            "2022-09-01 09:40",
            "2022-09-01 10:00",
            "2022-09-01 10:00",
            "2022-09-01 10:30"
        ]),
        "From Bank": [10] * 6,
        "Account": ["A100"] * 6,
        "Payment Currency": ["US Dollar"] * 6,
        "Amount Paid": [100, 200, 300, 400, 500, 600]
    })

    result = build_historical_features(df)

    expected_counts = [0, 1, 2, 3, 3, 3]

    assert result["txn_count_prev_60min"].tolist() == expected_counts

def test_transaction_velocity_boundary():
    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:30",
            "2022-09-01 10:00",
            "2022-09-01 10:01"
        ]),
        "From Bank": [10] * 4,
        "Account": ["A100"] * 4,
        "Payment Currency": ["US Dollar"] * 4,
        "Amount Paid": [100, 200, 300, 400]
    })

    result = build_historical_features(df)

    assert result["txn_count_prev_60min"].tolist() == [0, 1, 2, 2]

def test_transaction_velocity_isolation():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:10",
            "2022-09-01 09:20",
            "2022-09-01 09:30",
            "2022-09-01 09:40"
        ]),
        "From Bank": [10, 20, 10, 10, 20],
        "Account": ["A100", "A100", "A200", "A100", "A100"],
        "Payment Currency": ["US Dollar"] * 5,
        "Amount Paid": [100, 200, 300, 400, 500]
    })

    result = build_historical_features(df)

    expected_counts = [0, 0, 0, 1, 1]

    assert result["txn_count_prev_60min"].tolist() == expected_counts


def test_historical_txn_count():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:10",
            "2022-09-01 09:20",
            "2022-09-01 09:20",
            "2022-09-01 09:30"
        ]),
        "From Bank": [10] * 5,
        "Account": ["A100"] * 5,
        "Payment Currency": [
            "US Dollar",
            "Euro",
            "US Dollar",
            "Euro",
            "US Dollar"
        ],
        "Amount Paid": [100, 200, 300, 400, 500]
    })

    result = build_historical_features(df)

    expected_counts = [0, 1, 2, 2, 4]

    assert result["historical_txn_count"].tolist() == expected_counts

def test_historical_currency_txn_count():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:10",
            "2022-09-01 09:20",
            "2022-09-01 09:20",
            "2022-09-01 09:30"
        ]),
        "From Bank": [10] * 5,
        "Account": ["A100"] * 5,
        "Payment Currency": [
            "US Dollar",
            "Euro",
            "US Dollar",
            "Euro",
            "US Dollar"
        ],
        "Amount Paid": [100, 200, 300, 400, 500]
    })

    result = build_historical_features(df)

    expected_counts = [0, 0, 1, 1, 2]

    assert result["historical_currency_txn_count"].tolist() == expected_counts

def test_historical_count_isolation():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:10",
            "2022-09-01 09:20",
            "2022-09-01 09:30",
            "2022-09-01 09:30",
            "2022-09-01 09:40",
            "2022-09-01 09:50"
        ]),
        "From Bank": [10, 20, 10, 10, 10, 10, 20],
        "Account": [
            "A100", "A100", "A200", "A100",
            "A100", "A100", "A100"
        ],
        "Payment Currency": [
            "US Dollar", "US Dollar", "US Dollar",
            "US Dollar", "US Dollar", "Euro",
            "US Dollar"
        ],
        "Amount Paid": [100, 200, 300, 400, 500, 600, 700]
    })

    result = build_historical_features(df)

    assert result["historical_txn_count"].tolist() == [
        0, 0, 0, 1, 1, 3, 1
    ]

    assert result["historical_currency_txn_count"].tolist() == [
        0, 0, 0, 1, 1, 0, 1
    ]

def test_time_since_last_txn():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 09:05",
            "2022-09-01 09:10",
            "2022-09-01 09:12",
            "2022-09-01 09:12",
            "2022-09-01 09:20",
            "2022-09-01 09:45",
            "2022-09-01 10:00"
        ]),
        "From Bank": [10, 20, 10, 10, 10, 10, 10, 20],
        "Account": [
            "A100", "A100", "A100", "A100",
            "A100", "A200", "A100", "A100"
        ],
        "Payment Currency": [
            "US Dollar", "US Dollar", "Euro",
            "US Dollar", "Euro", "US Dollar",
            "US Dollar", "US Dollar"
        ],
        "Amount Paid": [100, 200, 300, 400, 500, 600, 700, 800]
    })

    result = build_historical_features(df)

def test_transaction_velocity_24h():

    df = pd.DataFrame({
        "Timestamp": pd.to_datetime([
            "2022-09-01 09:00",
            "2022-09-01 10:00",
            "2022-09-01 15:00",
            "2022-09-02 09:00",
            "2022-09-02 09:00",
            "2022-09-02 09:01",
            "2022-09-02 10:01"
        ]),
        "From Bank": [10] * 7,
        "Account": ["A100"] * 7,
        "Payment Currency": [
            "US Dollar",
            "Euro",
            "US Dollar",
            "US Dollar",
            "Euro",
            "US Dollar",
            "US Dollar"
        ],
        "Amount Paid": [100, 200, 300, 400, 500, 600, 700]
    })

    result = build_historical_features(df)

    expected_counts = [0, 1, 2, 3, 3, 4, 4]

    assert result["txn_count_prev_24h"].tolist() == expected_counts