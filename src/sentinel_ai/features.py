# Reproduceable code ML pipeline
import pandas as pd
import numpy as np
def build_historical_features(df):

    #Timestamp level 
    minute_summary = (
        df.groupby(
            ["Timestamp", "From Bank" ,"Payment Currency", "Account"]
        )
        # Aggregate transactions by bank, account, currency, and timestamp.
        .agg(
            minute_total=("Amount Paid", "sum"), #The sum of all outgoing transaction amounts recorded at that timestamp.
            minute_count=("Amount Paid", "size") #The number of outgoing transactions recorded at that timestamp.
            # 
        )
        .reset_index()
    )

    #sorting the minute_Summary chronologically
    minute_summary = minute_summary.sort_values(["From Bank" , "Account","Payment Currency", "Timestamp"]) #payment currency is added to the grouping
    #Since there are accounts which use more than 1 payment currency to transfer money.

    #Historical total amount
    group_cols = ["From Bank","Account","Payment Currency"]
    first_timestamp = ( minute_summary.groupby(group_cols).cumcount() == 0 )
    minute_summary.loc[first_timestamp,["historical_total", "historical_count"]] = float("nan")
    
    
    minute_summary["historical_total"] = (minute_summary
                                          .groupby(group_cols)["minute_total"].cumsum() - minute_summary["minute_total"])

    minute_summary["historical_count"] = (
         minute_summary.groupby(group_cols)["minute_count"].cumsum() - minute_summary["minute_count"]
    )

    minute_summary["historical_average_amount"] = (
    minute_summary["historical_total"]
    / minute_summary["historical_count"]
    )

    df_features = pd.merge(
    df,
    minute_summary[
        [
            "From Bank",
            "Account",
            "Timestamp",
            "Payment Currency",
            "historical_average_amount"
        ]
    ],
    on=["From Bank", "Account","Payment Currency", "Timestamp"],
    how="left",
    validate="many_to_one"
    )

    df_features["amount_ratio"]= (
    df_features["Amount Paid"]
    / df_features["historical_average_amount"].replace(0, float("nan"))
    )
    # Compress extremely large ratios using a logarithmic transformation.
    # log1p(x) calculates log(1 + x), handling zero correctly.
    # Missing values remain NaN.
    df_features["log_amount_ratio"] = np.log1p(
        df_features["amount_ratio"])

    #creating a new columns "has history"
    #1 having historical feature
    #0 having no historical features
    df_features["has_history"] = (df_features["historical_average_amount"].notna().astype(int))


    #
    # Aggregate outgoing transactions at each timestamp.
    # All payment currencies are included.
    velocity_summary = (
        df.groupby(["From Bank", "Account", "Timestamp"])
            .agg(txn_count=("Amount Paid", "size")).reset_index())
    
    velocity_summary = velocity_summary.sort_values(
    ["From Bank", "Account", "Timestamp"])

    # Count transactions during the previous 60 minutes.
    # Exclude transactions at the current timestamp to prevent leakage.
    velocity_summary["txn_count_prev_60min"] = 0.0

    for _, group in velocity_summary.groupby(["From Bank", "Account"]):
        rolling_counts = (
        group.set_index("Timestamp")["txn_count"]
        .rolling("60min", closed="left")
        .sum()
        .fillna(0)
    )

    velocity_summary.loc[
        group.index, "txn_count_prev_60min"
    ] = rolling_counts.to_numpy()

    df_features = pd.merge(
    df_features,
    velocity_summary[
        ["From Bank", "Account", "Timestamp", "txn_count_prev_60min"]
    ],
    on=["From Bank", "Account", "Timestamp"],
    how="left",
    validate="many_to_one")

    return df_features
