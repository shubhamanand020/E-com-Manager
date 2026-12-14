import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def prepare_series(df: pd.DataFrame) -> pd.DataFrame:
    series = df.groupby(["Date", "Store_ID", "Product_ID"], as_index=False).agg(
        Units_Sold=("Units_Sold", "sum"),
        Inventory_Level=("Inventory_Level", "mean"),
        Price=("Price", "mean"),
        Discount_Pct=("Discount_Pct", "mean"),
        Holiday_Promo_Flag=("Holiday_Promo_Flag", "max"),
        Category=("Category", "first"),
        Region=("Region", "first"),
    )
    series = series.sort_values(["Store_ID", "Product_ID", "Date"])
    group = series.groupby(["Store_ID", "Product_ID"], sort=False)
    for lag in (1, 7, 14, 28):
        series[f"lag_{lag}"] = group["Units_Sold"].shift(lag)
    series["ma_7"] = group["Units_Sold"].shift(1).groupby(
        [series["Store_ID"], series["Product_ID"]], sort=False
    ).transform(lambda s: s.rolling(7, min_periods=1).mean())
    series["ma_28"] = group["Units_Sold"].shift(1).groupby(
        [series["Store_ID"], series["Product_ID"]], sort=False
    ).transform(lambda s: s.rolling(28, min_periods=1).mean())
    series["Day_of_Week"] = series["Date"].dt.dayofweek
    series["Month"] = series["Date"].dt.month
    series["lag_1"] = series["lag_1"].fillna(series["Units_Sold"])
    for c in ("lag_7", "lag_14", "lag_28", "ma_7", "ma_28"):
        series[c] = series[c].fillna(series["Units_Sold"])
    return series


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    wape = float(np.abs(y_true - y_pred).sum() / max(np.abs(y_true).sum(), 1e-9))
    smape = float(np.mean(2 * np.abs(y_pred - y_true) / np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-9)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "WAPE": wape, "sMAPE": smape}
