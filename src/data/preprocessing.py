import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["Month"] = out["Date"].dt.month
    out["Quarter"] = out["Date"].dt.quarter
    out["Day_of_Week"] = out["Date"].dt.dayofweek
    out["Weekend"] = (out["Day_of_Week"] >= 5).astype(int)
    out = out.dropna(subset=["Date", "Store_ID", "Product_ID", "Units_Sold"])
    numeric = out.select_dtypes(include="number").columns
    out[numeric] = out[numeric].fillna(0)
    return out
