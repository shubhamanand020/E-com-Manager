import pandas as pd


def validate_retail_data(df: pd.DataFrame) -> dict:
    required = {"Date", "Store_ID", "Product_ID", "Units_Sold", "Inventory_Level",
                "Price", "Discount_Pct", "Unit_Cost_Assumed", "Net_Price"}
    missing_columns = sorted(required - set(df.columns))
    numeric_issues = {}
    if "Units_Sold" in df:
        numeric_issues["negative_units_sold"] = int((df["Units_Sold"] < 0).sum())
    if "Inventory_Level" in df:
        numeric_issues["negative_inventory"] = int((df["Inventory_Level"] < 0).sum())
    if "Price" in df:
        numeric_issues["negative_price"] = int((df["Price"] < 0).sum())
    if "Discount_Pct" in df:
        numeric_issues["discount_out_of_range"] = int(((df["Discount_Pct"] < 0) | (df["Discount_Pct"] > 100)).sum())
    if "Unit_Cost_Assumed" in df:
        numeric_issues["negative_cost"] = int((df["Unit_Cost_Assumed"] < 0).sum())
    net_mismatch = None
    if "Net_Price" in df and "Price" in df and "Discount_Pct" in df:
        expected = df["Price"] * (1 - df["Discount_Pct"] / 100)
        net_mismatch = int((expected - df["Net_Price"]).abs().gt(0.01).sum())
    return {
        "missing_required_columns": missing_columns,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": df.isna().sum().to_dict(),
        "numeric_issues": numeric_issues,
        "net_price_discrepancies": net_mismatch,
    }
