"""Explainable inventory planning using snapshots and explicit lead-time assumptions."""
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_LEAD_TIME_DAYS,
    INVENTORY_DEMAND_WINDOW_DAYS,
    INVENTORY_HIGH_COVER_DAYS,
    INVENTORY_LOW_COVER_DAYS,
    INVENTORY_SERVICE_LEVEL_Z,
    INVENTORY_VOLATILITY_WINDOW_DAYS,
    LEAD_TIME_DAYS,
)

KEYS = ["Store_ID", "Product_ID"]
REQUIRED_COLUMNS = {
    "Date", "Store_ID", "Product_ID", "Category", "Region",
    "Inventory_Level", "Units_Sold",
}


def stock_cover(available_stock, avg_daily_demand):
    demand = np.asarray(avg_daily_demand, dtype=float)
    stock = np.asarray(available_stock, dtype=float)
    return np.divide(stock, demand, out=np.full(np.broadcast(stock, demand).shape, np.nan),
                     where=demand > 0)


def safety_stock(demand_std, lead_time_days, z=INVENTORY_SERVICE_LEVEL_Z):
    return z * demand_std * np.sqrt(lead_time_days)


def reorder_point(avg_daily_demand, lead_time_days, safety):
    return avg_daily_demand * lead_time_days + safety


def run_inventory(df: pd.DataFrame, as_of=None, lead_time_overrides=None):
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Inventory data is missing columns: {sorted(missing)}")
    if df.empty:
        return pd.DataFrame(columns=[
            *KEYS, "Category", "Region", "Current_Stock", "Avg_Daily_Demand",
            "Weekly_Demand", "Lead_Time_Days", "Safety_Stock", "Reorder_Point",
            "Stock_Cover_Days", "Reorder_Needed", "Inventory_Status", "Suggested_Action",
        ])
    history = df.copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="coerce")
    history["Units_Sold"] = pd.to_numeric(history["Units_Sold"], errors="coerce")
    history["Inventory_Level"] = pd.to_numeric(history["Inventory_Level"], errors="coerce")
    history = history.dropna(subset=["Date", "Units_Sold", "Inventory_Level", *KEYS])
    if history.empty:
        raise ValueError("No valid dated inventory observations are available.")
    cutoff = pd.Timestamp(as_of) if as_of is not None else history["Date"].max()
    history = history[history["Date"] <= cutoff].sort_values([*KEYS, "Date"])
    if history.empty:
        raise ValueError("No inventory observations exist on or before the requested date.")

    last = history.groupby(KEYS, sort=False).tail(1).set_index(KEYS)
    recent_start = cutoff.normalize() - pd.Timedelta(days=INVENTORY_DEMAND_WINDOW_DAYS - 1)
    volatility_start = cutoff.normalize() - pd.Timedelta(days=INVENTORY_VOLATILITY_WINDOW_DAYS - 1)
    recent = history[history["Date"] >= recent_start]
    volatile = history[history["Date"] >= volatility_start]
    mean_demand = recent.groupby(KEYS)["Units_Sold"].mean().reindex(last.index).fillna(0)
    demand_std = volatile.groupby(KEYS)["Units_Sold"].std().reindex(last.index).fillna(0)
    out = pd.DataFrame(index=last.index)
    out["Category"] = last["Category"]
    out["Region"] = last["Region"]
    out["Current_Stock"] = last["Inventory_Level"]
    out["Avg_Daily_Demand"] = mean_demand
    out["Demand_Std"] = demand_std
    out["Weekly_Demand"] = out["Avg_Daily_Demand"] * 7
    lead_times = lead_time_overrides or {}
    out["Lead_Time_Days"] = out["Category"].map({**LEAD_TIME_DAYS, **lead_times}).fillna(DEFAULT_LEAD_TIME_DAYS)
    out["Safety_Stock"] = safety_stock(out["Demand_Std"], out["Lead_Time_Days"])
    out["Reorder_Point"] = reorder_point(out["Avg_Daily_Demand"], out["Lead_Time_Days"], out["Safety_Stock"])
    out["Stock_Cover_Days"] = stock_cover(out["Current_Stock"], out["Avg_Daily_Demand"])
    out["Reorder_Needed"] = out["Current_Stock"] <= out["Reorder_Point"]

    out["Inventory_Status"] = np.select(
        [
            out["Avg_Daily_Demand"] <= 0,
            out["Stock_Cover_Days"] < INVENTORY_LOW_COVER_DAYS,
            out["Stock_Cover_Days"] > INVENTORY_HIGH_COVER_DAYS,
        ],
        ["No recent demand", "Stockout risk", "Overstock"],
        default="Healthy",
    )
    out["Suggested_Action"] = np.select(
        [
            out["Inventory_Status"] == "Stockout risk",
            out["Inventory_Status"] == "Overstock",
            out["Reorder_Needed"],
        ],
        [
            "Replenish before promoting",
            "Review promotion to clear stock",
            "Reorder soon",
        ],
        default="No action",
    )
    out["Lead_Time_Assumption"] = "Category estimate; verify with supplier"
    out["Inventory_Semantics"] = "Source snapshot; opening/closing/current meaning unverified"
    return out.round(2).reset_index()
