import numpy as np
import pandas as pd

from src.data.validation import validate_retail_data
from src.engine.promotion_recommender import recommend
from src.models.demand_forecasting import metrics
from src.models.customer_intelligence import build_rfm, generate_synthetic_transactions, fit_customer_segments
from src.models.inventory_intelligence import run_inventory, safety_stock, reorder_point, stock_cover


def test_validation_empty_required_columns():
    result = validate_retail_data(pd.DataFrame({"Units_Sold": [1]}))
    assert "Date" in result["missing_required_columns"]
    assert result["duplicate_rows"] == 0


def test_negative_and_discount_validation():
    df = pd.DataFrame({
        "Date": ["2024-01-01"], "Store_ID": ["S1"], "Product_ID": ["P1"],
        "Units_Sold": [-1], "Inventory_Level": [-2], "Price": [-1],
        "Discount_Pct": [101], "Unit_Cost_Assumed": [-1], "Net_Price": [0],
    })
    result = validate_retail_data(df)
    assert result["numeric_issues"]["negative_units_sold"] == 1
    assert result["numeric_issues"]["discount_out_of_range"] == 1


def test_profit_constraint_rejects_loss_leader_without_authorization():
    result = recommend({"Price": 10, "Unit_Cost_Assumed": 12,
                        "Inventory_Level": 100, "Projected_Daily_Demand": 10,
                        "Target_Segment": "Test"}, minimum_margin=5)
    assert result["recommended"] is False
    assert "cost-floor" in result["reason"]


def test_forecast_metrics_are_finite():
    values = metrics([10, 20, 30], [9, 22, 28])
    assert all(value == value for value in values.values())


def test_synthetic_customer_rfm_excludes_future_transactions():
    transactions = pd.DataFrame({
        "customer_id": ["C1", "C1", "C2"],
        "purchase_date": ["2024-01-01", "2024-02-01", "2024-03-01"],
        "amount": [10, 20, 999],
    })
    rfm = build_rfm(transactions, "2024-02-02")
    assert rfm.loc["C1", "frequency"] == 2
    assert rfm.loc["C1", "monetary"] == 30
    assert "C2" not in rfm.index


def test_customer_demo_profiles_are_explicitly_labeled():
    transactions, _ = generate_synthetic_transactions("2024-01-01", n_customers=30, seed=2)
    profiles, summary, scores, model = fit_customer_segments(
        transactions, "2024-01-01", cluster_candidates=[2, 3]
    )
    assert len(profiles) == 30
    assert profiles["data_label"].str.contains("SYNTHETIC DEMO").all()
    assert model["data_label"].startswith("SYNTHETIC DEMO")
    assert not summary.empty
    assert scores


def test_inventory_planner_uses_lead_time_and_cutoff():
    dates = pd.date_range("2024-01-01", periods=10)
    frame = pd.DataFrame({
        "Date": dates,
        "Store_ID": "S1",
        "Product_ID": "P1",
        "Category": "Groceries",
        "Region": "North",
        "Inventory_Level": [5] * 10,
        "Units_Sold": [5] * 9 + [100],
    })
    result = run_inventory(frame, as_of="2024-01-09")
    row = result.iloc[0]
    assert row["Avg_Daily_Demand"] == 5
    assert row["Current_Stock"] == 5
    assert row["Lead_Time_Days"] == 1
    assert row["Inventory_Status"] == "Stockout risk"
    assert row["Reorder_Needed"]
    assert np.isclose(safety_stock(2, 4), 1.65 * 2 * np.sqrt(4))
    assert reorder_point(10, 2, 5) == 25
    assert float(stock_cover(100, 10)) == 10


def test_inventory_zero_demand_and_empty_dataset():
    frame = pd.DataFrame({
        "Date": ["2024-01-01"], "Store_ID": ["S1"], "Product_ID": ["P1"],
        "Category": ["Unknown"], "Region": ["North"], "Inventory_Level": [20],
        "Units_Sold": [0],
    })
    result = run_inventory(frame)
    assert result.iloc[0]["Inventory_Status"] == "No recent demand"
    assert pd.isna(result.iloc[0]["Stock_Cover_Days"])
    assert run_inventory(frame.iloc[0:0]).empty
