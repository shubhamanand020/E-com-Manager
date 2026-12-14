import pandas as pd

from src.data.validation import validate_retail_data
from src.engine.promotion_recommender import recommend
from src.models.demand_forecasting import metrics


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
