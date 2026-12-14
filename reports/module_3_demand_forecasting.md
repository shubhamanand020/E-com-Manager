# Module 3: Demand Forecasting

## Purpose
Predict future store-product demand from historical daily sales data.

## Algorithm
Random Forest Regressor.

## Inputs
- Previous 1-, 7-, 14-, and 28-day sales
- 7-day and 28-day rolling sales averages
- Inventory level
- Price
- Discount percentage
- Holiday/promotion flag
- Day of week
- Month

## Target
`Units_Sold` aggregated by `Date`, `Store_ID`, and `Product_ID`.

## Training strategy
- Chronological training period and final 30-day test period
- No random train-test split
- Lag and rolling values use only previous observations
- No `Sales_Revenue`, `Profit`, future actual sales, or unverified source forecast fields are used as predictors

## Outputs
- 1-day predicted store-product demand
- 7-day predicted demand
- Historical model metrics
- Baseline comparison

## Evaluation metrics
- MAE
- RMSE
- R2
- WAPE
- sMAPE

## Limitations
- The model does not provide uncertainty intervals
- 7-day output is a transparent daily-demand extrapolation, not a recursively modeled seven-day causal forecast
- The source `Demand_Forecast_Source` field is excluded because its construction is not documented
- Future planned discounts and promotions should only be added if known at the forecast origin
