# Data Quality Report

- Selected dataset: `unified_retail_dataset.csv`
- Records: **73,100**; columns: **33**
- Date range: **2022-01-01** to **2024-01-01**
- Stores: **5**; products: **20**
- Duplicate rows: **0**
- Missing values: **73026**
- Net-price discrepancies: **0**

## Key limitations
- No customer, order, or transaction identifiers are present.
- No timestamped customer purchase history or campaign outcomes are available.
- Association rules cannot be treated as within-basket relationships.
- Demand forecasting uses chronological historical daily store-product observations.
- `Est_Uplift_Pct`, `Projected_Daily_Demand`, and `Est_Profit_Projected` are existing source fields whose provenance is not supplied; they are not used as targets or predictors.
- Provenance is unverified; no claim is made that this is real customer behavior.