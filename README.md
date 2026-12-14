# AI-Driven Promotion and Inventory Alignment Planner

A decision-support prototype for retail demand forecasting, inventory analysis, and promotion scenario planning. It does not automatically distribute discounts or execute approved campaigns.

## Dataset and scope

The workspace dataset is `unified_retail_dataset.csv` (73,100 rows, 33 columns; 2022-01-01 through 2024-01-01). It contains daily store-product sales and inventory snapshots. Its provenance and inventory semantics are unverified. It has no customer ID, order ID, or campaign outcome data, so customer-level RFM segmentation, basket association analysis, and causal promotion uplift are unsupported. The dataset is intentionally excluded from Git; supply it locally at the project root before training.

## Features

- Customer Intelligence: RFM feature generation and K-Means clustering on explicitly synthetic demo purchases. These profiles are not actual customer observations.
- Inventory Intelligence: stock cover, demand variability, safety stock, reorder point, stock-risk status, and suggested actions.
- Chronological demand forecasting with Random Forest and naive baselines.
- Inventory snapshot analysis and transparent, rule-based promotion scenarios.
- FastAPI endpoints and a Streamlit dashboard.
- SQLite campaign storage for local development.
- Data quality and model evaluation reports.

Generated models, processed data, SQLite databases, and the source dataset are excluded by `.gitignore`. Run training locally to generate model/data artifacts.

## Setup

Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the dataset at `unified_retail_dataset.csv`, then run:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m pytest -q
```

Training writes processed data under `data/processed/`, model artifacts under `models/`, and reports under `reports/`. It also creates 3,000 synthetic demo customers to exercise Module 1; the source retail dataset does not contain customer-level records.

## Run the application

Run training first. The API and dashboard consume its generated artifacts.

```powershell
.\.venv\Scripts\python.exe run.py
```

The API is available at `http://127.0.0.1:8000`; interactive OpenAPI docs are at `/docs`.

In another terminal:

```powershell
.\.venv\Scripts\streamlit.exe run app\Home.py
```

## API

Implemented routes include:

- `GET /api/health`
- `GET /api/dashboard/summary`
- `GET /api/customers/segments`
- `GET /api/inventory/overview`
- `GET /api/inventory/risks`
- `GET /api/forecast?horizon=1` (or `7`)
- `GET /api/promotions/recommendations`
- `POST /api/promotions/simulate`
- `POST /api/campaigns`
- `GET /api/campaigns`
- `PATCH /api/campaigns/{campaign_id}/status`
- `GET /api/models/metrics`

Campaign status approval is a planning record only and does not indicate campaign execution.

## Model evaluation and limitations

The demand model uses previous sales lags and rolling features, with a chronological final 30-day test period. Current evaluation metrics and baseline comparison are generated in `reports/model_evaluation_report.md`. No uncertainty intervals are calculated. The 7-day output extrapolates the latest daily prediction and is not a recursive seven-day forecast. Promotion scenarios use constraints and do not estimate causal sales uplift or ROI. See `reports/` for the data-quality audit, methodology, and module documentation.

## Modules 1–3 and data integrity

1. **Customer Intelligence:** The archived implementation's synthetic transaction generator is retained to demonstrate RFM and K-Means end-to-end. Every generated row and segment response is labeled synthetic; do not use it as evidence of actual customer behavior. Replace the generator with approved customer transaction data before business decisions.
2. **Inventory Intelligence:** Stock cover, category-level assumed lead times, safety stock (`z=1.65`), and reorder points are computed from historical daily sales. Lead times and thresholds are planning assumptions, not supplier facts. `Inventory_Level` is treated as a snapshot; its precise opening/closing/current meaning is not known.
3. **Demand Forecasting:** Random Forest with lag/rolling features and chronological holdout evaluation. Its 7-day output is the latest daily prediction multiplied by seven, not a recursively simulated daily forecast.

Detailed notes are in `reports/module_1_customer_intelligence.md`, `reports/module_2_inventory_intelligence.md`, and `reports/module_3_demand_forecasting.md`.
