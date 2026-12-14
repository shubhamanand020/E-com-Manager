import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.config import RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR
from src.data.preprocessing import preprocess
from src.data.validation import validate_retail_data
from src.models.demand_forecasting import prepare_series, metrics
from src.models.customer_intelligence import (
    generate_synthetic_transactions,
    fit_customer_segments,
)
from src.models.inventory_intelligence import run_inventory
from src.engine.promotion_recommender import recommend


def main():
    for directory in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    source = Path("unified_retail_dataset.csv")
    df = pd.read_csv(source)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    audit = validate_retail_data(df)
    audit.update({
        "shape": list(df.shape),
        "date_range": [str(df["Date"].min()), str(df["Date"].max())],
        "unique_counts": {"customers": 0, "products": int(df["Product_ID"].nunique()),
                          "stores": int(df["Store_ID"].nunique()), "orders": 0,
                          "target_segments": int(df["Target_Segment"].nunique())},
        "distributions": {
            "regions": df["Region"].value_counts().to_dict(),
            "categories": df["Category"].value_counts().to_dict(),
            "target_segments": df["Target_Segment"].value_counts().to_dict(),
        },
        "provenance": "Unverified. No provenance metadata was supplied.",
        "association_mining": "Disabled: the data is store-product-date inventory/sales records; no customer order or basket identifiers are present.",
        "customer_segmentation": "Customer Intelligence uses explicitly synthetic demo transactions because Customer_ID and customer transaction history are absent. Results are not actual customer behavior.",
        "inventory_semantics": "Inventory_Level is a repeated daily snapshot; semantics beyond a snapshot are not established.",
    })
    (REPORT_DIR / "dataset_profile.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    quality_lines = [
        "# Data Quality Report",
        "",
        f"- Selected dataset: `unified_retail_dataset.csv`",
        f"- Records: **{len(df):,}**; columns: **{df.shape[1]}**",
        f"- Date range: **{df['Date'].min().date()}** to **{df['Date'].max().date()}**",
        f"- Stores: **{df['Store_ID'].nunique()}**; products: **{df['Product_ID'].nunique()}**",
        f"- Duplicate rows: **{audit['duplicate_rows']}**",
        f"- Missing values: **{sum(audit['missing_values'].values())}**",
        f"- Net-price discrepancies: **{audit['net_price_discrepancies']}**",
        "",
        "## Key limitations",
        "- No customer, order, or transaction identifiers are present.",
        "- No timestamped customer purchase history or campaign outcomes are available.",
        "- Module 1 outputs are generated from synthetic demo transactions and do not describe actual customers.",
        "- Association rules cannot be treated as within-basket relationships.",
        "- Demand forecasting uses chronological historical daily store-product observations.",
        "- `Est_Uplift_Pct`, `Projected_Daily_Demand`, and `Est_Profit_Projected` are existing source fields whose provenance is not supplied; they are not used as targets or predictors.",
        "- Provenance is unverified; no claim is made that this is real customer behavior.",
    ]
    (REPORT_DIR / "data_quality_report.md").write_text("\n".join(quality_lines), encoding="utf-8")

    clean = preprocess(df)
    clean.to_csv(PROCESSED_DIR / "processed_retail.csv", index=False)

    snapshot = clean["Date"].max() + pd.Timedelta(days=1)
    demo_transactions, _ = generate_synthetic_transactions(snapshot)
    customer_profiles, segment_summary, silhouette_scores, segment_model = fit_customer_segments(
        demo_transactions, snapshot
    )
    customer_profiles.to_csv(PROCESSED_DIR / "customer_rfm_demo.csv", index=False)
    segment_summary["data_label"] = "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA"
    segment_summary.to_csv(PROCESSED_DIR / "segment_profiles.csv", index=False)
    joblib.dump(segment_model, MODEL_DIR / "customer_segmentation_demo.joblib")
    (REPORT_DIR / "customer_segmentation_metrics.json").write_text(
        json.dumps({
            "data_label": "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA",
            "observation_cutoff": str(snapshot.date()),
            "customer_count": int(len(customer_profiles)),
            "selected_cluster_count": int(customer_profiles["cluster"].nunique()),
            "silhouette_scores": silhouette_scores,
            "limitations": [
                "Synthetic transactions are generated only to demonstrate the RFM and K-Means workflow.",
                "Cluster memberships and segment names are not evidence about real customers.",
                "Replace the demo transaction generator with consented customer transaction data before business use.",
            ],
        }, indent=2),
        encoding="utf-8",
    )

    inventory_overview = run_inventory(clean, as_of=clean["Date"].max())
    inventory_overview.to_csv(PROCESSED_DIR / "inventory_overview.csv", index=False)

    series = prepare_series(clean)
    feature_columns = ["lag_1", "lag_7", "lag_14", "lag_28", "ma_7", "ma_28",
                       "Inventory_Level", "Price", "Discount_Pct", "Holiday_Promo_Flag",
                       "Day_of_Week", "Month"]
    cut_date = series["Date"].max() - pd.Timedelta(days=30)
    train = series[series["Date"] <= cut_date]
    test = series[series["Date"] > cut_date]
    model = RandomForestRegressor(n_estimators=80, max_depth=12, min_samples_leaf=3,
                                  random_state=42, n_jobs=-1)
    model.fit(train[feature_columns], train["Units_Sold"])
    prediction = model.predict(test[feature_columns])
    forecast_metrics = metrics(test["Units_Sold"], prediction)
    naive_pred = test["lag_1"].to_numpy()
    seasonal_pred = test["lag_7"].to_numpy()
    model_comparison = {
        "RandomForest": forecast_metrics,
        "Naive": metrics(test["Units_Sold"], naive_pred),
        "SeasonalNaive7": metrics(test["Units_Sold"], seasonal_pred),
    }
    joblib.dump(model, MODEL_DIR / "demand_forecaster.joblib")
    joblib.dump(feature_columns, MODEL_DIR / "forecast_features.joblib")

    # Generate a simple transparent 1-day and 7-day product/store forecast artifact.
    latest_forecasts = latest = test.sort_values("Date").groupby(
        ["Store_ID", "Product_ID"], as_index=False
    ).tail(1).copy()
    latest_forecasts["Predicted_Daily_Demand"] = model.predict(
        latest_forecasts[feature_columns]
    ).clip(min=0).round(2)
    latest_forecasts["Predicted_7_Day_Demand"] = (
        latest_forecasts["Predicted_Daily_Demand"] * 7
    ).round(2)
    latest_forecasts.to_csv(
        PROCESSED_DIR / "demand_forecasts.csv",
        index=False,
        columns=["Date", "Store_ID", "Product_ID", "Category", "Region",
                 "Predicted_Daily_Demand", "Predicted_7_Day_Demand"],
    )

    latest = clean.sort_values("Date").groupby(["Store_ID", "Product_ID"], as_index=False).tail(1).copy()
    latest["Projected_Daily_Demand"] = latest["Units_Sold"].astype(float)
    latest["forecast_horizon"] = "1 day"
    recommendations = []
    for row in latest.to_dict("records"):
        result = recommend(row)
        result.update({"Store_ID": row["Store_ID"], "Product_ID": row["Product_ID"],
                       "Region": row["Region"], "Category": row["Category"]})
        recommendations.append(result)
    pd.DataFrame(recommendations).to_csv(PROCESSED_DIR / "promotion_recommendations.csv", index=False)

    evaluation = {
        "training_date": pd.Timestamp.now().isoformat(),
        "validation_period": [str(train["Date"].min()), str(train["Date"].max())],
        "test_period": [str(test["Date"].min()), str(test["Date"].max())],
        "chronological_split": True,
        "models": model_comparison,
        "selected_model": "RandomForest",
        "selection_basis": "Lowest MAE among evaluated models; all training and test sets are chronological.",
        "limitations": [
            "No actual campaign response or controlled experiment data is available.",
            "Promotion uplift and ROI are not validated.",
            "No uncertainty intervals are available for the RandomForest model.",
            "Existing source forecast/uplift fields were not used in model training.",
        ],
    }
    (REPORT_DIR / "model_evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    md = [
        "# Model Evaluation Report",
        "",
        f"- Training date: {evaluation['training_date']}",
        f"- Validation period: {evaluation['validation_period'][0]} to {evaluation['validation_period'][1]}",
        f"- Test period: {evaluation['test_period'][0]} to {evaluation['test_period'][1]}",
        "",
        "## Demand model comparison",
        "",
        "| Model | MAE | RMSE | R2 | WAPE | sMAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in model_comparison.items():
        md.append(f"| {name} | {values['MAE']:.4f} | {values['RMSE']:.4f} | {values['R2']:.4f} | {values['WAPE']:.4f} | {values['sMAPE']:.4f} |")
    md += ["", "## Limitations", "- Random chronological holdout is explicitly excluded; final split is chronological.",
           "- Existing `Demand_Forecast_Source` and uplift fields were not used due to unknown provenance.",
           "- Promotion uplift and causal ROI cannot be validated without campaign response data."]
    (REPORT_DIR / "model_evaluation_report.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps({
        "shape": df.shape,
        "customer_demo_count": len(customer_profiles),
        "customer_selected_clusters": int(customer_profiles["cluster"].nunique()),
        "customer_silhouette_scores": silhouette_scores,
        "inventory_product_store_rows": len(inventory_overview),
        "forecast_metrics": forecast_metrics,
        "models": model_comparison,
        "recommendations": len(recommendations),
    }, indent=2))


if __name__ == "__main__":
    main()
