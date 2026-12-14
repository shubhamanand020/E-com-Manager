from datetime import date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.config import PROCESSED_DIR, REPORT_DIR
from src.database.connection import engine, SessionLocal
from src.database.models import Base, Campaign
from src.engine.promotion_recommender import recommend

Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Promotion and Inventory Alignment Planner")
DATA = pd.read_csv(PROCESSED_DIR / "processed_retail.csv")
DATA["Date"] = pd.to_datetime(DATA["Date"], errors="coerce")
RECOMMENDATIONS = pd.read_csv(PROCESSED_DIR / "promotion_recommendations.csv")
CUSTOMERS = pd.read_csv(PROCESSED_DIR / "customer_rfm_demo.csv")
SEGMENT_PROFILES = pd.read_csv(PROCESSED_DIR / "segment_profiles.csv")
INVENTORY = pd.read_csv(PROCESSED_DIR / "inventory_overview.csv")


class CampaignCreate(BaseModel):
    name: str
    product_id: str
    store_id: str
    segment: str
    discount: float = Field(ge=0, le=100)
    budget: float = Field(ge=0)
    start_date: date
    end_date: date


def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/api/health")
def health():
    return {"status": "ok", "records": len(DATA)}


@app.get("/api/dashboard/summary")
def summary():
    revenue = (DATA["Net_Price"] * DATA["Units_Sold"]).sum()
    profit = ((DATA["Net_Price"] - DATA["Unit_Cost_Assumed"]) * DATA["Units_Sold"]).sum()
    latest_risk = RECOMMENDATIONS["inventory_risk"].isin(["Medium", "High"]).sum()
    return {
        "total_customers": 0,
        "total_products": int(DATA["Product_ID"].nunique()),
        "total_orders": 0,
        "total_revenue": round(float(revenue), 2),
        "total_profit": round(float(profit), 2),
        "average_discount": round(float(DATA["Discount_Pct"].mean()), 2),
        "inventory_risk_alerts": int(latest_risk),
        "suggested_campaigns": int(RECOMMENDATIONS["recommended"].sum()),
        "customer_limit": "Customer identifiers are unavailable; customer KPIs are intentionally zero/unsupported.",
    }


@app.get("/api/customers/segments")
def segments():
    return {
        "profiles": SEGMENT_PROFILES.to_dict("records"),
        "data_label": "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA",
        "limit": "RFM/K-Means is demonstrated on generated transactions because actual customer transaction history is absent.",
    }


@app.get("/api/customers/{customer_id}")
def customer(customer_id: str):
    profile = CUSTOMERS[CUSTOMERS["customer_id"] == customer_id]
    if profile.empty:
        raise HTTPException(status_code=404, detail="Demo customer not found. Customer profiles are synthetic examples only.")
    return profile.iloc[0].to_dict()


@app.get("/api/inventory/overview")
def inventory():
    return {
        "products": INVENTORY.to_dict("records"),
        "assumptions": "Category lead times and safety-stock service factor are planning assumptions; source inventory snapshot semantics are unverified.",
    }


@app.get("/api/inventory/risks")
def inventory_risks():
    risky = INVENTORY[INVENTORY["Inventory_Status"].isin(["Stockout risk", "Overstock"])]
    return {
        "products": risky.to_dict("records"),
        "assumptions": "Risk categories use configurable cover thresholds, assumed category lead times, and a 1.65 safety-stock factor.",
    }


@app.get("/api/forecast")
def forecast(store_id: str | None = None, product_id: str | None = None, horizon: int = 1):
    forecast_path = PROCESSED_DIR / "demand_forecasts.csv"
    latest = pd.read_csv(forecast_path) if forecast_path.exists() else (
        DATA.sort_values("Date").groupby(["Store_ID", "Product_ID"], as_index=False).tail(1)
    )
    if store_id:
        latest = latest[latest["Store_ID"] == store_id]
    if product_id:
        latest = latest[latest["Product_ID"] == product_id]
    if horizon not in (1, 7):
        raise HTTPException(status_code=422, detail="Supported forecast horizons are 1 and 7 days.")
    latest = latest.copy()
    if "Predicted_Daily_Demand" in latest:
        latest["forecast_units"] = (
            latest["Predicted_7_Day_Demand"] if horizon == 7
            else latest["Predicted_Daily_Demand"]
        )
    else:
        latest["forecast_units"] = latest["Projected_Daily_Demand"] * horizon
    latest["uncertainty"] = "Not modeled: demand uncertainty intervals are unavailable."
    return latest[["Store_ID", "Product_ID", "Date", "forecast_units", "uncertainty"]].to_dict("records")


@app.get("/api/promotions/recommendations")
def promotions():
    return RECOMMENDATIONS.to_dict("records")


@app.post("/api/promotions/simulate")
def simulate(payload: dict):
    row = RECOMMENDATIONS[
        (RECOMMENDATIONS["Store_ID"] == payload.get("store_id")) &
        (RECOMMENDATIONS["Product_ID"] == payload.get("product_id"))
    ]
    if row.empty:
        raise HTTPException(status_code=404, detail="Product/store combination not found.")
    source = DATA[(DATA["Store_ID"] == payload.get("store_id")) &
                  (DATA["Product_ID"] == payload.get("product_id"))].sort_values("Date").tail(1)
    if source.empty:
        raise HTTPException(status_code=404, detail="Product/store combination not found.")
    result = recommend(source.iloc[0].to_dict(),
                       max_discount=float(payload.get("max_discount", 20)),
                       minimum_margin=float(payload.get("minimum_margin", 5)),
                       safety_buffer=float(payload.get("safety_buffer", 0.10)))
    return result


@app.post("/api/campaigns")
def create_campaign(payload: CampaignCreate):
    if payload.end_date < payload.start_date:
        raise HTTPException(status_code=422, detail="end_date must be on or after start_date.")
    db = SessionLocal()
    campaign = Campaign(**payload.model_dump(), status="Draft")
    db.add(campaign)
    db.commit()
    db.refresh(campaign)
    result = {"id": campaign.id, "name": campaign.name, "status": campaign.status}
    db.close()
    return result


@app.get("/api/campaigns")
def list_campaigns():
    db = SessionLocal()
    rows = db.query(Campaign).all()
    result = [{**{c.name: getattr(row, c.name) for c in Campaign.__table__.columns}}
              for row in rows]
    db.close()
    return result


@app.patch("/api/campaigns/{campaign_id}/status")
def campaign_status(campaign_id: int, status: str):
    if status not in {"Draft", "Recommended", "Approved", "Rejected"}:
        raise HTTPException(status_code=422, detail="Invalid campaign status.")
    db = SessionLocal()
    row = db.query(Campaign).filter(Campaign.id == campaign_id).first()
    if row is None:
        db.close()
        raise HTTPException(status_code=404, detail="Campaign not found.")
    row.status = status
    db.commit()
    db.close()
    return {"id": campaign_id, "status": status}


@app.get("/api/models/metrics")
def model_metrics():
    import json
    path = REPORT_DIR / "model_evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))
