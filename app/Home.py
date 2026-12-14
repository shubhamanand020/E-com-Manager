import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Retail AI Planner", layout="wide")
st.title("AI-Driven Promotion and Inventory Alignment Planner")

data = pd.read_csv(ROOT / "data/processed/processed_retail.csv")
data["Date"] = pd.to_datetime(data["Date"])
recs = pd.read_csv(ROOT / "data/processed/promotion_recommendations.csv")
segments = pd.read_csv(ROOT / "data/processed/segment_profiles.csv")
customers = pd.read_csv(ROOT / "data/processed/customer_rfm_demo.csv")
inventory = pd.read_csv(ROOT / "data/processed/inventory_overview.csv")

page = st.sidebar.radio("Navigate", [
    "Executive Dashboard", "Customer Intelligence", "Inventory Management",
    "Demand Forecasting", "Promotion Recommendations", "Campaign Planner", "Model Performance",
])

if page == "Executive Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Products", data["Product_ID"].nunique())
    c2.metric("Total Stores", data["Store_ID"].nunique())
    c3.metric("Total Revenue", f"${(data['Net_Price'] * data['Units_Sold']).sum():,.0f}")
    c4.metric("Total Profit", f"${((data['Net_Price'] - data['Unit_Cost_Assumed']) * data['Units_Sold']).sum():,.0f}")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Average Discount", f"{data['Discount_Pct'].mean():.2f}%")
    c6.metric("Inventory Risk Alerts", int(recs["inventory_risk"].isin(["Medium", "High"]).sum()))
    c7.metric("Suggested Campaigns", int(recs["recommended"].sum()))
    c8.metric("Records", f"{len(data):,}")
    st.info("Customer and order KPIs are unavailable because the dataset has no Customer_ID or order identifier.")
    fig = px.histogram(data, x="Region", color="Category", title="Record distribution")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Customer Intelligence":
    st.subheader("Customer RFM and K-Means (demonstration)")
    st.warning("SYNTHETIC DEMO DATA — these generated customer profiles do not represent actual customers or observed purchasing behavior.")
    st.metric("Synthetic demo profiles", f"{len(customers):,}")
    st.dataframe(segments, use_container_width=True)
    fig = px.scatter(
        segments, x="avg_recency_days", y="avg_frequency", size="customers",
        color="segment", hover_data=["avg_monetary", "revenue_share"],
        title="Synthetic RFM cluster profiles",
    )
    st.plotly_chart(fig, use_container_width=True)
    selected = st.selectbox("Explore synthetic demo customer", sorted(customers["customer_id"].unique()))
    st.dataframe(customers[customers["customer_id"] == selected], use_container_width=True)

elif page == "Inventory Management":
    st.subheader("Latest store-product inventory")
    st.caption("Lead times are category-level assumptions. Inventory_Level is treated as a snapshot; opening/closing/current semantics are unverified.")
    risk = st.multiselect(
        "Inventory status",
        sorted(inventory["Inventory_Status"].unique()),
        default=sorted(inventory["Inventory_Status"].unique()),
    )
    st.dataframe(
        inventory[inventory["Inventory_Status"].isin(risk)][[
            "Store_ID", "Product_ID", "Category", "Current_Stock", "Avg_Daily_Demand",
            "Weekly_Demand", "Lead_Time_Days", "Safety_Stock", "Reorder_Point",
            "Stock_Cover_Days", "Reorder_Needed", "Inventory_Status", "Suggested_Action",
        ]],
        use_container_width=True,
    )

elif page == "Demand Forecasting":
    horizon = st.selectbox("Forecast horizon", [1, 7])
    product = st.selectbox("Product", sorted(data["Product_ID"].unique()))
    store = st.selectbox("Store", sorted(data["Store_ID"].unique()))
    hist = data[(data["Product_ID"] == product) & (data["Store_ID"] == store)].sort_values("Date")
    fig = px.line(hist, x="Date", y="Units_Sold", title=f"Historical demand: {store}/{product}")
    st.plotly_chart(fig, use_container_width=True)
    forecast_path = ROOT / "data/processed/demand_forecasts.csv"
    if forecast_path.exists():
        forecasts = pd.read_csv(forecast_path)
        match = forecasts[(forecasts["Product_ID"] == product) & (forecasts["Store_ID"] == store)]
        if not match.empty:
            value = match.iloc[0]["Predicted_7_Day_Demand"] if horizon == 7 else match.iloc[0]["Predicted_Daily_Demand"]
            st.metric(f"{horizon}-day demand", f"{value:,.1f}")
        else:
            st.info("No forecast row is available for this store-product pair.")
    st.caption("The 7-day value extrapolates the latest daily model prediction for seven days; it is not a recursively modeled week.")

elif page == "Promotion Recommendations":
    st.subheader("Current Promotion Scenarios")
    st.dataframe(recs, use_container_width=True)
    st.caption("Recommendations are transparent scenario estimates, not claims of causal uplift.")

elif page == "Campaign Planner":
    st.subheader("Create a campaign draft")
    with st.form("campaign"):
        name = st.text_input("Campaign name")
        product = st.selectbox("Product", sorted(recs["Product_ID"].unique()))
        store = st.selectbox("Store", sorted(recs["Store_ID"].unique()))
        segment = st.selectbox("Segment", sorted(recs["target_segment"].unique()))
        discount = st.slider("Discount", 0, 20, 10)
        budget = st.number_input("Campaign budget", 0.0, 1000000.0, 1000.0)
        start = st.date_input("Start date")
        end = st.date_input("End date")
        submitted = st.form_submit_button("Save draft")
    if submitted:
        st.success(f"Draft status: not executed. {name or 'Untitled campaign'} uses {discount}% on {store}/{product}.")

elif page == "Model Performance":
    evaluation = json.loads((ROOT / "reports/model_evaluation.json").read_text(encoding="utf-8"))
    st.subheader("Demand model comparison")
    rows = []
    for name, values in evaluation["models"].items():
        rows.append({"Model": name, **values})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.write("Selected model:", evaluation["selected_model"])
    st.write("Test period:", evaluation["test_period"][0], "to", evaluation["test_period"][1])
    st.warning("No campaign outcome data exists, so promotion uplift and causal ROI cannot be validated.")
