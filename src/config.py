from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DATABASE_URL = "sqlite:///./retail_campaigns.db"

RANDOM_STATE = 42
DEMO_CUSTOMERS = 3000
CUSTOMER_CLUSTER_CANDIDATES = range(2, 8)

# Planning assumptions supplied with the Module 1/2 archive; they are not dataset facts.
LEAD_TIME_DAYS = {
    "Groceries": 1,
    "Clothing": 2,
    "Electronics": 3,
    "Furniture": 3,
    "Toys": 2,
}
DEFAULT_LEAD_TIME_DAYS = 2
INVENTORY_SERVICE_LEVEL_Z = 1.65
INVENTORY_LOW_COVER_DAYS = 1.5
INVENTORY_HIGH_COVER_DAYS = 3.0
INVENTORY_DEMAND_WINDOW_DAYS = 7
INVENTORY_VOLATILITY_WINDOW_DAYS = 28
