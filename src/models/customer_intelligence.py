"""Customer RFM clustering for clearly labeled synthetic demo transactions.

The supplied retail data has no customer IDs or transaction-level purchases, so
this module must not be interpreted as a segmentation of actual customers.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CUSTOMER_CLUSTER_CANDIDATES, DEMO_CUSTOMERS, RANDOM_STATE


SEGMENT_PROFILES = {
    "Loyal High-Value": {"share": 0.25, "recency": (1, 20), "span": (300, 700), "n": (25, 60), "basket": (60, 120)},
    "Bargain Hunters": {"share": 0.24, "recency": (3, 40), "span": (200, 700), "n": (20, 50), "basket": (15, 35)},
    "New Customers": {"share": 0.15, "recency": (1, 30), "span": (0, 60), "n": (1, 5), "basket": (25, 70)},
    "Occasional Shoppers": {"share": 0.18, "recency": (45, 150), "span": (100, 500), "n": (3, 8), "basket": (30, 70)},
    "Lapsed / At-Risk": {"share": 0.18, "recency": (150, 400), "span": (50, 300), "n": (3, 12), "basket": (25, 60)},
}

SEGMENT_PROTOTYPES = {
    "Loyal High-Value": [-1.0, 1.5, 1.5, 1.0],
    "Bargain Hunters": [-0.5, 1.0, 0.0, 0.5],
    "New Customers": [-1.0, -1.2, -1.0, -1.5],
    "Occasional Shoppers": [0.5, -0.5, -0.3, 0.5],
    "Lapsed / At-Risk": [1.5, -0.5, -0.5, 0.5],
}


def generate_synthetic_transactions(snapshot_date, n_customers=DEMO_CUSTOMERS, seed=RANDOM_STATE):
    """Generate demonstration transactions; they are not observations of real customers."""
    rng = np.random.default_rng(seed)
    snapshot = pd.Timestamp(snapshot_date).normalize()
    archetypes = list(SEGMENT_PROFILES)
    probabilities = np.array([SEGMENT_PROFILES[name]["share"] for name in archetypes])
    assignments = rng.choice(archetypes, size=n_customers, p=probabilities / probabilities.sum())
    rows = []
    truth = {}
    for index, archetype in enumerate(assignments, start=1):
        profile = SEGMENT_PROFILES[archetype]
        customer_id = f"DEMO-C{index:05d}"
        truth[customer_id] = archetype
        recency = int(rng.integers(profile["recency"][0], profile["recency"][1] + 1))
        span = int(rng.integers(profile["span"][0], profile["span"][1] + 1))
        count = int(rng.integers(profile["n"][0], profile["n"][1] + 1))
        latest = snapshot - pd.Timedelta(days=recency)
        earliest = latest - pd.Timedelta(days=span)
        if count == 1:
            dates = [latest]
        else:
            middle = rng.uniform(0, max(span, 1), size=max(count - 2, 0))
            dates = [earliest, latest] + [
                earliest + pd.Timedelta(days=float(offset)) for offset in middle
            ]
        basket = rng.uniform(*profile["basket"])
        amounts = rng.lognormal(mean=np.log(basket), sigma=0.35, size=len(dates))
        rows.extend((customer_id, pd.Timestamp(purchase_date).normalize(), round(float(amount), 2))
                    for purchase_date, amount in zip(dates, amounts))
    transactions = pd.DataFrame(rows, columns=["customer_id", "purchase_date", "amount"])
    return transactions, pd.Series(truth, name="demo_archetype")


def build_rfm(transactions: pd.DataFrame, snapshot_date) -> pd.DataFrame:
    required = {"customer_id", "purchase_date", "amount"}
    if not required.issubset(transactions.columns):
        raise ValueError(f"Transactions must contain {sorted(required)}")
    tx = transactions.copy()
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"], errors="coerce")
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx = tx.dropna(subset=["customer_id", "purchase_date", "amount"])
    cutoff = pd.Timestamp(snapshot_date)
    tx = tx[tx["purchase_date"] <= cutoff]
    if tx.empty:
        raise ValueError("No valid transactions exist on or before the snapshot date.")
    grouped = tx.groupby("customer_id")
    return pd.DataFrame({
        "recency_days": (cutoff - grouped["purchase_date"].max()).dt.days,
        "frequency": grouped.size(),
        "monetary": grouped["amount"].sum(),
        "tenure_days": (cutoff - grouped["purchase_date"].min()).dt.days,
    }).round({"monetary": 2})


def _features(rfm):
    return pd.DataFrame({
        "recency": rfm["recency_days"],
        "frequency": np.log1p(rfm["frequency"]),
        "monetary": np.log1p(rfm["monetary"].clip(lower=0)),
    }, index=rfm.index)


def silhouette_report(rfm, candidates=CUSTOMER_CLUSTER_CANDIDATES):
    if len(rfm) < 3:
        return {}
    matrix = StandardScaler().fit_transform(_features(rfm))
    scores = {}
    for k in candidates:
        if 2 <= k < len(rfm):
            labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(matrix)
            scores[int(k)] = round(float(silhouette_score(
                matrix, labels, sample_size=min(2000, len(matrix)), random_state=RANDOM_STATE
            )), 4)
    return scores


def _name_clusters(rfm, labels, count):
    if count != len(SEGMENT_PROTOTYPES):
        return {int(cluster): f"Cluster {int(cluster) + 1}" for cluster in np.unique(labels)}
    features = pd.DataFrame({
        "r": rfm["recency_days"],
        "f": np.log1p(rfm["frequency"]),
        "m": np.log1p(rfm["monetary"].clip(lower=0)),
        "t": rfm["tenure_days"],
    }, index=rfm.index)
    centers = features.assign(cluster=labels).groupby("cluster").mean()
    std = features.std(ddof=0).replace(0, 1)
    standardized = (centers - features.mean()) / std
    names = list(SEGMENT_PROTOTYPES)
    prototypes = np.asarray([SEGMENT_PROTOTYPES[name] for name in names])
    costs = ((standardized.to_numpy()[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=2)
    rows, columns = linear_sum_assignment(costs)
    return {int(standardized.index[row]): names[column] for row, column in zip(rows, columns)}


def fit_customer_segments(transactions, snapshot_date, cluster_candidates=CUSTOMER_CLUSTER_CANDIDATES):
    rfm = build_rfm(transactions, snapshot_date)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(_features(rfm))
    scores = silhouette_report(rfm, cluster_candidates)
    if scores:
        n_clusters = max(scores, key=lambda k: (scores[k], -k))
    else:
        n_clusters = min(2, len(rfm))
    if n_clusters < 2:
        raise ValueError("At least two customers are required for clustering.")
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(matrix)
    mapping = _name_clusters(rfm, labels, n_clusters)
    profiles = rfm.copy()
    profiles["cluster"] = labels
    profiles["segment"] = profiles["cluster"].map(mapping)
    profiles.insert(0, "customer_id", profiles.index)
    profiles["data_label"] = "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA"
    summary = profiles.groupby("segment", as_index=False).agg(
        customers=("customer_id", "size"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        total_revenue=("monetary", "sum"),
    ).round(2)
    summary["customer_share"] = (summary["customers"] / summary["customers"].sum()).round(3)
    summary["revenue_share"] = (summary["total_revenue"] / summary["total_revenue"].sum()).round(3)
    return profiles.reset_index(drop=True), summary, scores, {
        "scaler": scaler, "model": model, "cluster_names": mapping,
        "features": ["recency_days", "log1p_frequency", "log1p_monetary"],
        "data_label": "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA",
    }
