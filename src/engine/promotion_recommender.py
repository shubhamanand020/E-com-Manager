def recommend(row: dict, max_discount: float = 20.0, minimum_margin: float = 5.0,
              safety_buffer: float = 0.10) -> dict:
    price = float(row.get("Price", 0))
    cost = float(row.get("Unit_Cost_Assumed", 0))
    inventory = float(row.get("Inventory_Level", 0))
    demand = float(row.get("Projected_Daily_Demand", row.get("Units_Sold", 0)))
    segment = str(row.get("Target_Segment", "Unknown"))
    best = None
    for discount in [0, 5, 10, 15, 20]:
        if discount > max_discount:
            continue
        net = price * (1 - discount / 100)
        if net <= cost:
            continue
        margin_pct = (net - cost) / net * 100
        if margin_pct + 1e-9 < minimum_margin:
            continue
        capacity = inventory * (1 - safety_buffer)
        qty = min(demand, capacity)
        profit = qty * (net - cost)
        candidate = {"discount": discount, "net_price": net, "margin_pct": margin_pct,
                     "quantity": qty, "revenue": qty * net, "profit": profit}
        if best is None or candidate["profit"] > best["profit"]:
            best = candidate
    if best is None:
        return {"recommended": False, "discount": 0.0, "reason": "No discount scenario meets cost-floor and margin constraints.",
                "inventory_risk": "Low inventory or low margin"}
    risk = "Low"
    if inventory <= demand:
        risk = "High"
    elif inventory <= demand * 1.5:
        risk = "Medium"
    return {"recommended": True, "discount": best["discount"], "net_price": round(best["net_price"], 2),
            "margin_pct": round(best["margin_pct"], 2), "quantity": round(best["quantity"], 2),
            "revenue": round(best["revenue"], 2), "profit": round(best["profit"], 2),
            "target_segment": segment, "inventory_risk": risk,
            "reason": f"Best feasible scenario balances inventory for {segment}; no scenario claims causal uplift."}
