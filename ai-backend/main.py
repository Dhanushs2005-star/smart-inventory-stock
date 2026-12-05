from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime

app = FastAPI(title="SmartShelfX AutoStock AI API")

# Enable SmartShelfX frontend to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model and baseline SKU stats
model = joblib.load("autostock_rf_model.pkl")
with open("sku_baseline_stats.json", "r") as f:
    stats_list = json.load(f)
sku_lookup = {item["SKU_ID"]: item for item in stats_list}

class StockCheckRequest(BaseModel):
    sku_id: str
    current_stock: int
    recent_7d_sales: list[float]   # Last 7 days of sales from SmartShelfX
    recent_14d_sales: list[float]  # Last 14 days of sales from SmartShelfX
    lead_time_days: int = 3
    price: float = 50.0
    discount: float = 0.0
    promotion: int = 0
    category_enc: int = 0
    season_enc: int = 0

@app.post("/api/predict-and-reorder")
def predict_and_reorder(data: StockCheckRequest):
    # 1. 14-Day Rolling Z-Score Surge Suppression (Z > 2.5 Capping)
    sales_14d = np.array(data.recent_14d_sales, dtype=float)
    mean_14d = np.mean(sales_14d) if len(sales_14d) > 0 else 10.0
    std_14d = np.std(sales_14d) if np.std(sales_14d) > 0 else 1.0
    upper_cap = mean_14d + (2.5 * std_14d)

    cleaned_14d = np.minimum(sales_14d, upper_cap)
    cleaned_7d = np.minimum(np.array(data.recent_7d_sales, dtype=float), upper_cap)

    rolling_7d_clean = float(np.mean(cleaned_7d)) if len(cleaned_7d) > 0 else mean_14d
    rolling_14d_clean = float(np.mean(cleaned_14d))

    # 2. Cyclical Calendar Features
    now = datetime.now()
    features_df = pd.DataFrame([[
        np.sin(2 * np.pi * now.month / 12),
        np.cos(2 * np.pi * now.month / 12),
        np.sin(2 * np.pi * now.weekday() / 7),
        np.cos(2 * np.pi * now.weekday() / 7),
        rolling_7d_clean,
        rolling_14d_clean,
        data.current_stock,
        data.price,
        data.discount,
        data.promotion,
        data.category_enc,
        data.season_enc
    ]], columns=[
        'Month_Sin', 'Month_Cos', 'Day_Sin', 'Day_Cos',
        'Rolling_7D_Clean', 'Rolling_14D_Clean',
        'Current_Stock', 'Price', 'Discount', 'Promotion',
        'Category_Enc', 'Season_Enc'
    ])

    # 3. AI Demand Prediction
    forecasted_demand = max(1, int(round(model.predict(features_df)[0])))

    # 4. Dynamic Threshold Mathematics
    hist = sku_lookup.get(data.sku_id, {
        "Avg_Daily_Demand": rolling_14d_clean,
        "Std_Dev_Demand": std_14d,
        "Min_Daily_Demand": max(1.0, rolling_14d_clean * 0.5)
    })

    safety_stock = int(np.ceil(1.65 * hist["Std_Dev_Demand"] * np.sqrt(data.lead_time_days)))
    critical_point = int(np.ceil((hist["Avg_Daily_Demand"] * data.lead_time_days) + safety_stock))
    base_reorder_qty = int(np.ceil(hist["Avg_Daily_Demand"] * 7))
    max_stock = max(
        critical_point + 20,
        critical_point + base_reorder_qty - int(np.floor(hist["Min_Daily_Demand"] * data.lead_time_days))
    )

    # 5. Inventory Update & Auto-PO Trigger
    stock_left = max(0, data.current_stock - forecasted_demand)
    shortfall = max(0, forecasted_demand - data.current_stock)
    auto_po_qty = max(0, max_stock - stock_left + shortfall) if stock_left <= critical_point else 0

    status = (
        "OUT OF STOCK" if stock_left == 0
        else "CRITICAL POINT REACHED" if stock_left <= critical_point
        else "OPTIMAL"
    )

    return {
        "sku_id": data.sku_id,
        "surge_capped": bool(np.any(sales_14d > upper_cap)),
        "forecasted_daily_demand": forecasted_demand,
        "stock_left": stock_left,
        "critical_point": critical_point,
        "max_stock": max_stock,
        "auto_po_qty": auto_po_qty,
        "status": status
    }